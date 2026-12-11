//! HTTPS: the server's certificate and key, the handshake with a time limit, and reads and
//! writes through TLS (rustls, with ring as its crypto provider). TLS 1.2 and 1.3.

use rustls::pki_types::pem::{self, PemObject};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Why a PEM file was not read, without anything from inside it.
fn pem_error(what: &str, path: &Path, e: &pem::Error) -> String {
    let why = match e {
        pem::Error::Io(e) => e.to_string(),
        pem::Error::NoItemsFound => format!("no {what} in it"),
        _ => "not a valid PEM file".to_string(),
    };
    format!("{}: {why}", path.display())
}

/// The server's TLS settings from a certificate chain and its private key, both PEM files
/// (the key as PKCS#8, PKCS#1 or SEC1). The key must belong to the first certificate.
pub fn load_config(cert: &Path, key: &Path) -> Result<Arc<ServerConfig>, String> {
    let certs = CertificateDer::pem_file_iter(cert)
        .and_then(|iter| iter.collect::<Result<Vec<_>, _>>())
        .map_err(|e| pem_error("CERTIFICATE", cert, &e))?;
    if certs.is_empty() {
        return Err(format!("{}: no CERTIFICATE in it", cert.display()));
    }
    let key_der = PrivateKeyDer::from_pem_file(key).map_err(|e| pem_error("PRIVATE KEY", key, &e))?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|e| e.to_string())?
        .with_no_client_auth()
        .with_single_cert(certs, key_der)
        .map_err(|e| format!("the certificate and key do not make a pair that can be used: {e}"))?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// A connection that did not become a TLS one.
pub enum Refused {
    /// The client sent plain HTTP: answer it on the TCP stream, then close.
    PlainHttp(TcpStream),
    /// Closed, too slow or a failed handshake: why, for the log.
    Failed(String),
}

/// The time left before `deadline`, at least a millisecond (a zero timeout means none).
fn left(deadline: Instant) -> Option<Duration> {
    let d = deadline.saturating_duration_since(Instant::now());
    (!d.is_zero()).then(|| d.max(Duration::from_millis(1)))
}

fn is_timeout(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

/// The TLS handshake on `tcp`, all of it within `limit`. A request in plain HTTP is noticed
/// by its first byte (a TLS handshake starts with 0x16, a request with a method's letter).
/// `write_timeout` is put back on the socket afterwards.
pub fn accept(tcp: TcpStream, config: &Arc<ServerConfig>, limit: Duration, write_timeout: Duration) -> Result<TlsStream, Refused> {
    let deadline = Instant::now() + limit;
    let failed = |m: &str| Refused::Failed(m.to_string());
    let mut first = [0u8; 1];
    let _ = tcp.set_read_timeout(left(deadline));
    match tcp.peek(&mut first) {
        Ok(0) => return Err(failed("closed before the handshake")),
        Ok(_) if first[0].is_ascii_uppercase() => return Err(Refused::PlainHttp(tcp)),
        Ok(_) => {}
        Err(e) if is_timeout(&e) => return Err(failed("no handshake in time")),
        Err(e) => return Err(Refused::Failed(e.to_string())),
    }
    let tls = ServerConnection::new(Arc::clone(config)).map_err(|e| Refused::Failed(e.to_string()))?;
    let mut s = TlsStream { tcp, tls };
    loop {
        // The handshake's own writes are held to its deadline too.
        let Some(wait) = left(deadline) else { return Err(failed("the handshake took too long")) };
        let _ = s.tcp.set_write_timeout(Some(wait));
        if let Err(e) = s.flush() {
            return Err(Refused::Failed(if is_timeout(&e) { "the handshake took too long".into() } else { e.to_string() }));
        }
        if !s.tls.is_handshaking() {
            break;
        }
        let Some(wait) = left(deadline) else { return Err(failed("the handshake took too long")) };
        let _ = s.tcp.set_read_timeout(Some(wait));
        match s.tls.read_tls(&mut s.tcp) {
            Ok(0) => return Err(failed("closed during the handshake")),
            Ok(_) => {}
            Err(e) if is_timeout(&e) => return Err(failed("the handshake took too long")),
            Err(e) => return Err(Refused::Failed(e.to_string())),
        }
        if let Err(e) = s.tls.process_new_packets() {
            // Send the alert that says why, if the client still listens.
            let _ = s.tcp.set_write_timeout(Some(Duration::from_millis(200)));
            let _ = s.flush();
            return Err(Refused::Failed(format!("handshake failed: {e}")));
        }
    }
    let _ = s.tcp.set_write_timeout(Some(write_timeout));
    Ok(s)
}

/// A client connection after its handshake.
pub struct TlsStream {
    pub tcp: TcpStream,
    tls: ServerConnection,
}

/// Reads from a socket without waiting (for `client_gone`).
struct NoWait<'a>(&'a TcpStream);

impl Read for NoWait<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        // SAFETY: `buf` is valid for writes of `buf.len()` bytes.
        let n = unsafe { libc::recv(self.0.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len(), libc::MSG_DONTWAIT) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }
}

impl TlsStream {
    /// Send what TLS has queued (records, alerts).
    fn flush(&mut self) -> io::Result<()> {
        while self.tls.wants_write() {
            self.tls.write_tls(&mut self.tcp)?;
        }
        Ok(())
    }

    /// Read decrypted bytes, waiting at most `wait` in all; Ok(0) at the end of the connection.
    pub fn read_within(&mut self, buf: &mut [u8], wait: Duration) -> io::Result<usize> {
        let deadline = Instant::now() + wait;
        loop {
            match self.tls.reader().read(buf) {
                Ok(n) => return Ok(n),
                // Closed without close_notify.
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(0),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e),
            }
            let Some(w) = left(deadline) else { return Err(io::ErrorKind::TimedOut.into()) };
            self.tcp.set_read_timeout(Some(w))?;
            self.tls.read_tls(&mut self.tcp)?;
            if let Err(e) = self.tls.process_new_packets() {
                let _ = self.flush();
                return Err(io::Error::new(io::ErrorKind::InvalidData, e));
            }
            self.flush()?;
        }
    }

    /// Encrypt and send all of `data`.
    pub fn write_all(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let n = self.tls.writer().write(data)?;
            if n == 0 && !self.tls.wants_write() {
                return Err(io::ErrorKind::WriteZero.into());
            }
            data = &data[n..];
            self.flush()?;
        }
        self.flush()
    }

    /// Whether the client has closed (close_notify, end of stream, reset) or broken TLS,
    /// checked without waiting. Bytes it sent are kept for later reads.
    pub fn client_gone(&mut self) -> bool {
        let mut b = [0u8; 1];
        // SAFETY: `b` is valid for writes of one byte; MSG_PEEK leaves the byte in the socket.
        let n = unsafe { libc::recv(self.tcp.as_raw_fd(), b.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        match n {
            0 => return true,
            n if n < 0 => return !matches!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted),
            _ => {}
        }
        match self.tls.read_tls(&mut NoWait(&self.tcp)) {
            Ok(0) => return true,
            Ok(_) => {}
            // Its buffer is full of what the client sent: it is still there.
            Err(_) => return false,
        }
        match self.tls.process_new_packets() {
            Ok(state) => state.peer_has_closed(),
            Err(_) => true,
        }
    }

    /// close_notify (if it can go at once), then close the socket.
    pub fn close(&mut self) {
        self.tls.send_close_notify();
        let _ = self.tcp.set_write_timeout(Some(Duration::from_millis(200)));
        let _ = self.flush();
        let _ = self.tcp.shutdown(std::net::Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn data(name: &str) -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).join(name)
    }

    fn error(cert: &str, key: &str) -> String {
        match load_config(&data(cert), &data(key)) {
            Ok(_) => panic!("{cert} with {key} was taken"),
            Err(e) => e,
        }
    }

    #[test]
    fn a_certificate_needs_its_own_key() {
        assert!(load_config(&data("ec-cert.pem"), &data("ec-key.pem")).is_ok());
        assert!(load_config(&data("rsa-cert.pem"), &data("rsa-key.pem")).is_ok());
        assert!(error("ec-cert.pem", "rsa-key.pem").contains("do not make a pair"));
        assert!(error("ec-cert.pem", "missing-key.pem").contains("missing-key.pem: "));
        assert!(error("missing-cert.pem", "ec-key.pem").contains("missing-cert.pem: "));
        // The files swapped: neither is what it should be, and nothing from them is shown.
        let e = error("ec-key.pem", "ec-cert.pem");
        assert!(e.contains("no CERTIFICATE"), "{e}");
        let e = error("ec-cert.pem", "ec-cert.pem");
        assert!(e.contains("no PRIVATE KEY"), "{e}");
        let key = std::fs::read_to_string(data("ec-key.pem")).unwrap();
        let body: Vec<&str> = key.lines().filter(|l| !l.starts_with("-----") && !l.starts_with("TEST")).collect();
        for e in [error("ec-cert.pem", "rsa-key.pem"), error("ec-key.pem", "ec-key.pem")] {
            assert!(body.iter().all(|l| !e.contains(l)) && !e.contains("BEGIN"), "{e}");
        }
    }
}
