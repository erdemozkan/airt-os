//! `airt-cli serve-vsock PORT`: airtd's protocol on a vsock port, for a host that has no
//! network into the machine (the browser page of AIRT-OS on unkernel talks to airtd this way).
//!
//! Each connection carries one request, a newline-delimited JSON frame as on airtd's socket.
//! Only ping, stats and chat_messages (a whole conversation, kept in no session) are passed on; anything else is answered with an
//! error. The daemon's frames come back as they are made (a chat's `token` frames, then its
//! final frame), and the connection is closed after the final one. A host that closes the
//! connection early stops the reply: the next frame cannot be written, the daemon's
//! connection is dropped, and the daemon cancels the request.

use airt_protocol::Request;

/// Connections served at once; more wait in the listen queue.
#[cfg(target_os = "linux")]
const MAX_CONNECTIONS: usize = 4;

/// The request ops a vsock client may send.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn allowed(req: &Request) -> bool {
    matches!(req, Request::Ping | Request::Stats | Request::ChatMessages { .. })
}

#[cfg(target_os = "linux")]
pub fn serve(port: u32, socket: &str) -> ! {
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    // SAFETY: plain socket calls on a descriptor this function owns; the address is a
    // zeroed sockaddr_vm with its family, port and CID set.
    let listener = unsafe {
        let fd = libc::socket(libc::AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        if fd < 0 {
            die(&format!("serve-vsock: no vsock here: {}", std::io::Error::last_os_error()));
        }
        let owned = OwnedFd::from_raw_fd(fd);
        let mut addr: libc::sockaddr_vm = std::mem::zeroed();
        addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
        addr.svm_port = port;
        addr.svm_cid = libc::VMADDR_CID_ANY;
        if libc::bind(fd, &addr as *const libc::sockaddr_vm as *const libc::sockaddr, std::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t) != 0 {
            die(&format!("serve-vsock: cannot bind port {port}: {}", std::io::Error::last_os_error()));
        }
        if libc::listen(fd, 8) != 0 {
            die(&format!("serve-vsock: cannot listen: {}", std::io::Error::last_os_error()));
        }
        owned
    };
    eprintln!("airt-cli: serving airtd on vsock port {port}");
    let open = Arc::new(AtomicUsize::new(0));
    loop {
        // SAFETY: accept on the listening descriptor; no peer address is asked for.
        let fd = unsafe { libc::accept4(std::os::fd::AsRawFd::as_raw_fd(&listener), std::ptr::null_mut(), std::ptr::null_mut(), libc::SOCK_CLOEXEC) };
        if fd < 0 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }
        // SAFETY: accept4 returned a new descriptor that nothing else owns.
        let conn = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
        if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            open.fetch_sub(1, Ordering::SeqCst);
            let mut c = &conn;
            let _ = airt_protocol::write_message(&mut c, &airt_protocol::Response::Error { message: "too many connections; try again later".into() });
            continue;
        }
        let (open, socket) = (Arc::clone(&open), socket.to_string());
        std::thread::spawn(move || {
            relay(conn, &socket);
            open.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

/// One connection: read its request, pass it on, send back the daemon's frames up to the
/// final one.
#[cfg(target_os = "linux")]
fn relay(conn: std::fs::File, socket: &str) {
    use airt_protocol::{read_message, write_message, Response};
    use std::io::BufReader;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    // A request must come soon after the connection; the reply may take as long as it takes.
    set_timeout(&conn, libc::SO_RCVTIMEO, Some(Duration::from_secs(30)));
    set_timeout(&conn, libc::SO_SNDTIMEO, Some(Duration::from_secs(60)));
    let mut out = &conn;
    let req: Request = match read_message(&mut BufReader::new(&conn)) {
        Ok(req) => req,
        Err(e) => {
            let _ = write_message(&mut out, &Response::Error { message: format!("bad request: {e}") });
            return;
        }
    };
    if !allowed(&req) {
        let _ = write_message(&mut out, &Response::Error { message: "only ping, stats and chat_messages are served on vsock".into() });
        return;
    }
    let mut daemon = match UnixStream::connect(socket) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_message(&mut out, &Response::Error { message: format!("airtd is not answering on {socket}: {e}") });
            return;
        }
    };
    if write_message(&mut daemon, &req).is_err() {
        return;
    }
    let mut from_daemon = BufReader::new(&daemon);
    loop {
        let Ok(resp) = read_message::<_, Response>(&mut from_daemon) else { return };
        let last = !matches!(resp, Response::Token { .. });
        // A host that went away: dropping the daemon's connection cancels the reply.
        if write_message(&mut out, &resp).is_err() || last {
            let _ = daemon.shutdown(std::net::Shutdown::Both);
            return;
        }
    }
}

#[cfg(target_os = "linux")]
fn set_timeout(f: &std::fs::File, which: libc::c_int, t: Option<std::time::Duration>) {
    let t = t.unwrap_or_default();
    let tv = libc::timeval { tv_sec: t.as_secs() as _, tv_usec: t.subsec_micros() as _ };
    // SAFETY: setsockopt with a timeval that lives through the call.
    unsafe {
        libc::setsockopt(
            std::os::fd::AsRawFd::as_raw_fd(f),
            libc::SOL_SOCKET,
            which,
            &tv as *const libc::timeval as *const libc::c_void,
            std::mem::size_of::<libc::timeval>() as libc::socklen_t,
        );
    }
}

#[cfg(not(target_os = "linux"))]
pub fn serve(_port: u32, _socket: &str) -> ! {
    die("serve-vsock: vsock is only available on Linux");
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_conversations_and_status_pass() {
        let parse = |s: &str| serde_json::from_str::<Request>(s).unwrap();
        assert!(allowed(&parse(r#"{"op":"ping"}"#)));
        assert!(allowed(&parse(r#"{"op":"stats"}"#)));
        assert!(!allowed(&parse(r#"{"op":"chat","prompt":"hi"}"#)));
        assert!(allowed(&parse(r#"{"op":"chat_messages","messages":[{"role":"user","content":"hi"}]}"#)));
        assert!(!allowed(&parse(r#"{"op":"load_model","path":"/x.gguf"}"#)));
        assert!(!allowed(&parse(r#"{"op":"browser_navigate","session_id":1,"url":"https://x"}"#)));
        assert!(!allowed(&parse(r#"{"op":"device","name":"pi5"}"#)));
    }
}
