//! A checking egress proxy for the headless browser: one per fetch, on `127.0.0.1:0`.
//!
//! It accepts only `CONNECT host:443`. The host must pass the same rules as the URL check
//! (a name, not an IP address in any notation, not a local name, on the session's
//! allowlist). The proxy resolves the name itself, refuses it when any address it gets is
//! not public, and connects to a checked address (no second lookup, so no rebinding gap).
//! Redirects and sub-resources on other hosts need a CONNECT of their own, so they are
//! checked the same way. Every decision is recorded.
//!
//! Any local process can connect to the port while it is open. It gets nothing the
//! session is not allowed anyway: tunnels to port 443 of the allowed names.

use crate::{is_non_public_ip, parse_authority, SessionPolicy};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Limits of one proxy.
#[derive(Debug, Clone)]
pub struct ProxyLimits {
    /// Longest request head (request line and headers).
    pub head_bytes: usize,
    /// Time allowed for the whole request head.
    pub head_timeout: Duration,
    /// Connections open at once (tunnels and heads being read).
    pub max_connections: usize,
    /// A tunnel with no bytes either way for this long is closed.
    pub idle_timeout: Duration,
    /// Time allowed for the name lookup.
    pub resolve_timeout: Duration,
    /// Time allowed for each connection attempt upstream.
    pub connect_timeout: Duration,
}

impl Default for ProxyLimits {
    fn default() -> Self {
        Self {
            head_bytes: 8 * 1024,
            head_timeout: Duration::from_secs(5),
            max_connections: 32,
            idle_timeout: Duration::from_secs(30),
            resolve_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
        }
    }
}

/// One decision of the proxy, for the audit log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyDecision {
    /// The method, as sent (cut to 16 bytes).
    pub method: String,
    /// The host in normal form when it could be parsed, else the target as sent (cut to 256 bytes).
    pub host: String,
    pub port: Option<u16>,
    /// A tunnel was opened.
    pub allowed: bool,
    pub reason: String,
    /// The address connected to, or the address that got the name refused.
    pub addr: Option<SocketAddr>,
}

/// Most decisions kept; later ones are counted only.
const MAX_DECISIONS: usize = 1024;

pub(crate) type ResolveFn = dyn Fn(&str) -> io::Result<Vec<IpAddr>> + Send + Sync;
pub(crate) type ConnectFn = dyn Fn(SocketAddr, Duration) -> io::Result<TcpStream> + Send + Sync;

struct Shared {
    policy: SessionPolicy,
    limits: ProxyLimits,
    resolve: Box<ResolveFn>,
    connect: Box<ConnectFn>,
    stop: AtomicBool,
    decisions: Mutex<(Vec<ProxyDecision>, usize)>,
    /// Open sockets by connection, shut down on stop to wake every blocked thread.
    sockets: Mutex<HashMap<u64, Vec<TcpStream>>>,
    handlers: Mutex<Vec<JoinHandle<()>>>,
    active: AtomicUsize,
    next_id: AtomicU64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn record(&self, d: ProxyDecision) {
        let mut g = lock(&self.decisions);
        if g.0.len() < MAX_DECISIONS {
            g.0.push(d);
        } else {
            g.1 += 1;
        }
    }

    /// Keep a clone of `s` for shutdown. False when the proxy is stopping (then `s` is
    /// shut down here).
    fn register(&self, id: u64, s: &TcpStream) -> bool {
        let mut g = lock(&self.sockets);
        if self.stop.load(Ordering::SeqCst) {
            let _ = s.shutdown(Shutdown::Both);
            return false;
        }
        if let Ok(c) = s.try_clone() {
            g.entry(id).or_default().push(c);
        }
        true
    }
}

/// A running proxy. Dropping it (or `stop`) stops accepting, closes every connection and
/// joins its threads.
pub struct EgressProxy {
    addr: SocketAddr,
    shared: Arc<Shared>,
    accept: Option<JoinHandle<()>>,
}

impl EgressProxy {
    /// A proxy for `policy` with the system resolver and plain TCP connections.
    pub fn start(policy: &SessionPolicy) -> io::Result<Self> {
        Self::start_with_limits(policy, ProxyLimits::default())
    }

    /// `start` with other limits.
    pub fn start_with_limits(policy: &SessionPolicy, limits: ProxyLimits) -> io::Result<Self> {
        let t = limits.resolve_timeout;
        Self::start_with(policy, limits, Box::new(move |h| system_resolve(h, t)), Box::new(|a, t| TcpStream::connect_timeout(&a, t)))
    }

    /// A proxy with its own resolver and connector (tests). The addresses from `resolve`
    /// are checked before `connect` sees any of them.
    pub(crate) fn start_with(
        policy: &SessionPolicy,
        limits: ProxyLimits,
        resolve: Box<ResolveFn>,
        connect: Box<ConnectFn>,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            policy: policy.clone(),
            limits,
            resolve,
            connect,
            stop: AtomicBool::new(false),
            decisions: Mutex::new((Vec::new(), 0)),
            sockets: Mutex::new(HashMap::new()),
            handlers: Mutex::new(Vec::new()),
            active: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
        });
        let sh = shared.clone();
        let accept = std::thread::Builder::new()
            .name("airt-egress-accept".into())
            .spawn(move || accept_loop(listener, sh))?;
        Ok(Self { addr, shared, accept: Some(accept) })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// The proxy as Chromium's `--proxy-server` value: `http://127.0.0.1:PORT`.
    pub fn proxy_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The decisions so far, and how many more were not kept.
    pub fn decisions(&self) -> (Vec<ProxyDecision>, usize) {
        lock(&self.shared.decisions).clone()
    }

    /// Stop, and return every decision kept.
    pub fn stop(mut self) -> Vec<ProxyDecision> {
        self.shutdown();
        std::mem::take(&mut lock(&self.shared.decisions).0)
    }

    fn shutdown(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(a) = self.accept.take() {
            let _ = a.join();
        }
        for (_, socks) in lock(&self.shared.sockets).drain() {
            for s in socks {
                let _ = s.shutdown(Shutdown::Both);
            }
        }
        let handlers = std::mem::take(&mut *lock(&self.shared.handlers));
        for h in handlers {
            let _ = h.join();
        }
    }
}

impl Drop for EgressProxy {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The system resolver, in a thread of its own so a slow lookup cannot hold the
/// connection past `timeout` (the lookup thread ends by itself later).
fn system_resolve(host: &str, timeout: Duration) -> io::Result<Vec<IpAddr>> {
    let (tx, rx) = mpsc::channel();
    let h = host.to_string();
    std::thread::Builder::new().name("airt-egress-dns".into()).spawn(move || {
        let r = (h.as_str(), 443).to_socket_addrs().map(|a| a.map(|s| s.ip()).collect::<Vec<_>>());
        let _ = tx.send(r);
    })?;
    rx.recv_timeout(timeout)
        .unwrap_or_else(|_| Err(io::Error::new(io::ErrorKind::TimedOut, "name lookup timed out")))
}

fn accept_loop(listener: TcpListener, sh: Arc<Shared>) {
    while !sh.stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((s, _)) => {
                let _ = s.set_nonblocking(false);
                if sh.active.load(Ordering::SeqCst) >= sh.limits.max_connections {
                    sh.record(refusal("-", "-".into(), None, "too many connections"));
                    let _ = s.set_write_timeout(Some(Duration::from_millis(200)));
                    reply(&s, "503 Service Unavailable");
                    continue;
                }
                let id = sh.next_id.fetch_add(1, Ordering::SeqCst);
                if !sh.register(id, &s) {
                    break;
                }
                sh.active.fetch_add(1, Ordering::SeqCst);
                let sh2 = sh.clone();
                let h = std::thread::Builder::new().name("airt-egress-conn".into()).spawn(move || {
                    handle(&sh2, id, s);
                    lock(&sh2.sockets).remove(&id);
                    sh2.active.fetch_sub(1, Ordering::SeqCst);
                });
                let mut hs = lock(&sh.handlers);
                hs.retain(|h| !h.is_finished());
                match h {
                    Ok(h) => hs.push(h),
                    Err(_) => {
                        sh.active.fetch_sub(1, Ordering::SeqCst);
                        lock(&sh.sockets).remove(&id);
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => std::thread::sleep(Duration::from_millis(10)),
        }
    }
}

fn reply(mut s: &TcpStream, status: &str) {
    let extra = if status.starts_with("405") { "Allow: CONNECT\r\n" } else { "" };
    let _ = write!(s, "HTTP/1.1 {status}\r\n{extra}Content-Length: 0\r\nConnection: close\r\n\r\n");
    let _ = s.flush();
}

/// `reply`, then close our side and read a little of what the client still sends: closing
/// with unread input resets the connection, and the client could lose the answer.
fn refuse(mut s: &TcpStream, status: &str) {
    reply(s, status);
    let _ = s.shutdown(Shutdown::Write);
    let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
    let mut sink = [0u8; 4096];
    let mut left: usize = 64 * 1024;
    while left > 0 {
        match s.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn refusal(method: &str, host: String, port: Option<u16>, reason: impl Into<String>) -> ProxyDecision {
    ProxyDecision { method: cut(method, 16), host, port, allowed: false, reason: reason.into(), addr: None }
}

/// Read the request head: bytes up to and including the blank line, within the size and
/// time limits. Returns the head and any bytes read past it.
fn read_head(sh: &Shared, s: &mut TcpStream) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let deadline = Instant::now() + sh.limits.head_timeout;
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let rest = buf.split_off(end + 4);
            return Ok((buf, rest));
        }
        if buf.len() > sh.limits.head_bytes {
            return Err("431 Request Header Fields Too Large");
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("408 Request Timeout");
        }
        let _ = s.set_read_timeout(Some(left));
        let room = (sh.limits.head_bytes + 4 - buf.len()).min(chunk.len());
        match s.read(&mut chunk[..room]) {
            Ok(0) => return Err(""),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Err("408 Request Timeout")
            }
            Err(_) => return Err(""),
        }
    }
}

/// The checks for one CONNECT target: the host rules, port 443, a lookup whose every
/// answer is public. Returns the host, port and the addresses to try, or the refusal.
fn check_target(sh: &Shared, target: &str) -> Result<(String, u16, Vec<IpAddr>), ProxyDecision> {
    let no = |host: String, port, reason: String| refusal("CONNECT", host, port, reason);
    let (host, port) = match parse_authority(target) {
        Ok((h, Some(p))) => (h, p),
        Ok((h, None)) => return Err(no(h, None, "CONNECT target without a port".into())),
        Err(e) => return Err(no(cut(target, 256), None, e.to_string())),
    };
    if let Err(e) = sh.policy.check_host(&host) {
        return Err(no(host, Some(port), e.to_string()));
    }
    if port != 443 {
        return Err(no(host, Some(port), "only port 443 is permitted".into()));
    }
    let addrs = match (sh.resolve)(&host) {
        Ok(a) if !a.is_empty() => a,
        Ok(_) => return Err(no(host, Some(port), "the name has no addresses".into())),
        Err(e) => return Err(no(host, Some(port), format!("name lookup failed: {e}"))),
    };
    if let Some(bad) = addrs.iter().find(|a| is_non_public_ip(**a)) {
        let reason = format!("the name resolves to a non-public address ({bad})");
        let addr = Some(SocketAddr::new(*bad, port));
        return Err(ProxyDecision { addr, ..no(host, Some(port), reason) });
    }
    Ok((host, port, addrs))
}

fn handle(sh: &Shared, id: u64, mut client: TcpStream) {
    let (head, early) = match read_head(sh, &mut client) {
        Ok(h) => h,
        Err(status) => {
            if !status.is_empty() {
                sh.record(refusal("-", "-".into(), None, status));
                refuse(&client, status);
            }
            return;
        }
    };
    let text = String::from_utf8_lossy(&head);
    let line = text.split("\r\n").next().unwrap_or("");
    let parts: Vec<&str> = line.split(' ').collect();
    let [method, target, version] = parts[..] else {
        sh.record(refusal("-", cut(line, 256), None, "malformed request line"));
        refuse(&client, "400 Bad Request");
        return;
    };
    if method != "CONNECT" {
        sh.record(refusal(method, cut(target, 256), None, "only CONNECT is permitted"));
        refuse(&client, "405 Method Not Allowed");
        return;
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        sh.record(refusal(method, cut(target, 256), None, "unsupported HTTP version"));
        refuse(&client, "400 Bad Request");
        return;
    }
    let (host, port, addrs) = match check_target(sh, target) {
        Ok(t) => t,
        Err(d) => {
            sh.record(d);
            refuse(&client, "403 Forbidden");
            return;
        }
    };

    // Connect to the checked addresses only, in order.
    let mut last_err = String::new();
    let mut upstream = None;
    for ip in &addrs {
        if sh.stop.load(Ordering::SeqCst) {
            return;
        }
        let a = SocketAddr::new(*ip, port);
        match (sh.connect)(a, sh.limits.connect_timeout) {
            Ok(u) => {
                upstream = Some((u, a));
                break;
            }
            Err(e) => last_err = format!("connect to {a} failed: {e}"),
        }
    }
    let Some((up, addr)) = upstream else {
        sh.record(refusal(method, host, Some(port), last_err));
        refuse(&client, "502 Bad Gateway");
        return;
    };
    if !sh.register(id, &up) {
        return;
    }
    sh.record(ProxyDecision {
        method: method.into(),
        host,
        port: Some(port),
        allowed: true,
        reason: "allowed".into(),
        addr: Some(addr),
    });
    if client.write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n").is_err() {
        return;
    }
    tunnel(sh, client, up, early);
}

/// Copy bytes both ways until both sides end, the tunnel is idle for `idle_timeout`, or
/// the proxy stops.
fn tunnel(sh: &Shared, client: TcpStream, up: TcpStream, early: Vec<u8>) {
    let start = Instant::now();
    let last = Arc::new(AtomicU64::new(0));
    let poll = sh.limits.idle_timeout.min(Duration::from_millis(250));
    let (Ok(c2), Ok(u2)) = (client.try_clone(), up.try_clone()) else {
        return;
    };
    for s in [&client, &up] {
        let _ = s.set_read_timeout(Some(poll));
        let _ = s.set_write_timeout(Some(sh.limits.idle_timeout));
    }
    if !early.is_empty() && (&up).write_all(&early).is_err() {
        return;
    }
    let idle = sh.limits.idle_timeout;
    let stop = &sh.stop;
    std::thread::scope(|scope| {
        let l2 = last.clone();
        scope.spawn(move || pump(u2, c2, start, &l2, idle, stop));
        pump(client, up, start, &last, idle, stop);
    });
}

fn pump(mut from: TcpStream, mut to: TcpStream, start: Instant, last: &AtomicU64, idle: Duration, stop: &AtomicBool) {
    let mut buf = [0u8; 16 * 1024];
    loop {
        match from.read(&mut buf) {
            Ok(0) => {
                let _ = to.shutdown(Shutdown::Write);
                return;
            }
            Ok(n) => {
                if to.write_all(&buf[..n]).is_err() {
                    break;
                }
                last.store(start.elapsed().as_millis() as u64, Ordering::SeqCst);
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                // The other direction may store a later time between the two reads.
                let quiet = (start.elapsed().as_millis() as u64).saturating_sub(last.load(Ordering::SeqCst));
                if stop.load(Ordering::SeqCst) || quiet >= idle.as_millis() as u64 {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    let _ = from.shutdown(Shutdown::Both);
    let _ = to.shutdown(Shutdown::Both);
}

/// A proxy with a fixed resolver and a connector that sends the one public test address
/// to a local port, for tests that must not touch the network.
#[cfg(test)]
pub(crate) mod testkit {
    use super::*;

    /// The public-looking address the test names resolve to.
    pub const PUBLIC: IpAddr = IpAddr::V4(Ipv4Addr::new(93, 184, 215, 14));

    /// `allowed.test` and its subdomains resolve to `PUBLIC`, except `private.allowed.test`
    /// (10.0.0.7), `loop.allowed.test` (127.0.0.1) and `mixed.allowed.test` (`PUBLIC` and
    /// 127.0.0.1). `evil.test` resolves to `PUBLIC` too, so only the allowlist keeps it out.
    pub fn resolve(host: &str) -> io::Result<Vec<IpAddr>> {
        let lo = IpAddr::V4(Ipv4Addr::LOCALHOST);
        Ok(match host {
            "private.allowed.test" => vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7))],
            "loop.allowed.test" => vec![lo],
            "mixed.allowed.test" => vec![PUBLIC, lo],
            h if h == "allowed.test" || h.ends_with(".allowed.test") || h == "evil.test" => vec![PUBLIC],
            _ => return Err(io::Error::new(io::ErrorKind::NotFound, "no such test name")),
        })
    }

    /// A proxy allowing `allowed.test`, whose connector sends `PUBLIC:443` to
    /// `127.0.0.1:target` and refuses any other address. Every address the connector is
    /// asked for is kept in the returned list.
    pub fn proxy(limits: ProxyLimits, target: u16) -> (EgressProxy, Arc<Mutex<Vec<SocketAddr>>>) {
        let mut policy = SessionPolicy::default();
        policy.grant(crate::Capability::BrowserNavigate { allowed_domains: vec!["allowed.test".into()] });
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        let connect = move |a: SocketAddr, t: Duration| {
            lock(&s2).push(a);
            if a == SocketAddr::new(PUBLIC, 443) {
                TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, target)), t)
            } else {
                Err(io::Error::new(io::ErrorKind::PermissionDenied, "test connector: unexpected address"))
            }
        };
        let p = EgressProxy::start_with(&policy, limits, Box::new(resolve), Box::new(connect)).unwrap();
        (p, seen)
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::{proxy, PUBLIC};
    use super::*;

    /// An echo server on 127.0.0.1; it stops when dropped.
    struct Echo {
        port: u16,
        stop: Arc<AtomicBool>,
        conns: Arc<AtomicUsize>,
        eofs: Arc<AtomicUsize>,
        thread: Option<JoinHandle<()>>,
    }

    impl Echo {
        fn start() -> Self {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.set_nonblocking(true).unwrap();
            let port = l.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let (conns, eofs) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let (st, c, e) = (stop.clone(), conns.clone(), eofs.clone());
            let thread = std::thread::spawn(move || {
                while !st.load(Ordering::SeqCst) {
                    match l.accept() {
                        Ok((mut s, _)) => {
                            c.fetch_add(1, Ordering::SeqCst);
                            let e = e.clone();
                            std::thread::spawn(move || {
                                s.set_nonblocking(false).unwrap();
                                s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                                let mut b = [0u8; 4096];
                                while let Ok(n) = s.read(&mut b) {
                                    if n == 0 || s.write_all(&b[..n]).is_err() {
                                        break;
                                    }
                                }
                                e.fetch_add(1, Ordering::SeqCst);
                            });
                        }
                        Err(_) => std::thread::sleep(Duration::from_millis(5)),
                    }
                }
            });
            Echo { port, stop, conns, eofs, thread: Some(thread) }
        }
    }

    impl Drop for Echo {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    fn connect(p: &EgressProxy) -> TcpStream {
        let s = TcpStream::connect(p.local_addr()).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s
    }

    /// Send `head` and return the status line of the answer.
    fn ask(p: &EgressProxy, head: &[u8]) -> String {
        let mut s = connect(p);
        let _ = s.write_all(head);
        status(&mut s)
    }

    fn status(s: &mut TcpStream) -> String {
        let mut got = Vec::new();
        let mut b = [0u8; 1];
        while !got.ends_with(b"\r\n\r\n") {
            match s.read(&mut b) {
                Ok(1) => got.push(b[0]),
                _ => break,
            }
        }
        String::from_utf8_lossy(&got).lines().next().unwrap_or("").to_string()
    }

    fn last(p: &EgressProxy) -> ProxyDecision {
        // The decision is recorded before the answer is written.
        p.decisions().0.last().cloned().unwrap()
    }

    #[test]
    fn other_methods_are_refused() {
        let (p, seen) = proxy(ProxyLimits::default(), 1);
        for head in [
            "GET http://allowed.test/ HTTP/1.1\r\nHost: allowed.test\r\n\r\n",
            "GET / HTTP/1.1\r\nHost: allowed.test\r\n\r\n",
            "POST https://allowed.test/ HTTP/1.1\r\n\r\n",
            "connect allowed.test:443 HTTP/1.1\r\n\r\n",
        ] {
            assert!(ask(&p, head.as_bytes()).starts_with("HTTP/1.1 405"), "{head}");
            assert!(!last(&p).allowed);
        }
        assert!(ask(&p, b"CONNECT allowed.test:443\r\n\r\n").starts_with("HTTP/1.1 400"));
        assert!(ask(&p, b"CONNECT allowed.test:443 HTTP/2\r\n\r\n").starts_with("HTTP/1.1 400"));
        assert!(ask(&p, b"\r\n\r\n").starts_with("HTTP/1.1 400"));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn only_port_443() {
        let (p, seen) = proxy(ProxyLimits::default(), 1);
        for t in ["allowed.test:80", "allowed.test:8443", "allowed.test", "allowed.test:", "allowed.test:0"] {
            assert!(ask(&p, format!("CONNECT {t} HTTP/1.1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"), "{t}");
        }
        let d = p.decisions().0;
        assert_eq!(d[0].port, Some(80));
        assert!(d[0].reason.contains("443"), "{:?}", d[0]);
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn ip_literals_and_local_names_are_refused() {
        let (p, seen) = proxy(ProxyLimits::default(), 1);
        for t in [
            "127.0.0.1:443", "[::1]:443", "0x7f000001:443", "2130706433:443", "127.1:443",
            "93.184.215.14:443", "[::ffff:127.0.0.1]:443", "localhost:443", "a.localhost:443",
            "allowed.test@evil.test:443", "allowed.test%2e:443", "ALLOWED.TEST.evil.test:443",
        ] {
            assert!(ask(&p, format!("CONNECT {t} HTTP/1.1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"), "{t}");
        }
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn hosts_off_the_allowlist_are_refused() {
        let (p, seen) = proxy(ProxyLimits::default(), 1);
        assert!(ask(&p, b"CONNECT evil.test:443 HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 403"));
        let d = last(&p);
        assert_eq!((d.host.as_str(), d.port, d.allowed), ("evil.test", Some(443), false));
        assert!(d.reason.contains("allowlist"), "{d:?}");
        assert!(ask(&p, b"CONNECT notallowed.test:443 HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 403"));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn names_with_non_public_addresses_are_refused() {
        let (p, seen) = proxy(ProxyLimits::default(), 1);
        for (name, bad) in [
            ("private.allowed.test", "10.0.0.7:443"),
            ("loop.allowed.test", "127.0.0.1:443"),
            // One public answer does not make up for a private one.
            ("mixed.allowed.test", "127.0.0.1:443"),
        ] {
            assert!(ask(&p, format!("CONNECT {name}:443 HTTP/1.1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"));
            let d = last(&p);
            assert_eq!(d.host, name);
            assert_eq!(d.addr, Some(bad.parse().unwrap()));
            assert!(d.reason.contains("non-public"), "{d:?}");
        }
        assert!(ask(&p, b"CONNECT nosuch.test:443 HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 403"));
        // The connector never saw any of these addresses.
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn heads_too_large_or_too_slow_are_refused() {
        let limits = ProxyLimits { head_timeout: Duration::from_millis(300), ..Default::default() };
        let (p, _) = proxy(limits, 1);
        let big = format!("CONNECT allowed.test:443 HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(9000));
        assert!(ask(&p, big.as_bytes()).starts_with("HTTP/1.1 431"));

        let t = Instant::now();
        let mut s = connect(&p);
        s.write_all(b"CONNECT allowed.test:443 HTTP/1.1\r\n").unwrap();
        assert!(status(&mut s).starts_with("HTTP/1.1 408"));
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        // A byte at a time does not stretch the time limit either.
        let t = Instant::now();
        let mut s = connect(&p);
        for b in b"CONNECT allowed.test:443 HTTP/1.1\r\n" {
            if s.write_all(&[*b]).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(status(&mut s).starts_with("HTTP/1.1 408"));
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    }

    #[test]
    fn a_tunnel_carries_bytes_both_ways() {
        let echo = Echo::start();
        let (p, seen) = proxy(ProxyLimits::default(), echo.port);
        let mut s = connect(&p);
        // Bytes sent right after the head go through too.
        s.write_all(b"CONNECT Allowed.Test.:443 HTTP/1.1\r\nHost: allowed.test:443\r\n\r\nearly").unwrap();
        assert_eq!(status(&mut s), "HTTP/1.1 200 Connection Established");
        let mut b = [0u8; 5];
        s.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"early");
        let big: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        let mut w = s.try_clone().unwrap();
        let big2 = big.clone();
        let writer = std::thread::spawn(move || w.write_all(&big2).unwrap());
        let mut back = vec![0u8; big.len()];
        s.read_exact(&mut back).unwrap();
        writer.join().unwrap();
        assert!(back == big);
        let d = last(&p);
        assert!(d.allowed);
        assert_eq!((d.host.as_str(), d.port, d.addr), ("allowed.test", Some(443), Some(SocketAddr::new(PUBLIC, 443))));
        assert_eq!(*seen.lock().unwrap(), vec![SocketAddr::new(PUBLIC, 443)]);
    }

    #[test]
    fn stopping_closes_every_tunnel() {
        let echo = Echo::start();
        let (p, _) = proxy(ProxyLimits::default(), echo.port);
        let mut tunnels = Vec::new();
        for _ in 0..3 {
            let mut s = connect(&p);
            s.write_all(b"CONNECT allowed.test:443 HTTP/1.1\r\n\r\n").unwrap();
            assert!(status(&mut s).starts_with("HTTP/1.1 200"));
            tunnels.push(s);
        }
        // One more that is only half way through its head.
        let mut half = connect(&p);
        half.write_all(b"CONNECT allowed").unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let t = Instant::now();
        let decisions = p.stop();
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        assert_eq!(decisions.iter().filter(|d| d.allowed).count(), 3);
        for mut s in tunnels.into_iter().chain([half]) {
            let mut b = [0u8; 1];
            assert!(matches!(s.read(&mut b), Ok(0) | Err(_)));
        }
        let t = Instant::now();
        while echo.eofs.load(Ordering::SeqCst) < 3 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(echo.eofs.load(Ordering::SeqCst), 3);
        assert_eq!(echo.conns.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn idle_tunnels_are_closed() {
        let echo = Echo::start();
        let limits = ProxyLimits { idle_timeout: Duration::from_millis(300), ..Default::default() };
        let (p, _) = proxy(limits, echo.port);
        let mut s = connect(&p);
        s.write_all(b"CONNECT allowed.test:443 HTTP/1.1\r\n\r\n").unwrap();
        assert!(status(&mut s).starts_with("HTTP/1.1 200"));
        let t = Instant::now();
        let mut b = [0u8; 1];
        assert!(matches!(s.read(&mut b), Ok(0) | Err(_)));
        assert!(t.elapsed() >= Duration::from_millis(250) && t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    }

    #[test]
    fn connections_are_capped() {
        let echo = Echo::start();
        let limits = ProxyLimits { max_connections: 2, ..Default::default() };
        let (p, _) = proxy(limits, echo.port);
        let mut open = Vec::new();
        for _ in 0..2 {
            let mut s = connect(&p);
            s.write_all(b"CONNECT allowed.test:443 HTTP/1.1\r\n\r\n").unwrap();
            assert!(status(&mut s).starts_with("HTTP/1.1 200"));
            open.push(s);
        }
        // The answer comes at once, before any head is read.
        assert!(status(&mut connect(&p)).starts_with("HTTP/1.1 503"));
        assert_eq!(last(&p).reason, "too many connections");
        drop(open);
        // Room again once those are gone.
        let t = Instant::now();
        loop {
            if ask(&p, b"CONNECT allowed.test:443 HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 200") {
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
