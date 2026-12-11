//! A small HTTP/1.1 server side: request heads, request bodies with Content-Length only, and
//! responses with Content-Length or chunked. Anything ambiguous in a head is refused.

use crate::tls::TlsStream;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

/// The longest request head (request line and headers, blank line included).
pub const MAX_HEAD: usize = 16 << 10;
/// The most header lines in one head.
const MAX_HEADERS: usize = 100;

/// The interim answer to `Expect: 100-continue`.
pub const CONTINUE: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";
/// The end of a chunked body.
pub const LAST_CHUNK: &[u8] = b"0\r\n\r\n";

/// A request's head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    pub method: String,
    /// The target's path, without the query.
    pub path: String,
    /// 0 for HTTP/1.0, 1 for HTTP/1.1.
    pub minor: u8,
    /// Header names in lower case, values without the white space around them, in order.
    pub headers: Vec<(String, String)>,
    pub content_length: usize,
    /// Whether the connection may carry another request after this one.
    pub keep_alive: bool,
    /// `Expect: 100-continue`: the client waits for `CONTINUE` before it sends its body.
    pub expect_continue: bool,
}

impl Head {
    /// Every value of header `name` (lower case).
    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.headers.iter().filter(move |(n, _)| n == name).map(|(_, v)| v.as_str())
    }
}

/// A request refused: the status to answer with, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

fn refuse(status: u16, message: impl Into<String>) -> HttpError {
    HttpError { status, message: message.into() }
}

/// A token character (RFC 9110 5.6.2): what a method or a header name is made of.
fn tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Where the head at the start of `buf` ends (just after its blank line), once it is all there.
/// Bytes before the end are checked as they arrive: a line feed without a carriage return
/// before it, a carriage return without a line feed after it, or a NUL is refused.
pub fn head_end(buf: &[u8]) -> Result<Option<usize>, HttpError> {
    for (i, &b) in buf.iter().enumerate() {
        match b {
            b'\n' if i == 0 || buf[i - 1] != b'\r' => return Err(refuse(400, "a line of the head ends in a bare LF; lines end in CRLF")),
            b'\n' if i >= 3 && &buf[i - 3..i] == b"\r\n\r" => return Ok(Some(i + 1)),
            b'\r' if buf.get(i + 1).is_some_and(|&n| n != b'\n') => return Err(refuse(400, "a bare CR in the head")),
            0 => return Err(refuse(400, "a NUL byte in the head")),
            _ => {}
        }
    }
    Ok(None)
}

/// Parse a head that `head_end` found (the blank line included).
pub fn parse_head(head: &[u8]) -> Result<Head, HttpError> {
    let text = head.strip_suffix(b"\r\n\r\n").ok_or_else(|| refuse(400, "the head does not end in a blank line"))?;
    let mut lines = split_crlf(text);
    let request_line = lines.next().unwrap_or_default();
    let parts: Vec<&[u8]> = request_line.split(|&b| b == b' ').collect();
    let [method, target, version] = parts[..] else {
        return Err(refuse(400, "the request line is not METHOD TARGET VERSION, one space apart"));
    };
    if method.is_empty() || !method.iter().all(|&b| tchar(b)) {
        return Err(refuse(400, "the method is not a token"));
    }
    if target.first() != Some(&b'/') || !target.iter().all(|b| (0x21..=0x7e).contains(b)) {
        return Err(refuse(400, "the target must be a path starting with /"));
    }
    let minor = match version {
        b"HTTP/1.1" => 1,
        b"HTTP/1.0" => 0,
        [b'H', b'T', b'T', b'P', b'/', a, b'.', b] if a.is_ascii_digit() && b.is_ascii_digit() => return Err(refuse(505, "only HTTP/1.1 and HTTP/1.0")),
        _ => return Err(refuse(400, "the request line has no HTTP version")),
    };
    let mut headers = Vec::new();
    for line in lines {
        if headers.len() == MAX_HEADERS {
            return Err(refuse(431, format!("more than {MAX_HEADERS} header lines")));
        }
        if matches!(line.first(), Some(b' ' | b'\t')) {
            return Err(refuse(400, "a header line folded onto the one before (obs-fold)"));
        }
        let colon = line.iter().position(|&b| b == b':').ok_or_else(|| refuse(400, "a header line without a colon"))?;
        let name = &line[..colon];
        if name.is_empty() || !name.iter().all(|&b| tchar(b)) {
            return Err(refuse(400, "a header name that is not a token (white space before the colon?)"));
        }
        let value = trim_ows(&line[colon + 1..]);
        if value.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            return Err(refuse(400, "a control character in a header value"));
        }
        headers.push((String::from_utf8_lossy(name).to_ascii_lowercase(), String::from_utf8_lossy(value).into_owned()));
    }
    let mut head = Head {
        method: String::from_utf8_lossy(method).into_owned(),
        path: String::from_utf8_lossy(target.split(|&b| b == b'?').next().unwrap_or_default()).into_owned(),
        minor,
        headers,
        content_length: 0,
        keep_alive: minor == 1,
        expect_continue: false,
    };
    let lengths: Vec<&str> = head.all("content-length").collect();
    let encodings: Vec<&str> = head.all("transfer-encoding").collect();
    if !encodings.is_empty() {
        if !lengths.is_empty() {
            return Err(refuse(400, "both Content-Length and Transfer-Encoding"));
        }
        if encodings.iter().any(|e| e.to_ascii_lowercase().contains("chunked")) {
            return Err(refuse(411, "chunked request bodies are not accepted: send Content-Length"));
        }
        return Err(refuse(501, "Transfer-Encoding is not supported on requests"));
    }
    match lengths[..] {
        [] => {}
        [v] if !v.is_empty() && v.len() <= 18 && v.bytes().all(|b| b.is_ascii_digit()) => head.content_length = v.parse().unwrap_or(usize::MAX),
        [_] => return Err(refuse(400, "Content-Length is not a number")),
        _ => return Err(refuse(400, "more than one Content-Length")),
    }
    match head.all("host").count() {
        0 if minor == 1 => return Err(refuse(400, "no Host header")),
        0 | 1 => {}
        _ => return Err(refuse(400, "more than one Host header")),
    }
    let options: Vec<String> = head.all("connection").flat_map(|v| v.split(',')).map(|o| o.trim().to_ascii_lowercase()).collect();
    if options.iter().any(|o| o == "close") {
        head.keep_alive = false;
    } else if options.iter().any(|o| o == "keep-alive") {
        head.keep_alive = true;
    }
    let expect: Vec<&str> = head.all("expect").collect();
    match expect[..] {
        [] => {}
        [v] if v.eq_ignore_ascii_case("100-continue") => head.expect_continue = minor == 1,
        _ => return Err(refuse(417, "only Expect: 100-continue is supported")),
    }
    Ok(head)
}

fn split_crlf(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = Some(text);
    std::iter::from_fn(move || {
        let t = rest?;
        match t.windows(2).position(|w| w == b"\r\n") {
            Some(i) => {
                rest = Some(&t[i + 2..]);
                Some(&t[..i])
            }
            None => {
                rest = None;
                Some(t)
            }
        }
    })
}

fn trim_ows(mut v: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = v {
        v = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = v {
        v = rest;
    }
    v
}

/// Why no request or body was read.
#[derive(Debug)]
pub enum Failure {
    /// The client closed the connection, or sent nothing before the idle timeout: nothing to answer.
    Closed,
    /// Answer with this, then close the connection.
    Refused(HttpError),
}

fn is_timeout(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

/// A client's stream: plain TCP, or TLS over it.
pub enum Stream {
    Plain(TcpStream),
    Tls(Box<TlsStream>),
}

/// A client connection: the stream, and bytes read from it that no request has used yet (the
/// start of a pipelined request).
pub struct Conn {
    stream: Stream,
    buf: Vec<u8>,
}

impl Conn {
    pub fn new(stream: Stream) -> Self {
        Self { stream, buf: Vec::new() }
    }

    /// Read once, waiting at most `wait`.
    fn fill(&mut self, wait: Duration) -> io::Result<usize> {
        let wait = wait.max(Duration::from_millis(1));
        let mut chunk = [0u8; 16 << 10];
        let n = match &mut self.stream {
            Stream::Plain(s) => {
                s.set_read_timeout(Some(wait))?;
                s.read(&mut chunk)?
            }
            Stream::Tls(s) => s.read_within(&mut chunk, wait)?,
        };
        self.buf.extend_from_slice(&chunk[..n]);
        Ok(n)
    }

    /// Send all of `data` (each write to the socket waits at most its write timeout).
    pub fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        match &mut self.stream {
            Stream::Plain(s) => s.write_all(data),
            Stream::Tls(s) => s.write_all(data),
        }
    }

    /// Close the connection (TLS: with close_notify).
    pub fn close(&mut self) {
        match &mut self.stream {
            Stream::Plain(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
            Stream::Tls(s) => s.close(),
        }
    }

    /// The next request's head: its first byte within `idle`, all of it within `limit` of that.
    pub fn read_head(&mut self, idle: Duration, limit: Duration) -> Result<Head, Failure> {
        if self.buf.is_empty() && !matches!(self.fill(idle), Ok(1..)) {
            return Err(Failure::Closed);
        }
        let deadline = Instant::now() + limit;
        loop {
            // Blank lines before a request are skipped (RFC 9112 2.2).
            let blank = self.buf.chunks(2).take_while(|c| *c == b"\r\n").count();
            self.buf.drain(..blank * 2);
            match head_end(&self.buf).map_err(Failure::Refused)? {
                Some(end) if end > MAX_HEAD => break,
                Some(end) => {
                    let head = parse_head(&self.buf[..end]);
                    self.buf.drain(..end);
                    return head.map_err(Failure::Refused);
                }
                None if self.buf.len() >= MAX_HEAD => break,
                None => {}
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Failure::Refused(refuse(408, "the request head took too long")));
            }
            match self.fill(left) {
                Ok(0) => return Err(Failure::Closed),
                Ok(_) => {}
                Err(e) if is_timeout(&e) => return Err(Failure::Refused(refuse(408, "the request head took too long"))),
                Err(_) => return Err(Failure::Closed),
            }
        }
        Err(Failure::Refused(refuse(431, format!("the request head is longer than {MAX_HEAD} bytes"))))
    }

    /// The body of `len` bytes, all of it within `limit`.
    pub fn read_body(&mut self, len: usize, limit: Duration) -> Result<Vec<u8>, Failure> {
        let deadline = Instant::now() + limit;
        while self.buf.len() < len {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Failure::Refused(refuse(408, "the request body took too long")));
            }
            match self.fill(left) {
                Ok(0) => return Err(Failure::Closed),
                Ok(_) => {}
                Err(e) if is_timeout(&e) => return Err(Failure::Refused(refuse(408, "the request body took too long"))),
                Err(_) => return Err(Failure::Closed),
            }
        }
        Ok(self.buf.drain(..len).collect())
    }

    /// Whether the client has closed its side or reset the connection, checked without
    /// waiting and without taking any byte it sent. (A client that only shuts down its
    /// sending side while it waits reads as gone too.)
    pub fn client_gone(&mut self) -> bool {
        let s = match &mut self.stream {
            Stream::Plain(s) => s,
            Stream::Tls(s) => return s.client_gone(),
        };
        let mut b = [0u8; 1];
        // SAFETY: `b` is valid for writes of one byte; MSG_PEEK leaves the byte in the socket.
        let n = unsafe { libc::recv(s.as_raw_fd(), b.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        match n {
            0 => true,
            n if n > 0 => false,
            _ => !matches!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted),
        }
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        417 => "Expectation Failed",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "Unknown",
    }
}

fn status_and_headers(status: u16, headers: &[(&str, &str)], keep_alive: bool) -> String {
    let mut s = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    for (name, value) in headers {
        s.push_str(&format!("{name}: {value}\r\n"));
    }
    s.push_str(if keep_alive { "Connection: keep-alive\r\n" } else { "Connection: close\r\n" });
    s
}

/// A whole response, with Content-Length.
pub fn response(status: u16, headers: &[(&str, &str)], body: &[u8], keep_alive: bool) -> Vec<u8> {
    let mut s = status_and_headers(status, headers, keep_alive);
    s.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    let mut out = s.into_bytes();
    out.extend_from_slice(body);
    out
}

/// The head of a streamed response: chunked, or (for an HTTP/1.0 client) a body that ends
/// when the connection closes.
pub fn stream_head(status: u16, headers: &[(&str, &str)], chunked: bool, keep_alive: bool) -> Vec<u8> {
    let mut s = status_and_headers(status, headers, keep_alive && chunked);
    if chunked {
        s.push_str("Transfer-Encoding: chunked\r\n");
    }
    s.push_str("\r\n");
    s.into_bytes()
}

/// `data` as one chunk of a chunked body (`data` must not be empty: that is the last chunk).
pub fn chunk(data: &[u8]) -> Vec<u8> {
    debug_assert!(!data.is_empty());
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Head, HttpError> {
        let bytes = text.as_bytes();
        let end = head_end(bytes)?.expect("a whole head");
        assert_eq!(end, bytes.len());
        parse_head(bytes)
    }

    fn status(text: &str) -> u16 {
        match parse(text) {
            Ok(h) => panic!("parsed: {h:?}"),
            Err(e) => e.status,
        }
    }

    #[test]
    fn a_head_ends_at_its_blank_line_and_bare_line_ends_are_refused() {
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: a\r\n").unwrap(), None);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: a\r\n\r\n").unwrap(), Some(27));
        // What follows the head (a body, the next request) is not looked at.
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: a\r\n\r\nbody\n\r\0").unwrap(), Some(27));
        assert_eq!(head_end(b"GET / HTTP/1.1\nHost: a\n\n").unwrap_err().status, 400);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: a\n").unwrap_err().status, 400);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: a\rb\r\n\r\n").unwrap_err().status, 400);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: \0\r\n\r\n").unwrap_err().status, 400);
        // A CR at the end may still be followed by its LF.
        assert_eq!(head_end(b"GET / HTTP/1.1\r").unwrap(), None);
    }

    #[test]
    fn a_good_head_is_read() {
        let h = parse("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 12\r\nAuthorization:  Bearer abc \t\r\nX-Empty:\r\n\r\n").unwrap();
        assert_eq!((h.method.as_str(), h.path.as_str(), h.minor, h.content_length, h.keep_alive, h.expect_continue), ("POST", "/v1/chat/completions", 1, 12, true, false));
        assert_eq!(h.all("authorization").collect::<Vec<_>>(), ["Bearer abc"]);
        assert_eq!(h.all("x-empty").collect::<Vec<_>>(), [""]);
        // Keep-alive: HTTP/1.1 unless closed, HTTP/1.0 only when asked.
        assert!(!parse("GET / HTTP/1.1\r\nHost: a\r\nConnection: Close\r\n\r\n").unwrap().keep_alive);
        assert!(!parse("GET / HTTP/1.1\r\nHost: a\r\nConnection: keep-alive, close\r\n\r\n").unwrap().keep_alive);
        assert!(!parse("GET / HTTP/1.0\r\n\r\n").unwrap().keep_alive);
        assert!(parse("GET / HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n").unwrap().keep_alive);
        assert!(parse("POST / HTTP/1.1\r\nHost: a\r\nExpect: 100-Continue\r\nContent-Length: 5\r\n\r\n").unwrap().expect_continue);
        assert!(!parse("POST / HTTP/1.0\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n").unwrap().expect_continue);
    }

    #[test]
    fn malformed_or_ambiguous_heads_are_refused() {
        for (text, want) in [
            ("GET  / HTTP/1.1\r\nHost: a\r\n\r\n", 400),
            ("GET / HTTP/1.1 \r\nHost: a\r\n\r\n", 400),
            ("GET /\r\nHost: a\r\n\r\n", 400),
            ("GET / http/1.1\r\nHost: a\r\n\r\n", 400),
            ("GET / HTTP/2.0\r\nHost: a\r\n\r\n", 505),
            ("GET http://a/ HTTP/1.1\r\nHost: a\r\n\r\n", 400),
            ("G(T / HTTP/1.1\r\nHost: a\r\n\r\n", 400),
            ("GET /a\u{7f} HTTP/1.1\r\nHost: a\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\nX-A: b\r\n folded\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost : a\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\nBad Name: b\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\n: b\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\nNoColon\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nHost: a\r\nX-A: b\x01c\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 5, 5\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: +5\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: \r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 99999999999999999999\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n", 411),
            ("POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\n\r\n", 501),
            ("POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n", 400),
            ("POST / HTTP/1.1\r\nHost: a\r\nExpect: something\r\n\r\n", 417),
        ] {
            assert_eq!(status(text), want, "{text:?}");
        }
        let many = format!("GET / HTTP/1.1\r\nHost: a\r\n{}\r\n", "X-A: b\r\n".repeat(MAX_HEADERS));
        assert_eq!(status(&many), 431);
    }

    /// The data of a chunked body, and what follows it.
    fn dechunk(mut b: &[u8]) -> (Vec<u8>, &[u8]) {
        let mut out = Vec::new();
        loop {
            let line = b.windows(2).position(|w| w == b"\r\n").unwrap();
            let len = usize::from_str_radix(std::str::from_utf8(&b[..line]).unwrap(), 16).unwrap();
            b = &b[line + 2..];
            if len == 0 {
                assert!(b.starts_with(b"\r\n"));
                return (out, &b[2..]);
            }
            out.extend_from_slice(&b[..len]);
            assert_eq!(&b[len..len + 2], b"\r\n");
            b = &b[len + 2..];
        }
    }

    #[test]
    fn responses_carry_their_length_and_chunks_theirs() {
        let r = response(404, &[("Content-Type", "application/json")], b"{}", true);
        assert_eq!(r, b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: 2\r\n\r\n{}");
        assert_eq!(chunk(b"hello"), b"5\r\nhello\r\n");
        let big = vec![b'x'; 300];
        assert!(chunk(&big).starts_with(b"12c\r\nxxx"));
        let mut body = Vec::new();
        for piece in ["data: a\n\n", "data: é\n\n", &"z".repeat(4096)] {
            body.extend(chunk(piece.as_bytes()));
        }
        body.extend_from_slice(LAST_CHUNK);
        body.extend_from_slice(b"NEXT");
        let (data, rest) = dechunk(&body);
        assert_eq!(data, format!("data: a\n\ndata: é\n\n{}", "z".repeat(4096)).into_bytes());
        assert_eq!(rest, b"NEXT");
        let h = String::from_utf8(stream_head(200, &[("Content-Type", "text/event-stream")], true, true)).unwrap();
        assert!(h.contains("Transfer-Encoding: chunked\r\n") && h.contains("Connection: keep-alive") && h.ends_with("\r\n\r\n"));
        let h = String::from_utf8(stream_head(200, &[], false, true)).unwrap();
        assert!(!h.contains("Transfer-Encoding") && h.contains("Connection: close"));
    }
}
