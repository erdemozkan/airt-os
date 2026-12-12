//! The gateway's connections: one thread each, requests read with `http`, answered from the
//! daemon's socket.

use crate::api::{self, ApiError, ChatCall, Reply};
use crate::http::{self, Conn, Failure, Head, Stream};
use crate::keys::{self, InFlight, Key, Limiter, Refused};
use crate::tls;
use airt_protocol::{read_message, write_message, ProtocolError, Request, Response};
use serde_json::json;
use std::io::{BufReader, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long the model's name is taken from the last `stats` before asking again.
const MODEL_NAME_FOR: Duration = Duration::from_secs(60);
/// How long a health check or a `stats` waits for the daemon.
const DAEMON_QUICK: Duration = Duration::from_secs(3);
/// How long a health check's answer serves for: at most one daemon connection per this time,
/// however many clients ask.
const HEALTH_FOR: Duration = Duration::from_secs(1);
/// While a chat waits for the daemon's next frame, how often it checks whether its client
/// has gone and whether its time is up.
const WATCH_EVERY: Duration = Duration::from_millis(250);

pub struct Config {
    /// The daemon's socket; None: `airt_protocol::socket_path()` at each request.
    pub socket: Option<PathBuf>,
    /// `AIRT_GATEWAY_MAX_CONNECTIONS`.
    pub max_connections: usize,
    /// `AIRT_GATEWAY_MAX_BODY`: the largest request body.
    pub max_body: usize,
    /// For a request's head (from its first byte) and its body.
    pub head_timeout: Duration,
    pub body_timeout: Duration,
    /// For the first byte of a connection's next request.
    pub idle_timeout: Duration,
    /// For each write to a client.
    pub write_timeout: Duration,
    /// For each frame from the daemon (a chat waits its turn behind the others).
    pub daemon_timeout: Duration,
    /// `AIRT_GATEWAY_MAX_CHAT_SECONDS`: for a whole chat, from the request to the last frame.
    pub max_chat: Duration,
    /// `AIRT_GATEWAY_MAX_TOKENS`: a reply's length when the request gives none, and the most
    /// it may ask for (more is clamped).
    pub max_tokens: u32,
    pub limits: keys::Limits,
    /// HTTPS with this certificate and key (`AIRT_GATEWAY_TLS_CERT`, `AIRT_GATEWAY_TLS_KEY`);
    /// None: plain HTTP.
    pub tls: Option<Arc<rustls::ServerConfig>>,
    /// For the whole TLS handshake, from the connection's start.
    pub handshake_timeout: Duration,
}

/// Who may use `/v1/`.
pub enum Auth {
    Keys(Vec<Key>),
    /// No key needed (`AIRT_GATEWAY_NO_AUTH=1` on a loopback address): one shared set of limits.
    Open,
}

pub struct Gateway {
    cfg: Config,
    auth: Auth,
    limiter: Arc<Limiter>,
    /// The loaded model's name and when it was asked for.
    model: Mutex<Option<(String, Instant)>>,
    /// The last health check: whether the daemon answered, and when.
    health: Mutex<Option<(bool, Instant)>>,
}

/// What one request did, for its log line.
struct Exchange {
    key: String,
    status: u16,
    prompt: Option<usize>,
    completion: Option<usize>,
    reused: Option<usize>,
    stop: Option<String>,
    /// The daemon's own time for the prompt and the reply.
    daemon_ms: Option<usize>,
}

/// An answer: its status, extra headers and body; sent with `keep` or closing.
struct Answer {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
}

impl Answer {
    fn json(status: u16, body: serde_json::Value) -> Self {
        Self { status, headers: vec![], body: body.to_string().into_bytes() }
    }

    fn error(e: &ApiError) -> Self {
        let mut a = Self { status: e.status, headers: vec![], body: e.body() };
        if e.status == 401 {
            a.headers.push(("WWW-Authenticate", "Bearer".into()));
        }
        if let Some(s) = e.retry_after {
            a.headers.push(("Retry-After", s.to_string()));
        }
        a
    }

    fn with(mut self, name: &'static str, value: String) -> Self {
        self.headers.push((name, value));
        self
    }
}

fn not_found(head: &Head) -> ApiError {
    ApiError::new(404, "invalid_request_error", Some("unknown_url"), format!("Invalid URL ({} {})", head.method, head.path))
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// `chatcmpl-` and 24 random hex digits.
fn completion_id() -> String {
    use std::io::Read;
    let mut b = [0u8; 12];
    if std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        b.copy_from_slice(&t.to_le_bytes()[..12]);
    }
    format!("chatcmpl-{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())
}

/// Now as `2026-12-10T16:49:05Z`.
fn utc_now() -> String {
    let secs = unix_now();
    let (days, rest) = (secs / 86400, secs % 86400);
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
}

/// A daemon error's status: the daemon's state (no model, too busy, a fault) or the request.
fn daemon_error(message: String) -> ApiError {
    if message.starts_with("no model is loaded") || message.contains("AIRT_MAX_SESSIONS") || message.contains("too many connections") {
        ApiError::new(503, "server_error", None, message)
    } else if message.starts_with("internal error") {
        ApiError::new(500, "server_error", None, message)
    } else {
        ApiError::new(400, "invalid_request_error", None, message)
    }
}

impl Gateway {
    pub fn new(cfg: Config, auth: Auth) -> Arc<Self> {
        let keys = match &auth {
            Auth::Keys(k) => k.len(),
            Auth::Open => 1,
        };
        let limiter = Limiter::new(keys, cfg.limits);
        Arc::new(Self { cfg, auth, limiter, model: Mutex::new(None), health: Mutex::new(None) })
    }

    /// A connection to the daemon, its reads waiting at most `wait`.
    fn daemon(&self, wait: Duration) -> Result<UnixStream, ApiError> {
        let unavailable = |m: String| ApiError::new(503, "server_error", Some("daemon_unavailable"), m);
        let path = match &self.cfg.socket {
            Some(p) => p.clone(),
            None => airt_protocol::socket_path().map_err(unavailable)?,
        };
        let s = UnixStream::connect(&path).map_err(|e| unavailable(format!("the daemon does not answer on {}: {e}", path.display())))?;
        s.set_read_timeout(Some(wait)).map_err(|e| unavailable(e.to_string()))?;
        s.set_write_timeout(Some(DAEMON_QUICK)).map_err(|e| unavailable(e.to_string()))?;
        Ok(s)
    }

    /// One request to the daemon and its one answer.
    fn ask(&self, req: &Request, wait: Duration) -> Result<Response, ApiError> {
        let mut s = self.daemon(wait)?;
        let fail = |e: ProtocolError| ApiError::new(502, "server_error", None, format!("the daemon did not answer: {e}"));
        write_message(&mut s, req).map_err(fail)?;
        read_message(&mut BufReader::new(s)).map_err(fail)
    }

    /// The loaded model's name: from `stats`, asked again after `MODEL_NAME_FOR`. While the
    /// daemon is busy with a chat, `stats` waits for it: then the last name serves for another
    /// `MODEL_NAME_FOR`.
    pub fn model_name(&self) -> Result<String, ApiError> {
        let mut cached = self.model.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((name, _)) = cached.as_ref().filter(|(_, at)| at.elapsed() < MODEL_NAME_FOR) {
            return Ok(name.clone());
        }
        let answer = match self.ask(&Request::Stats, DAEMON_QUICK) {
            Ok(Response::Stats(s)) => Ok(s.model),
            Ok(Response::Error { message }) => Err(daemon_error(message)),
            Ok(_) => Err(ApiError::new(502, "server_error", None, "the daemon answered stats with something else")),
            Err(e) => Err(e),
        };
        match (answer, cached.take()) {
            (Ok(name), _) | (Err(_), Some((name, _))) => {
                *cached = Some((name.clone(), Instant::now()));
                Ok(name)
            }
            (Err(e), None) => Err(e),
        }
    }

    fn key_name(&self, key: usize) -> String {
        match &self.auth {
            Auth::Keys(k) => k[key].name.clone(),
            Auth::Open => "-".into(),
        }
    }

    /// The key a request carries (`Authorization: Bearer KEY`), as an index.
    fn authenticate(&self, head: &Head) -> Result<usize, ApiError> {
        let Auth::Keys(keys) = &self.auth else { return Ok(0) };
        let values: Vec<&str> = head.all("authorization").collect();
        let unauthorized = |m: &str| ApiError::new(401, "invalid_request_error", Some("invalid_api_key"), m);
        let [value] = values[..] else {
            return Err(unauthorized("You didn't provide an API key: send Authorization: Bearer KEY"));
        };
        let given = keys::bearer(value).ok_or_else(|| unauthorized("You didn't provide an API key: send Authorization: Bearer KEY"))?;
        keys::find(keys, given).ok_or_else(|| unauthorized("Incorrect API key provided"))
    }

    fn admit(&self, key: usize) -> Result<InFlight, ApiError> {
        self.limiter.admit(key, Instant::now()).map_err(|r| {
            let (message, retry) = match r {
                Refused::Busy => (format!("this key already has {} requests in flight (AIRT_GATEWAY_KEY_CONCURRENCY)", self.cfg.limits.concurrency), 1),
                Refused::Rate(s) => (format!("this key used its {} requests per minute (AIRT_GATEWAY_KEY_RPM)", self.cfg.limits.rpm), s),
            };
            ApiError { retry_after: Some(retry), ..ApiError::new(429, "requests", Some("rate_limit_exceeded"), message) }
        })
    }
}

/// Write `a`; whether the connection stays open (`keep` and the write worked).
fn send(conn: &mut Conn, a: Answer, keep: bool, ex: &mut Exchange) -> bool {
    ex.status = a.status;
    let mut headers: Vec<(&str, &str)> = vec![("Content-Type", "application/json")];
    headers.extend(a.headers.iter().map(|(n, v)| (*n, v.as_str())));
    conn.write_all(&http::response(a.status, &headers, &a.body, keep)).is_ok() && keep
}

fn send_error(conn: &mut Conn, e: ApiError, keep: bool, ex: &mut Exchange) -> bool {
    send(conn, Answer::error(&e), keep, ex)
}

/// Accept connections until the listener fails, each on a thread of its own, at most
/// `max_connections` at once (the others get a 503 and are closed; with TLS they are only
/// closed, as a TLS client could not read a plain answer).
pub fn serve(listener: TcpListener, gw: Arc<Gateway>) {
    let open = Arc::new(AtomicUsize::new(0));
    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        if open.fetch_add(1, Ordering::SeqCst) >= gw.cfg.max_connections {
            open.fetch_sub(1, Ordering::SeqCst);
            if gw.cfg.tls.is_none() {
                let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                let e = ApiError::new(503, "server_error", None, format!("too many connections ({}; AIRT_GATEWAY_MAX_CONNECTIONS); try again later", gw.cfg.max_connections));
                let _ = stream.write_all(&http::response(503, &[("Content-Type", "application/json"), ("Retry-After", "1")], &e.body(), false));
            }
            continue;
        }
        let (gw, open) = (Arc::clone(&gw), Arc::clone(&open));
        std::thread::spawn(move || {
            connection(stream, &gw);
            open.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

/// The stream to read requests from: the TCP stream itself, or TLS after a handshake that
/// must end within `handshake_timeout`. None: nothing more to do (logged).
fn open_stream(stream: TcpStream, gw: &Gateway) -> Option<Stream> {
    let Some(config) = &gw.cfg.tls else { return Some(Stream::Plain(stream)) };
    let started = Instant::now();
    let peer = stream.peer_addr().map_or("?".to_string(), |a| a.ip().to_string());
    match tls::accept(stream, config, gw.cfg.handshake_timeout, gw.cfg.write_timeout) {
        Ok(s) => Some(Stream::Tls(Box::new(s))),
        Err(tls::Refused::PlainHttp(mut s)) => {
            // A short answer in plain HTTP, then close (the request is not read).
            let e = ApiError::new(400, "invalid_request_error", Some("https_required"), "this port speaks HTTPS: use an https:// URL");
            let _ = s.set_write_timeout(Some(Duration::from_secs(1)));
            let _ = s.write_all(&http::response(400, &[("Content-Type", "application/json")], &e.body(), false));
            let _ = s.shutdown(Shutdown::Write);
            // Take the request that came with it (once, briefly), so that closing with it unread
            // does not reset the connection before the client reads the answer.
            let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
            let _ = std::io::Read::read(&mut s, &mut [0u8; 16 << 10]);
            let ex = Exchange { key: "-".into(), status: 400, prompt: None, completion: None, reused: None, stop: Some("plain_http".into()), daemon_ms: None };
            log(&ex, "-", "-", started);
            None
        }
        Err(tls::Refused::Failed(why)) => {
            eprintln!("{} tls from {peer}: {why} ms={}", utc_now(), started.elapsed().as_millis());
            None
        }
    }
}

/// One client connection: requests one after another while it keeps alive.
fn connection(stream: TcpStream, gw: &Gateway) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(gw.cfg.write_timeout));
    let Some(stream) = open_stream(stream, gw) else { return };
    let mut conn = Conn::new(stream);
    loop {
        let started = Instant::now();
        let mut ex = Exchange { key: "?".into(), status: 0, prompt: None, completion: None, reused: None, stop: None, daemon_ms: None };
        let head = match conn.read_head(gw.cfg.idle_timeout, gw.cfg.head_timeout) {
            Ok(h) => h,
            Err(Failure::Closed) => break,
            Err(Failure::Refused(e)) => {
                send_error(&mut conn, ApiError::new(e.status, "invalid_request_error", None, e.message), false, &mut ex);
                log(&ex, "-", "-", started);
                break;
            }
        };
        let keep = gw.route(&mut conn, &head, &mut ex);
        log(&ex, &head.method, &head.path, started);
        if !keep {
            break;
        }
    }
    conn.close();
}

/// The request's log line on stderr: no prompt or reply text, no key.
fn log(ex: &Exchange, method: &str, path: &str, started: Instant) {
    let n = |v: Option<usize>| v.map_or("-".to_string(), |v| v.to_string());
    let path: String = path.chars().take(200).collect();
    eprintln!(
        "{} key={} {method} {path} {} prompt={} completion={} reused={} stop={} daemon_ms={} ms={}",
        utc_now(),
        ex.key,
        ex.status,
        n(ex.prompt),
        n(ex.completion),
        n(ex.reused),
        ex.stop.as_deref().unwrap_or("-"),
        n(ex.daemon_ms),
        started.elapsed().as_millis()
    );
}

impl Gateway {
    /// Answer one request; whether the connection stays open.
    fn route(&self, conn: &mut Conn, head: &Head, ex: &mut Exchange) -> bool {
        // An answer sent before the body is read ends the connection: the body's bytes would
        // be taken for the next request.
        let keep = head.keep_alive && head.content_length == 0;
        let (method, path) = (head.method.as_str(), head.path.as_str());
        let allowed = match path {
            "/health" | "/v1/models" => "GET",
            "/v1/chat/completions" => "POST",
            p if p.starts_with("/v1/models/") && p.len() > "/v1/models/".len() => "GET",
            _ => return send_error(conn, not_found(head), keep, ex),
        };
        if method != allowed {
            let e = ApiError::new(405, "invalid_request_error", Some("method_not_allowed"), format!("{method} is not allowed on {path}: use {allowed}"));
            return send(conn, Answer::error(&e).with("Allow", allowed.into()), keep, ex);
        }
        if path == "/health" {
            return send(conn, self.health(), keep, ex);
        }
        let key = match self.authenticate(head) {
            Ok(k) => k,
            Err(e) => return send_error(conn, e, keep, ex),
        };
        ex.key = self.key_name(key);
        if head.content_length > self.cfg.max_body {
            let e = ApiError::new(413, "invalid_request_error", Some("request_too_large"), format!("the body is larger than {} bytes (AIRT_GATEWAY_MAX_BODY)", self.cfg.max_body));
            return send_error(conn, e, false, ex);
        }
        let _in_flight = match self.admit(key) {
            Ok(g) => g,
            Err(e) => return send_error(conn, e, keep, ex),
        };
        if path != "/v1/chat/completions" {
            let name = match self.model_name() {
                Ok(n) => n,
                Err(e) => return send_error(conn, e, keep, ex),
            };
            return match path.strip_prefix("/v1/models/") {
                None => send(conn, Answer::json(200, api::models(&name)), keep, ex),
                Some(id) if id == name => send(conn, Answer::json(200, api::model(&name)), keep, ex),
                Some(id) => send_error(conn, ApiError::new(404, "invalid_request_error", Some("model_not_found"), format!("The model {id:?} does not exist; this gateway serves {name:?}")), keep, ex),
            };
        }
        if head.expect_continue && conn.write_all(http::CONTINUE).is_err() {
            return false;
        }
        let body = match conn.read_body(head.content_length, self.cfg.body_timeout) {
            Ok(b) => b,
            Err(Failure::Closed) => return false,
            Err(Failure::Refused(e)) => return send_error(conn, ApiError::new(e.status, "invalid_request_error", None, e.message), false, ex),
        };
        // The body is read: the connection may go on whatever the answer.
        let keep = head.keep_alive;
        let call = match api::parse_chat(&body, self.cfg.max_tokens) {
            Ok(c) => c,
            Err(e) => return send_error(conn, e, keep, ex),
        };
        let Some(_generation) = self.limiter.generation() else {
            let message = format!("{} chats are running, the most there may be (AIRT_GATEWAY_MAX_GENERATIONS)", self.cfg.limits.generations);
            return send_error(conn, ApiError { retry_after: Some(1), ..ApiError::new(503, "server_error", Some("server_busy"), message) }, keep, ex);
        };
        self.chat(conn, head, call, keep, ex)
    }

    /// `/health`, for anyone: only whether the daemon answers (no version, no error text).
    /// The answer is kept for `HEALTH_FOR`, so many checks open at most one daemon connection
    /// a second; checks that come while one is asking wait for its answer.
    fn health(&self) -> Answer {
        let mut last = self.health.lock().unwrap_or_else(PoisonError::into_inner);
        let up = match *last {
            Some((up, at)) if at.elapsed() < HEALTH_FOR => up,
            _ => {
                let up = matches!(self.ask(&Request::Ping, DAEMON_QUICK), Ok(Response::Pong { .. }));
                *last = Some((up, Instant::now()));
                up
            }
        };
        if up {
            Answer::json(200, json!({"status": "ok"}))
        } else {
            Answer::json(503, json!({"status": "unavailable"}))
        }
    }

    /// Wait for the daemon's next frame to start, checking every `WATCH_EVERY` whether the
    /// client has gone (Err(true)) or the chat's time is up: `frame_by` for this frame,
    /// `chat_by` for the whole chat (Err(false)). Ok: a frame's bytes are there.
    fn await_frame(conn: &mut Conn, daemon: &UnixStream, frame_by: Instant, chat_by: Instant) -> Result<(), bool> {
        use std::os::unix::io::AsRawFd;
        loop {
            let now = Instant::now();
            let by = frame_by.min(chat_by);
            if now >= by {
                return Err(false);
            }
            let wait = (by - now).min(WATCH_EVERY);
            let mut p = libc::pollfd { fd: daemon.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd, for the call's duration.
            let n = unsafe { libc::poll(&mut p, 1, wait.as_millis().max(1) as libc::c_int) };
            if n > 0 {
                // Readable, closed or failed: the read that follows tells which.
                return Ok(());
            }
            if conn.client_gone() {
                return Err(true);
            }
        }
    }

    /// A chat completion: the conversation to the daemon, its reply to the client, whole or
    /// streamed. A client that goes away ends the daemon connection, which ends the generation.
    fn chat(&self, conn: &mut Conn, head: &Head, call: ChatCall, keep: bool, ex: &mut Exchange) -> bool {
        // The daemon reports its own errors below; the name only labels the answer.
        let model = self.model_name().unwrap_or_else(|_| "unknown".into());
        let daemon = match self.daemon(self.cfg.daemon_timeout) {
            Ok(d) => d,
            Err(e) => return send_error(conn, e, keep, ex),
        };
        if let Err(e) = write_message(&mut &daemon, &call.request) {
            return send_error(conn, ApiError::new(502, "server_error", None, format!("cannot send to the daemon: {e}")), keep, ex);
        }
        let id = completion_id();
        let reply = Reply { id: &id, created: unix_now(), model: &model };
        let mut frames = BufReader::new(&daemon);
        let chat_by = Instant::now() + self.cfg.max_chat;
        // Streaming: the response head goes with the first frame, so an error before any text
        // still gets its own status.
        let chunked = head.minor == 1;
        let keep = keep && (chunked || !call.stream);
        let mut started = false;
        let event = |conn: &mut Conn, started: &mut bool, value: Option<serde_json::Value>, ex: &mut Exchange| -> bool {
            let mut out = Vec::new();
            if !*started {
                *started = true;
                ex.status = 200;
                out = http::stream_head(200, &[("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache")], chunked, keep);
                let first = api::chunk(&reply, json!({"role": "assistant", "content": ""}), None, call.include_usage);
                out.extend(sse(&first.to_string(), chunked));
            }
            if let Some(v) = value {
                out.extend(sse(&v.to_string(), chunked));
            }
            conn.write_all(&out).is_ok()
        };
        loop {
            // Between frames (in the prompt, or waiting behind other chats) the client and the
            // time are watched too, not only when a token comes.
            if frames.buffer().is_empty() {
                if let Err(gone) = Self::await_frame(conn, &daemon, Instant::now() + self.cfg.daemon_timeout, chat_by) {
                    let _ = daemon.shutdown(Shutdown::Both);
                    if gone {
                        ex.stop = Some("client_gone".into());
                        if ex.status == 0 {
                            ex.status = 499;
                        }
                        return false;
                    }
                    let message = if Instant::now() >= chat_by {
                        format!("the chat took longer than {} s (AIRT_GATEWAY_MAX_CHAT_SECONDS)", self.cfg.max_chat.as_secs())
                    } else {
                        "the daemon sent nothing for too long".to_string()
                    };
                    ex.stop = Some("timeout".into());
                    let e = ApiError::new(504, "server_error", Some("timeout"), message);
                    if !started {
                        return send_error(conn, e, false, ex);
                    }
                    let body = json!({"error": {"message": e.message, "type": e.kind, "param": null, "code": e.code}});
                    let _ = event(conn, &mut started, Some(body), ex) && finish_stream(conn, chunked);
                    return false;
                }
            }
            let frame = read_message::<_, Response>(&mut frames);
            match frame {
                Ok(Response::Token { text }) => {
                    let delivered = !call.stream || event(conn, &mut started, (!text.is_empty()).then(|| api::chunk(&reply, json!({"content": text}), None, call.include_usage)), ex);
                    if !delivered || conn.client_gone() {
                        // Closing the daemon connection cancels the generation.
                        let _ = daemon.shutdown(Shutdown::Both);
                        ex.stop = Some("client_gone".into());
                        if ex.status == 0 {
                            ex.status = 499;
                        }
                        return false;
                    }
                }
                Ok(Response::ChatDone { prompt_tokens, reused_tokens, generated_tokens, stop, text, prefill_ms, generate_ms, .. }) => {
                    (ex.prompt, ex.completion, ex.reused, ex.stop) = (Some(prompt_tokens), Some(generated_tokens), Some(reused_tokens), Some(stop.clone()));
                    ex.daemon_ms = Some((prefill_ms + generate_ms) as usize);
                    let finish = api::finish_reason(&stop);
                    let usage = api::usage(prompt_tokens, generated_tokens);
                    if !call.stream {
                        return send(conn, Answer::json(200, api::completion(&reply, &text, finish, usage)), keep, ex);
                    }
                    let mut events = vec![api::chunk(&reply, json!({}), Some(finish), call.include_usage)];
                    if call.include_usage {
                        events.push(api::usage_chunk(&reply, usage));
                    }
                    let mut ok = true;
                    for e in events {
                        ok = ok && event(conn, &mut started, Some(e), ex);
                    }
                    return ok && finish_stream(conn, chunked) && keep;
                }
                Ok(Response::Error { message }) => {
                    let e = daemon_error(message);
                    if !started {
                        return send_error(conn, e, keep, ex);
                    }
                    let body = json!({"error": {"message": e.message, "type": e.kind, "param": null, "code": e.code}});
                    return event(conn, &mut started, Some(body), ex) && finish_stream(conn, chunked) && keep;
                }
                other => {
                    let message = match other {
                        Err(ProtocolError::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => "the daemon sent nothing for too long".to_string(),
                        Err(e) => format!("the daemon closed the connection: {e}"),
                        Ok(_) => "the daemon answered with something else".to_string(),
                    };
                    let e = ApiError::new(502, "server_error", None, message);
                    if !started {
                        return send_error(conn, e, keep, ex);
                    }
                    let body = json!({"error": {"message": e.message, "type": e.kind, "param": null, "code": null}});
                    let _ = event(conn, &mut started, Some(body), ex) && finish_stream(conn, chunked);
                    return false;
                }
            }
        }
    }
}

/// One server-sent event, as a chunk when `chunked`.
fn sse(data: &str, chunked: bool) -> Vec<u8> {
    let e = format!("data: {data}\n\n");
    if chunked {
        http::chunk(e.as_bytes())
    } else {
        e.into_bytes()
    }
}

/// `data: [DONE]` and the end of the chunked body.
fn finish_stream(conn: &mut Conn, chunked: bool) -> bool {
    let mut out = sse("[DONE]", chunked);
    if chunked {
        out.extend_from_slice(http::LAST_CHUNK);
    }
    conn.write_all(&out).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use airt_protocol::RuntimeStats;
    use serde_json::Value;
    use std::io::Read;
    use std::os::unix::net::UnixListener;

    const KEY: &str = "k-test-0123456789abcdef";
    const KEY2: &str = "k-test-fedcba9876543210";

    /// A daemon that answers as airtd would: "Hello" in two pieces, an error for "fail", and
    /// for "slow" a token every 20 ms (counting in `cut` the streams whose reader left).
    struct Fake {
        path: PathBuf,
        seen: Arc<Mutex<Vec<Request>>>,
        cut: Arc<AtomicUsize>,
    }

    fn fake_daemon(tag: &str) -> Fake {
        let dir = std::env::temp_dir().join(format!("airt-gw-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("d.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let (seen, cut) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicUsize::new(0)));
        let (s2, c2) = (Arc::clone(&seen), Arc::clone(&cut));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (seen, cut) = (Arc::clone(&s2), Arc::clone(&c2));
                std::thread::spawn(move || fake_client(stream, &seen, &cut));
            }
        });
        Fake { path, seen, cut }
    }

    fn fake_client(stream: UnixStream, seen: &Mutex<Vec<Request>>, cut: &AtomicUsize) {
        let mut out = stream.try_clone().unwrap();
        let mut r = BufReader::new(stream);
        while let Ok(req) = read_message::<_, Request>(&mut r) {
            seen.lock().unwrap().push(req.clone());
            let done = |text: &str, generated| Response::ChatDone {
                session_id: 1,
                prompt_tokens: 7,
                reused_tokens: 0,
                generated_tokens: generated,
                total_tokens: 7 + generated,
                stop: "eos".into(),
                prefill_ms: 1,
                generate_ms: 1,
                tokens_per_second: 1.0,
                text: text.into(),
                sim: None,
            };
            let answers = match req {
                Request::Ping => vec![Response::Pong { version: "test".into() }],
                Request::Stats => vec![Response::Stats(RuntimeStats {
                    active_sessions: 0,
                    total_blocks: 0,
                    ram_blocks_used: 0,
                    ram_blocks_capacity: 0,
                    ssd_blocks_swapped: 0,
                    prefix_cache_hits: 0,
                    cow_forks: 0,
                    ssd_evictions: 0,
                    ssd_reloads: 0,
                    gpu_adapter: "none".into(),
                    model: "fake-model".into(),
                    device: "none".into(),
                    kept_blocks: 0,
                })],
                Request::ChatMessages { messages, .. } => match messages.last().map(|m| m.content.as_str()) {
                    Some("fail") => vec![Response::Error { message: "the JSON schema does not parse: x".into() }],
                    // A long prompt: nothing for up to 5 s, unless the gateway hangs up first.
                    Some("quiet") => {
                        use std::os::unix::io::AsRawFd;
                        for _ in 0..250 {
                            let mut b = [0u8; 1];
                            // SAFETY: `b` is valid for one byte; the peek takes nothing.
                            let n = unsafe { libc::recv(out.as_raw_fd(), b.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
                            if n == 0 {
                                cut.fetch_add(1, Ordering::SeqCst);
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        vec![done("late", 1)]
                    }
                    Some("slow") => {
                        for _ in 0..200 {
                            if write_message(&mut out, &Response::Token { text: "x".into() }).is_err() {
                                cut.fetch_add(1, Ordering::SeqCst);
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        vec![done("x", 200)]
                    }
                    _ => vec![Response::Token { text: "Hel".into() }, Response::Token { text: "lo".into() }, done("Hello", 2)],
                },
                _ => vec![Response::Error { message: "not here".into() }],
            };
            for a in answers {
                if write_message(&mut out, &a).is_err() {
                    return;
                }
            }
        }
    }

    fn limits(concurrency: usize, rpm: u32, generations: usize) -> keys::Limits {
        keys::Limits { concurrency, rpm, generations }
    }

    fn start(socket: PathBuf, auth: Auth, limits: keys::Limits, max_connections: usize) -> std::net::SocketAddr {
        start_tls(socket, auth, limits, max_connections, None)
    }

    fn start_tls(socket: PathBuf, auth: Auth, limits: keys::Limits, max_connections: usize, tls: Option<Arc<rustls::ServerConfig>>) -> std::net::SocketAddr {
        start_with(socket, auth, limits, max_connections, tls, |_| {})
    }

    fn start_with(socket: PathBuf, auth: Auth, limits: keys::Limits, max_connections: usize, tls: Option<Arc<rustls::ServerConfig>>, edit: impl FnOnce(&mut Config)) -> std::net::SocketAddr {
        let mut cfg = Config {
            socket: Some(socket),
            max_connections,
            max_body: 4096,
            head_timeout: Duration::from_secs(1),
            body_timeout: Duration::from_secs(1),
            idle_timeout: Duration::from_secs(2),
            write_timeout: Duration::from_secs(5),
            daemon_timeout: Duration::from_secs(10),
            max_chat: Duration::from_secs(10),
            max_tokens: 64,
            limits,
            tls,
            handshake_timeout: Duration::from_secs(1),
        };
        edit(&mut cfg);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let gw = Gateway::new(cfg, auth);
        std::thread::spawn(move || serve(listener, gw));
        addr
    }

    fn keyed() -> Auth {
        Auth::Keys(keys::parse_keys(&format!("{KEY} alice\n{KEY2} bob\n")).unwrap())
    }

    #[derive(Debug)]
    struct Resp {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl Resp {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
        }
        fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&self.body)))
        }
        /// The data of each server-sent event.
        fn events(&self) -> Vec<String> {
            String::from_utf8(self.body.clone()).unwrap().split("\n\n").filter(|e| !e.is_empty()).map(|e| e.strip_prefix("data: ").unwrap().to_string()).collect()
        }
    }

    trait Io: Read + Write + Send {}
    impl<T: Read + Write + Send> Io for T {}

    struct Client {
        s: Box<dyn Io>,
        buf: Vec<u8>,
    }

    impl Client {
        fn new(addr: std::net::SocketAddr) -> Self {
            let s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            Self { s: Box::new(s), buf: Vec::new() }
        }

        /// A client over TLS that trusts the test CA.
        fn tls(addr: std::net::SocketAddr, config: &Arc<rustls::ClientConfig>) -> Self {
            Self { s: Box::new(tls_stream(addr, config)), buf: Vec::new() }
        }

        fn send(&mut self, raw: &[u8]) {
            self.s.write_all(raw).unwrap();
            self.s.flush().unwrap();
        }

        /// Read more; false at the end of the connection.
        fn more(&mut self) -> bool {
            let mut b = [0u8; 8192];
            match self.s.read(&mut b) {
                Ok(0) | Err(_) => false,
                Ok(n) => {
                    self.buf.extend_from_slice(&b[..n]);
                    true
                }
            }
        }

        fn closed(&mut self) -> bool {
            self.buf.is_empty() && !self.more()
        }

        /// The next response, its body by Content-Length, chunks, or the end of the connection.
        fn response(&mut self) -> Resp {
            let end = loop {
                if let Some(i) = self.buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
                assert!(self.more(), "the connection closed before a response: {:?}", String::from_utf8_lossy(&self.buf));
            };
            let head = String::from_utf8(self.buf.drain(..end).collect()).unwrap();
            let mut lines = head.split("\r\n");
            let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
            let headers: Vec<(String, String)> = lines.filter(|l| !l.is_empty()).map(|l| {
                let (n, v) = l.split_once(": ").unwrap();
                (n.to_string(), v.to_string())
            }).collect();
            let mut r = Resp { status, headers, body: Vec::new() };
            if (100..200).contains(&status) {
                return r;
            }
            if let Some(len) = r.header("content-length").map(|v| v.parse::<usize>().unwrap()) {
                while self.buf.len() < len {
                    assert!(self.more());
                }
                r.body = self.buf.drain(..len).collect();
            } else if r.header("transfer-encoding") == Some("chunked") {
                loop {
                    let line = loop {
                        if let Some(i) = self.buf.windows(2).position(|w| w == b"\r\n") {
                            break i;
                        }
                        assert!(self.more());
                    };
                    let len = usize::from_str_radix(std::str::from_utf8(&self.buf[..line]).unwrap(), 16).unwrap();
                    while self.buf.len() < line + 2 + len + 2 {
                        assert!(self.more());
                    }
                    r.body.extend_from_slice(&self.buf[line + 2..line + 2 + len]);
                    assert_eq!(&self.buf[line + 2 + len..line + 4 + len], b"\r\n");
                    self.buf.drain(..line + 4 + len);
                    if len == 0 {
                        break;
                    }
                }
            } else {
                while self.more() {}
                r.body = std::mem::take(&mut self.buf);
            }
            r
        }
    }

    fn request(method: &str, path: &str, key: Option<&str>, body: &str, extra: &str) -> Vec<u8> {
        let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
        format!("{method} {path} HTTP/1.1\r\nHost: t\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n{body}", body.len()).into_bytes()
    }

    fn once(addr: std::net::SocketAddr, raw: &[u8]) -> Resp {
        let mut c = Client::new(addr);
        c.send(raw);
        c.response()
    }

    fn chat_body(text: &str, extra: &str) -> String {
        format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{text}"}}]{extra}}}"#)
    }

    #[test]
    fn a_chat_is_answered_whole_and_streamed() {
        let fake = fake_daemon("chat");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), ""));
        assert_eq!(r.status, 200, "{r:?}");
        assert_eq!(r.header("content-type"), Some("application/json"));
        let j = r.json();
        assert!(j["id"].as_str().unwrap().starts_with("chatcmpl-") && j["id"].as_str().unwrap().len() == 33);
        assert_eq!((j["object"].as_str(), j["model"].as_str()), (Some("chat.completion"), Some("fake-model")));
        assert_eq!(j["choices"][0]["message"], serde_json::json!({"role": "assistant", "content": "Hello"}));
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
        assert_eq!(j["usage"], serde_json::json!({"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}));
        match fake.seen.lock().unwrap().iter().rev().find(|r| matches!(r, Request::ChatMessages { .. })) {
            Some(Request::ChatMessages { messages, max_tokens, .. }) => assert_eq!((messages[0].content.as_str(), *max_tokens), ("Hi", 64)),
            other => panic!("{other:?}"),
        }
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", r#","stream":true,"stream_options":{"include_usage":true}"#), ""));
        assert_eq!((r.status, r.header("content-type"), r.header("transfer-encoding")), (200, Some("text/event-stream"), Some("chunked")));
        let events = r.events();
        assert_eq!(events.last().map(String::as_str), Some("[DONE]"), "{events:?}");
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk" && c["id"] == chunks[0]["id"]));
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let text: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
        assert_eq!(text, "Hello");
        let n = chunks.len();
        assert_eq!(chunks[n - 2]["choices"][0]["finish_reason"], "stop");
        assert_eq!((chunks[n - 1]["choices"].as_array().map(Vec::len), chunks[n - 1]["usage"]["total_tokens"].as_u64()), (Some(0), Some(9)));
        // A daemon error before any text: its own status, for a stream too.
        for stream in ["", r#","stream":true"#] {
            let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("fail", stream), ""));
            assert_eq!(r.status, 400);
            assert!(r.json()["error"]["message"].as_str().unwrap().contains("schema"));
        }
    }

    #[test]
    fn a_connection_carries_requests_until_it_closes() {
        let fake = fake_daemon("keepalive");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        let mut c = Client::new(addr);
        // Three requests in one write: three answers, in order.
        let mut raw = request("GET", "/health", None, "", "");
        raw.extend(request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", r#","stream":true"#), ""));
        raw.extend(request("GET", "/v1/models", Some(KEY), "", ""));
        c.send(&raw);
        assert_eq!(c.response().json()["status"], "ok");
        assert!(c.response().events().ends_with(&["[DONE]".to_string()]));
        assert_eq!(c.response().json()["data"][0]["id"], "fake-model");
        // A refused request with its body read keeps the connection.
        c.send(&request("POST", "/v1/chat/completions", Some(KEY), "{bad json", ""));
        assert_eq!(c.response().status, 400);
        c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), "Connection: close\r\n"));
        let r = c.response();
        assert_eq!((r.status, r.header("connection")), (200, Some("close")));
        assert!(c.closed());
        // An idle connection is closed after the idle timeout, without an answer.
        let mut c = Client::new(addr);
        let t = Instant::now();
        assert!(c.closed());
        assert!(t.elapsed() >= Duration::from_millis(1500) && t.elapsed() < Duration::from_secs(5));
        // HTTP/1.0: closed after the answer; a stream runs to the close.
        let mut c = Client::new(addr);
        c.send(format!("POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n{}", chat_body("Hi", r#","stream":true"#).len(), chat_body("Hi", r#","stream":true"#)).as_bytes());
        let r = c.response();
        assert_eq!((r.status, r.header("transfer-encoding")), (200, None));
        assert!(r.events().ends_with(&["[DONE]".to_string()]));
    }

    #[test]
    fn keys_are_needed_except_for_health() {
        let fake = fake_daemon("auth");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        for auth in ["", "Authorization: Bearer k-test-wrong-key-000\r\n", &format!("Authorization: Basic {KEY}\r\n"), &format!("Authorization: Bearer {KEY}\r\nAuthorization: Bearer {KEY}\r\n")] {
            let r = once(addr, &request("POST", "/v1/chat/completions", None, &chat_body("Hi", ""), auth));
            assert_eq!((r.status, r.header("www-authenticate")), (401, Some("Bearer")), "{auth}");
            assert_eq!(r.json()["error"]["code"], "invalid_api_key");
            assert!(!String::from_utf8_lossy(&r.body).contains("k-test"));
        }
        assert_eq!(once(addr, &request("GET", "/v1/models", None, "", "")).status, 401);
        assert_eq!(once(addr, &request("GET", "/health", None, "", "")).status, 200);
        assert_eq!(once(addr, &request("GET", "/v1/models", Some(KEY2), "", "")).json()["data"][0]["id"], "fake-model");
        assert_eq!(once(addr, &request("GET", "/v1/models/fake-model", Some(KEY), "", "")).json()["id"], "fake-model");
        assert_eq!(once(addr, &request("GET", "/v1/models/gpt-9", Some(KEY), "", "")).json()["error"]["code"], "model_not_found");
        // No chat ever reached the daemon without a key.
        assert!(fake.seen.lock().unwrap().iter().all(|r| !matches!(r, Request::ChatMessages { .. })));
    }

    #[test]
    fn wrong_paths_methods_and_heads_are_refused() {
        let fake = fake_daemon("refuse");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        let r = once(addr, &request("GET", "/v1/chat/completions", Some(KEY), "", ""));
        assert_eq!((r.status, r.header("allow")), (405, Some("POST")));
        assert_eq!(once(addr, &request("POST", "/health", None, "", "")).status, 405);
        let r = once(addr, &request("GET", "/v1/nothing", Some(KEY), "", ""));
        assert_eq!((r.status, r.json()["error"]["type"].as_str()), (404, Some("invalid_request_error")));
        assert_eq!(once(addr, &request("GET", "/", None, "", "")).status, 404);
        // Too large: refused before the body is read, and the connection closed.
        let mut c = Client::new(addr);
        c.send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 5000\r\n\r\n").as_bytes());
        let r = c.response();
        assert_eq!((r.status, r.header("connection")), (413, Some("close")));
        assert!(c.closed());
        let r = once(addr, format!("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {KEY}\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n").as_bytes());
        assert_eq!((r.status, r.header("connection")), (411, Some("close")));
        assert_eq!(once(addr, b"GET /health HTTP/1.1\nHost: t\n\n").status, 400);
        assert_eq!(once(addr, b"GET /health HTTP/1.1\r\nHost: t\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx").status, 400);
        let mut big = b"GET /health HTTP/1.1\r\nHost: t\r\n".to_vec();
        big.extend(format!("X-Pad: {}\r\n", "a".repeat(17 << 10)).bytes());
        assert_eq!(once(addr, &big).status, 431);
        // A head that does not finish in time.
        let mut c = Client::new(addr);
        c.send(b"GET /health HTTP/1.1\r\nHost: t\r\n");
        assert_eq!(c.response().status, 408);
        // A body that does not come in time.
        let mut c = Client::new(addr);
        c.send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 50\r\n\r\n{{").as_bytes());
        assert_eq!(c.response().status, 408);
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", r#","n":2"#), ""));
        assert_eq!((r.status, r.json()["error"]["param"].as_str()), (400, Some("n")));
        // Expect: 100-continue gets its interim answer before the body is sent.
        let body = chat_body("Hi", "");
        let mut c = Client::new(addr);
        c.send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {KEY}\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes());
        assert_eq!(c.response().status, 100);
        c.send(body.as_bytes());
        assert_eq!(c.response().status, 200);
    }

    #[test]
    fn keys_have_their_limits_and_the_gateway_its_own() {
        let fake = fake_daemon("limits");
        let addr = start(fake.path.clone(), keyed(), limits(1, 0, 2), 8);
        let slow = request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", r#","stream":true"#), "");
        let mut first = Client::new(addr);
        first.send(&slow);
        assert_eq!(first.response_head_status(), 200);
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), ""));
        assert_eq!((r.status, r.header("retry-after")), (429, Some("1")));
        assert_eq!(r.json()["error"]["code"], "rate_limit_exceeded");
        // Another key is not held up, until the gateway's two generations are running.
        let mut second = Client::new(addr);
        second.send(&request("POST", "/v1/chat/completions", Some(KEY2), &chat_body("slow", r#","stream":true"#), ""));
        assert_eq!(second.response_head_status(), 200);
        let fake2 = fake_daemon("limits2");
        let addr2 = start(fake2.path.clone(), keyed(), limits(5, 0, 1), 8);
        let mut busy = Client::new(addr2);
        busy.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", r#","stream":true"#), ""));
        assert_eq!(busy.response_head_status(), 200);
        let r = once(addr2, &request("POST", "/v1/chat/completions", Some(KEY2), &chat_body("Hi", ""), ""));
        assert_eq!((r.status, r.json()["error"]["code"].as_str(), r.header("retry-after")), (503, Some("server_busy"), Some("1")));
        // Requests per minute.
        let addr3 = start(fake2.path.clone(), keyed(), limits(5, 1, 4), 8);
        assert_eq!(once(addr3, &request("GET", "/v1/models", Some(KEY), "", "")).status, 200);
        let r = once(addr3, &request("GET", "/v1/models", Some(KEY), "", ""));
        assert_eq!((r.status, r.header("retry-after")), (429, Some("60")));
        assert_eq!(once(addr3, &request("GET", "/v1/models", Some(KEY2), "", "")).status, 200);
    }

    #[test]
    fn a_client_that_leaves_ends_its_generation() {
        let fake = fake_daemon("leave");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        let wait_cut = |n: usize| {
            let t = Instant::now();
            while fake.cut.load(Ordering::SeqCst) < n {
                assert!(t.elapsed() < Duration::from_secs(3), "the daemon was not told");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let mut c = Client::new(addr);
        c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", r#","stream":true"#), ""));
        assert_eq!(c.response_head_status(), 200);
        drop(c);
        wait_cut(1);
        // Not streamed: the gateway notices the close between the daemon's frames.
        let mut c = Client::new(addr);
        c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", ""), ""));
        std::thread::sleep(Duration::from_millis(200));
        drop(c);
        wait_cut(2);
    }

    #[test]
    fn a_client_that_leaves_during_the_prompt_ends_it() {
        let fake = fake_daemon("leaveprompt");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 8);
        for stream in ["", r#","stream":true"#] {
            let before = fake.cut.load(Ordering::SeqCst);
            let mut c = Client::new(addr);
            c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("quiet", stream), ""));
            std::thread::sleep(Duration::from_millis(200));
            drop(c);
            let t = Instant::now();
            while fake.cut.load(Ordering::SeqCst) == before {
                assert!(t.elapsed() < Duration::from_secs(2), "the daemon was not told");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    #[test]
    fn a_chat_has_a_time_limit_in_all() {
        let fake = fake_daemon("chattime");
        let addr = start_with(fake.path.clone(), keyed(), limits(2, 0, 4), 8, None, |c| c.max_chat = Duration::from_secs(1));
        let t = Instant::now();
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("quiet", ""), ""));
        assert_eq!((r.status, r.json()["error"]["code"].as_str()), (504, Some("timeout")));
        assert!(r.json()["error"]["message"].as_str().unwrap().contains("AIRT_GATEWAY_MAX_CHAT_SECONDS"));
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
        // Tokens that keep coming do not stretch it: "slow" streams for 4 s.
        let t = Instant::now();
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", r#","stream":true"#), ""));
        assert_eq!(r.status, 200);
        assert!(r.events().iter().any(|e| e.contains("AIRT_GATEWAY_MAX_CHAT_SECONDS")), "{:?}", r.events());
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    }

    #[test]
    fn health_shows_only_a_status_and_asks_the_daemon_at_most_once_a_second() {
        let fake = fake_daemon("health");
        let addr = start(fake.path.clone(), keyed(), limits(2, 0, 4), 64);
        let pings = || fake.seen.lock().unwrap().iter().filter(|r| matches!(r, Request::Ping)).count();
        let t = Instant::now();
        let mut c = Client::new(addr);
        for _ in 0..50 {
            c.send(&request("GET", "/health", None, "", ""));
            let r = c.response();
            assert_eq!(r.status, 200);
            assert_eq!(r.json(), serde_json::json!({"status": "ok"}));
        }
        let secs = t.elapsed().as_secs() as usize;
        assert!(pings() <= secs + 1, "{} pings in {secs} s", pings());
        std::thread::sleep(HEALTH_FOR);
        assert_eq!(once(addr, &request("GET", "/health", None, "", "")).status, 200);
        assert_eq!(pings(), secs + 2);
    }

    #[test]
    fn without_the_daemon_health_is_503_and_chats_too() {
        let missing = std::env::temp_dir().join(format!("airt-gw-none-{}/d.sock", std::process::id()));
        let addr = start(missing, keyed(), limits(2, 0, 4), 8);
        let r = once(addr, &request("GET", "/health", None, "", ""));
        assert_eq!(r.json(), serde_json::json!({"status": "unavailable"}));
        assert_eq!(r.status, 503);
        let r = once(addr, &request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), ""));
        assert_eq!((r.status, r.json()["error"]["code"].as_str()), (503, Some("daemon_unavailable")));
    }

    #[test]
    fn connections_beyond_the_limit_are_turned_away() {
        let fake = fake_daemon("conns");
        let addr = start(fake.path.clone(), Auth::Open, limits(2, 0, 4), 1);
        let mut held = Client::new(addr);
        held.send(&request("GET", "/health", None, "", ""));
        assert_eq!(held.response().status, 200);
        let r = once(addr, &request("GET", "/health", None, "", ""));
        assert_eq!((r.status, r.header("connection")), (503, Some("close")));
        drop(held);
        let t = Instant::now();
        while once(addr, &request("GET", "/health", None, "", "")).status != 200 {
            assert!(t.elapsed() < Duration::from_secs(3));
            std::thread::sleep(Duration::from_millis(20));
        }
        // Without keys, /v1/ needs none.
        assert_eq!(once(addr, &request("POST", "/v1/chat/completions", None, &chat_body("Hi", ""), "")).status, 200);
    }

    impl Client {
        /// The status of a streamed response whose body has not ended.
        fn response_head_status(&mut self) -> u16 {
            while !self.buf.windows(4).any(|w| w == b"\r\n\r\n") {
                assert!(self.more());
            }
            std::str::from_utf8(&self.buf[9..12]).unwrap().parse().unwrap()
        }
    }

    #[test]
    fn log_times_are_utc() {
        let t = utc_now();
        assert_eq!((t.len(), &t[4..5], &t[10..11], &t[19..]), (20, "-", "T", "Z"), "{t}");
        assert!(t.as_str() > "2024-01-01T00:00:00Z");
    }

    // HTTPS, with the test-only certificates in tests/data (see make.sh there).

    fn test_data(name: &str) -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).join(name)
    }

    fn server_tls(kind: &str) -> Option<Arc<rustls::ServerConfig>> {
        Some(tls::load_config(&test_data(&format!("{kind}-cert.pem")), &test_data(&format!("{kind}-key.pem"))).unwrap())
    }

    /// A client's TLS settings: only the test CA is trusted; `versions` empty: TLS 1.2 and 1.3.
    fn client_tls(versions: &[&'static rustls::SupportedProtocolVersion]) -> Arc<rustls::ClientConfig> {
        use rustls::pki_types::{pem::PemObject, CertificateDer};
        let mut roots = rustls::RootCertStore::empty();
        for c in CertificateDer::pem_file_iter(test_data("ca.pem")).unwrap() {
            roots.add(c.unwrap()).unwrap();
        }
        let versions = if versions.is_empty() { rustls::DEFAULT_VERSIONS } else { versions };
        let builder = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()));
        Arc::new(builder.with_protocol_versions(versions).unwrap().with_root_certificates(roots).with_no_client_auth())
    }

    fn tls_stream(addr: std::net::SocketAddr, config: &Arc<rustls::ClientConfig>) -> rustls::StreamOwned<rustls::ClientConnection, TcpStream> {
        let tcp = TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let conn = rustls::ClientConnection::new(Arc::clone(config), "localhost".try_into().unwrap()).unwrap();
        rustls::StreamOwned::new(conn, tcp)
    }

    #[test]
    fn https_serves_chats_whole_and_streamed() {
        let fake = fake_daemon("tls");
        let addr = start_tls(fake.path.clone(), keyed(), limits(2, 0, 4), 8, server_tls("ec"));
        for versions in [&[][..], &[&rustls::version::TLS13][..], &[&rustls::version::TLS12][..]] {
            let config = client_tls(versions);
            let mut c = Client::tls(addr, &config);
            c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), ""));
            let r = c.response();
            assert_eq!(r.status, 200, "{r:?}");
            assert_eq!(r.json()["choices"][0]["message"]["content"], "Hello");
            // The same connection: a stream, then a wrong key.
            c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", r#","stream":true"#), ""));
            let r = c.response();
            assert_eq!((r.status, r.header("transfer-encoding")), (200, Some("chunked")));
            let events = r.events();
            assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
            let text: String = events[..events.len() - 1].iter().map(|e| serde_json::from_str::<Value>(e).unwrap()).filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(String::from)).collect();
            assert_eq!(text, "Hello");
            c.send(&request("GET", "/v1/models", Some("k-test-wrong-key-000"), "", "Connection: close\r\n"));
            assert_eq!(c.response().status, 401);
            assert!(c.closed());
        }
        // An RSA certificate works as well.
        let addr = start_tls(fake.path.clone(), keyed(), limits(2, 0, 4), 8, server_tls("rsa"));
        let mut c = Client::tls(addr, &client_tls(&[]));
        c.send(&request("GET", "/health", None, "", ""));
        assert_eq!(c.response().json()["status"], "ok");
    }

    #[test]
    fn plain_http_on_the_https_port_is_refused() {
        let fake = fake_daemon("tlsplain");
        let addr = start_tls(fake.path.clone(), keyed(), limits(2, 0, 4), 8, server_tls("ec"));
        let mut c = Client::new(addr);
        c.send(&request("POST", "/v1/chat/completions", Some(KEY), &chat_body("Hi", ""), ""));
        let r = c.response();
        assert_eq!((r.status, r.header("connection")), (400, Some("close")));
        assert_eq!(r.json()["error"]["code"], "https_required");
        assert!(c.closed());
        assert!(fake.seen.lock().unwrap().iter().all(|r| !matches!(r, Request::ChatMessages { .. })));
        // A client that does not trust the certificate gets no answer.
        let builder = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()));
        let untrusting = Arc::new(builder.with_safe_default_protocol_versions().unwrap().with_root_certificates(rustls::RootCertStore::empty()).with_no_client_auth());
        let mut s = tls_stream(addr, &untrusting);
        assert!(s.write_all(&request("GET", "/health", None, "", "")).and_then(|()| s.flush()).and_then(|()| s.read(&mut [0u8; 64])).is_err());
    }

    #[test]
    fn a_handshake_that_never_finishes_frees_its_slot() {
        let fake = fake_daemon("tlsslow");
        let addr = start_tls(fake.path.clone(), Auth::Open, limits(2, 0, 4), 1, server_tls("ec"));
        let config = client_tls(&[]);
        let works = || {
            let mut s = tls_stream(addr, &config);
            s.write_all(&request("GET", "/health", None, "", "Connection: close\r\n")).is_ok() && s.flush().is_ok() && {
                let mut out = Vec::new();
                let _ = s.read_to_end(&mut out);
                out.starts_with(b"HTTP/1.1 200")
            }
        };
        assert!(works());
        // Silent, then the start of a ClientHello and no more: each holds the one slot for the
        // handshake timeout (1 s), not longer.
        for opening in [&b""[..], &[0x16, 0x03, 0x01][..]] {
            let mut idle = TcpStream::connect(addr).unwrap();
            idle.write_all(opening).unwrap();
            std::thread::sleep(Duration::from_millis(100));
            let t = Instant::now();
            assert!(!works(), "the slot should be taken");
            while !works() {
                assert!(t.elapsed() < Duration::from_secs(3), "the slot was not freed");
                std::thread::sleep(Duration::from_millis(50));
            }
            assert!(t.elapsed() >= Duration::from_millis(700), "{:?}", t.elapsed());
            // The gateway has closed the idle connection.
            idle.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            assert!(matches!(idle.read(&mut [0u8; 64]), Ok(0) | Err(_)));
        }
    }

    #[test]
    fn a_tls_client_that_leaves_ends_its_generation() {
        let fake = fake_daemon("tlsleave");
        let addr = start_tls(fake.path.clone(), keyed(), limits(2, 0, 4), 8, server_tls("ec"));
        let config = client_tls(&[]);
        let wait_cut = |n: usize| {
            let t = Instant::now();
            while fake.cut.load(Ordering::SeqCst) < n {
                assert!(t.elapsed() < Duration::from_secs(3), "the daemon was not told");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let slow = request("POST", "/v1/chat/completions", Some(KEY), &chat_body("slow", r#","stream":true"#), "");
        // The socket closed, without close_notify.
        let mut c = Client::tls(addr, &config);
        c.send(&slow);
        assert_eq!(c.response_head_status(), 200);
        drop(c);
        wait_cut(1);
        // close_notify, the TCP connection left open.
        let mut s = tls_stream(addr, &config);
        s.write_all(&slow).unwrap();
        s.flush().unwrap();
        let mut b = [0u8; 256];
        assert!(s.read(&mut b).unwrap() > 0);
        s.conn.send_close_notify();
        s.conn.write_tls(&mut s.sock).unwrap();
        wait_cut(2);
        drop(s);
    }
}
