use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub type SessionId = u64;
pub type TokenId = u32;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("connection closed")]
    Closed,
    #[error("message longer than {0} bytes (AIRT_MAX_FRAME_BYTES)")]
    TooLarge(usize),
}

/// Client -> Daemon IPC requests over Unix domain socket (`airtd.sock`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Ping,
    Stats,
    CreateSession {
        model: String,
        #[serde(default)]
        system_tokens: Vec<TokenId>,
    },
    ForkSession {
        parent_id: SessionId,
    },
    AppendTokens {
        session_id: SessionId,
        tokens: Vec<TokenId>,
    },
    EvictSession {
        session_id: SessionId,
    },
    /// End a session and give up its cache blocks (shared ones live on in the other sessions).
    CloseSession {
        session_id: SessionId,
    },
    GenerateStream {
        session_id: SessionId,
        max_tokens: u32,
    },
    GrantBrowserDomains {
        session_id: SessionId,
        domains: Vec<String>,
    },
    BrowserNavigate {
        session_id: SessionId,
        url: String,
    },
    GpuCheck,
    /// Load a GGUF model file for CPU inference. Only possible while no session exists,
    /// because the cache blocks are sized for the model.
    LoadModel {
        path: String,
    },
    /// Text to the loaded model's token ids (a debugging call). Marker text such as
    /// `<|im_end|>` becomes its control token here, as in a `raw` chat; ordinary chat text
    /// never does.
    Tokenize {
        text: String,
    },
    /// Send one user message and stream the reply. The daemon answers with any number of
    /// `Token` frames and then one `ChatDone` (or `Error`).
    Chat {
        /// Continue this session; without it a new session is created.
        #[serde(default)]
        session_id: Option<SessionId>,
        prompt: String,
        /// System prompt for a new session (default: the model's own, if its template has one).
        #[serde(default)]
        system: Option<String>,
        #[serde(default = "default_max_tokens")]
        max_tokens: u32,
        /// 0 always takes the most likely token.
        #[serde(default)]
        temperature: f32,
        #[serde(default = "default_top_p")]
        top_p: f32,
        #[serde(default)]
        seed: u64,
        /// Use `prompt` exactly as written instead of wrapping it in the model's chat markers.
        #[serde(default)]
        raw: bool,
        /// Keep the K most likely tokens (0: all).
        #[serde(default)]
        top_k: u32,
        /// Keep tokens at least this likely relative to the best one (0: all).
        #[serde(default)]
        min_p: f32,
        /// Above 1 makes tokens among the last 64 less likely (1: off).
        #[serde(default = "default_repeat_penalty")]
        repeat_penalty: f32,
        /// The reply ends before the first of these strings.
        #[serde(default)]
        stop: Vec<String>,
        /// A JSON Schema (as text): the reply is a JSON value it accepts.
        #[serde(default)]
        json_schema: Option<String>,
    },
    /// A whole conversation in one request, kept nowhere: the daemon writes every message with
    /// the model's chat template in a new session, streams the reply as `Chat` does (`Token`
    /// frames, then `ChatDone`, whose `session_id` is already closed), and closes the session.
    /// At most one system message, and only first; the last message is the user's. Cache
    /// blocks that earlier requests computed for the same tokens are reused.
    ChatMessages {
        messages: Vec<ChatMessage>,
        #[serde(default = "default_max_tokens")]
        max_tokens: u32,
        #[serde(default)]
        temperature: f32,
        #[serde(default = "default_top_p")]
        top_p: f32,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        top_k: u32,
        #[serde(default)]
        min_p: f32,
        #[serde(default = "default_repeat_penalty")]
        repeat_penalty: f32,
        #[serde(default)]
        stop: Vec<String>,
        #[serde(default)]
        json_schema: Option<String>,
    },
    /// Read or set the simulated device (`airt_engine::device`): without `name`, report
    /// the current one and the presets; with a preset's name, simulate it; with "none"
    /// (or "off"), stop. Answered with `Device` (or `Error` for an unknown name).
    Device {
        #[serde(default)]
        name: Option<String>,
    },
}

/// One message of a conversation (`Request::ChatMessages`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// "system", "user" or "assistant".
    pub role: String,
    pub content: String,
}

fn default_max_tokens() -> u32 {
    128
}
fn default_repeat_penalty() -> f32 {
    1.0
}

fn default_top_p() -> f32 {
    0.95
}

/// Snapshot of runtime memory & compute state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStats {
    pub active_sessions: usize,
    pub total_blocks: usize,
    pub ram_blocks_used: usize,
    pub ram_blocks_capacity: usize,
    pub ssd_blocks_swapped: usize,
    pub prefix_cache_hits: u64,
    pub cow_forks: u64,
    pub ssd_evictions: u64,
    pub ssd_reloads: u64,
    pub gpu_adapter: String,
    /// The loaded model's name, or "none".
    #[serde(default)]
    pub model: String,
    /// The simulated device's name, or "none".
    #[serde(default)]
    pub device: String,
    /// Cache blocks finished `chat_messages` requests left for later ones to reuse (owned by
    /// no session; `AIRT_KEEP_BLOCKS`).
    #[serde(default)]
    pub kept_blocks: usize,
}

/// A device airtd can simulate (a preset of `airt_engine::device`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// Short name (`pi5`).
    pub name: String,
    /// The processor and memory, for people.
    pub about: String,
    /// Fitted to measured runs on the real device; false: an estimate from its specification.
    pub calibrated: bool,
    /// Threads the simulated device runs the engine on (for a preset: all its cores).
    pub threads: usize,
}

/// What one chat turn would have taken on the simulated device: the predicted time of the
/// forward passes that really ran, split as `ChatDone`'s `prefill_ms` and `generate_ms`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimTimes {
    pub device: String,
    pub about: String,
    pub calibrated: bool,
    pub threads: usize,
    pub prefill_ms: f64,
    pub generate_ms: f64,
}

/// Daemon -> Client IPC responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response {
    Pong {
        version: String,
    },
    Stats(RuntimeStats),
    SessionCreated {
        session_id: SessionId,
        blocks_allocated: usize,
        prefix_cache_hits: usize,
    },
    SessionForked {
        session_id: SessionId,
        parent_id: SessionId,
        shared_blocks: usize,
    },
    TokensAppended {
        session_id: SessionId,
        total_tokens: usize,
        total_blocks: usize,
    },
    SessionEvicted {
        session_id: SessionId,
        blocks_moved_to_ssd: usize,
    },
    SessionClosed {
        session_id: SessionId,
        blocks_released: usize,
    },
    Generated {
        session_id: SessionId,
        tokens: Vec<TokenId>,
        /// The generated tokens as text.
        #[serde(default)]
        text: String,
    },
    ModelLoaded {
        name: String,
        arch: String,
        layers: usize,
        width: usize,
        vocab: usize,
        file_mib: usize,
        /// Cache bytes one token occupies, and the size of one cache block.
        kv_bytes_per_token: usize,
        block_bytes: usize,
        load_ms: u64,
    },
    Tokens {
        tokens: Vec<TokenId>,
    },
    /// One piece of a streamed reply.
    Token {
        text: String,
    },
    ChatDone {
        session_id: SessionId,
        /// Tokens this turn added before the reply, and how many of them came from blocks
        /// another session had already computed.
        prompt_tokens: usize,
        reused_tokens: usize,
        generated_tokens: usize,
        /// Tokens in the session after this turn.
        total_tokens: usize,
        /// "eos" (the model finished), "max_tokens", "context", "stop", "grammar", or
        /// "cancelled" (the client stopped reading).
        stop: String,
        prefill_ms: u64,
        generate_ms: u64,
        tokens_per_second: f32,
        text: String,
        /// The same turn on the simulated device, when one is set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sim: Option<SimTimes>,
    },
    /// The simulated device (none when `current` is absent) and the devices there are.
    Device {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        current: Option<DeviceInfo>,
        presets: Vec<DeviceInfo>,
    },
    CapabilityGranted {
        session_id: SessionId,
        domains: Vec<String>,
    },
    BrowserNavigated {
        session_id: SessionId,
        host: String,
        sandbox_mode: String,
        chromium_flags: Vec<String>,
    },
    GpuInfo {
        adapter: String,
        backend: String,
        matmul_verified: bool,
        rmsnorm_verified: bool,
    },
    Error {
        message: String,
    },
}

/// Default largest frame `read_message` accepts (`AIRT_MAX_FRAME_BYTES` overrides it).
pub const DEFAULT_MAX_FRAME_BYTES: usize = 4 << 20;

/// The largest frame `read_message` accepts: `AIRT_MAX_FRAME_BYTES`, else 4 MiB.
pub fn max_frame_bytes() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("AIRT_MAX_FRAME_BYTES").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(DEFAULT_MAX_FRAME_BYTES)
    })
}

/// One message as a frame: its JSON and a newline.
pub fn encode_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>, ProtocolError> {
    let mut frame = serde_json::to_vec(msg)?;
    frame.push(b'\n');
    Ok(frame)
}

/// Write a single newline-delimited JSON frame, in one write call.
pub fn write_message<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), ProtocolError> {
    writer.write_all(&encode_frame(msg)?)?;
    writer.flush()?;
    Ok(())
}

/// Read a single newline-delimited JSON frame of at most `max_frame_bytes()` bytes.
pub fn read_message<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut BufReader<R>,
) -> Result<T, ProtocolError> {
    read_message_limited(reader, max_frame_bytes())
}

/// Read a single newline-delimited JSON frame of at most `limit` bytes (the newline included).
/// A longer frame is an error, after reading at most `limit + 1` bytes of it.
pub fn read_message_limited<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut BufReader<R>,
    limit: usize,
) -> Result<T, ProtocolError> {
    let mut line = Vec::new();
    let n = (&mut *reader).take(limit as u64 + 1).read_until(b'\n', &mut line)?;
    if n == 0 {
        return Err(ProtocolError::Closed);
    }
    if n > limit {
        return Err(ProtocolError::TooLarge(limit));
    }
    Ok(serde_json::from_slice(&line)?)
}

/// The directory for the daemon's socket, swap file and audit log: `AIRT_RUNTIME_DIR`, else
/// `$XDG_RUNTIME_DIR/airt`, else `/tmp/airt-<uid>`.
pub fn runtime_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("AIRT_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(d).join("airt");
    }
    // SAFETY: geteuid has no preconditions.
    PathBuf::from(format!("/tmp/airt-{}", unsafe { libc::geteuid() }))
}

/// Check that `dir` is a private directory: a real directory (not a symlink), owned by this
/// process's user, with no permission bits for group or others.
pub fn check_private_dir(dir: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!("{} is not a directory (a symlink is refused)", dir.display()));
    }
    // SAFETY: geteuid has no preconditions.
    let uid = unsafe { libc::geteuid() };
    if meta.uid() != uid {
        return Err(format!("{} belongs to uid {}, not to this user (uid {uid})", dir.display(), meta.uid()));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!("{} is open to other users (mode {:o}); it must be 0700", dir.display(), meta.mode() & 0o777));
    }
    Ok(())
}

/// Create `dir` (and missing parents) with mode 0700 if it does not exist, then check it as
/// `check_private_dir` does.
pub fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    if std::fs::symlink_metadata(dir).is_err() {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    check_private_dir(dir)
}

/// The daemon's socket: `AIRT_SOCKET`, else `airtd.sock` in `runtime_dir()`, whose directory
/// must then pass `check_private_dir`.
pub fn socket_path() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("AIRT_SOCKET").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    let dir = runtime_dir();
    check_private_dir(&dir)?;
    Ok(dir.join("airtd.sock"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_done_without_sim_still_parses() {
        // A daemon from before `sim` existed.
        let old = r#"{"status":"chat_done","session_id":1,"prompt_tokens":20,"reused_tokens":0,"generated_tokens":7,"total_tokens":27,"stop":"eos","prefill_ms":310,"generate_ms":900,"tokens_per_second":7.8,"text":"Paris."}"#;
        match serde_json::from_str::<Response>(old).unwrap() {
            Response::ChatDone { sim, generated_tokens, .. } => assert!(sim.is_none() && generated_tokens == 7),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn chat_done_sim_round_trips_and_is_absent_without_a_device() {
        let sim = SimTimes { device: "pi5".into(), about: "Raspberry Pi 5".into(), calibrated: false, threads: 4, prefill_ms: 310.5, generate_ms: 113.25 };
        let done = |sim| Response::ChatDone {
            session_id: 1,
            prompt_tokens: 20,
            reused_tokens: 0,
            generated_tokens: 7,
            total_tokens: 27,
            stop: "eos".into(),
            prefill_ms: 310,
            generate_ms: 900,
            tokens_per_second: 7.8,
            text: "Paris.".into(),
            sim,
        };
        let json = serde_json::to_string(&done(Some(sim.clone()))).unwrap();
        assert!(json.contains(r#""sim":{"device":"pi5","about":"Raspberry Pi 5","calibrated":false,"threads":4,"prefill_ms":310.5,"generate_ms":113.25}"#), "{json}");
        match serde_json::from_str::<Response>(&json).unwrap() {
            Response::ChatDone { sim: Some(s), .. } => assert_eq!(s, sim),
            other => panic!("{other:?}"),
        }
        assert!(!serde_json::to_string(&done(None)).unwrap().contains("sim"));
    }

    #[test]
    fn device_request_with_and_without_a_name() {
        assert!(matches!(serde_json::from_str::<Request>(r#"{"op":"device"}"#).unwrap(), Request::Device { name: None }));
        assert!(matches!(serde_json::from_str::<Request>(r#"{"op":"device","name":"pi5"}"#).unwrap(), Request::Device { name: Some(n) } if n == "pi5"));
        let none = Response::Device { current: None, presets: vec![] };
        assert_eq!(serde_json::to_string(&none).unwrap(), r#"{"status":"device","presets":[]}"#);
    }

    #[test]
    fn frames_over_the_limit_are_refused_and_others_read() {
        let ping = encode_frame(&Request::Ping).unwrap();
        assert_eq!(ping, b"{\"op\":\"ping\"}\n");
        // Exactly at the limit (newline included): read.
        let mut r = BufReader::new(&ping[..]);
        assert!(matches!(read_message_limited::<_, Request>(&mut r, ping.len()), Ok(Request::Ping)));
        // One byte over: refused.
        let mut r = BufReader::new(&ping[..]);
        assert!(matches!(read_message_limited::<_, Request>(&mut r, ping.len() - 1), Err(ProtocolError::TooLarge(_))));
        // Bytes without a newline stop at the limit instead of growing without end.
        let endless = std::io::repeat(b'a');
        let mut r = BufReader::new(endless);
        assert!(matches!(read_message_limited::<_, Request>(&mut r, 1 << 16), Err(ProtocolError::TooLarge(_))));
        // A frame at end of input without a newline still parses; then the input is closed.
        let mut r = BufReader::new(&b"{\"op\":\"stats\"}"[..]);
        assert!(matches!(read_message_limited::<_, Request>(&mut r, 100), Ok(Request::Stats)));
        assert!(matches!(read_message_limited::<_, Request>(&mut r, 100), Err(ProtocolError::Closed)));
        assert_eq!(max_frame_bytes(), DEFAULT_MAX_FRAME_BYTES);
    }

    #[test]
    fn a_private_dir_must_be_ours_and_closed_to_others() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("airt-protocol-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("a/b");
        ensure_private_dir(&dir).unwrap();
        assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert!(check_private_dir(&dir).unwrap_err().contains("open to other users"));
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let link = base.join("link");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(check_private_dir(&link).unwrap_err().contains("symlink"));
        assert!(ensure_private_dir(&link).is_err());
        let file = base.join("file");
        std::fs::write(&file, b"").unwrap();
        assert!(check_private_dir(&file).is_err());
        // Owned by another user: /, owned by root, unless the tests run as root.
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } != 0 {
            assert!(check_private_dir(Path::new("/")).is_err());
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn chat_messages_take_the_chat_defaults() {
        let req = r#"{"op":"chat_messages","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}"#;
        match serde_json::from_str::<Request>(req).unwrap() {
            Request::ChatMessages { messages, max_tokens, temperature, top_p, repeat_penalty, stop, json_schema, .. } => {
                assert_eq!(messages, vec![ChatMessage { role: "system".into(), content: "Be brief.".into() }, ChatMessage { role: "user".into(), content: "Hi".into() }]);
                assert_eq!((max_tokens, temperature, top_p, repeat_penalty), (default_max_tokens(), 0.0, default_top_p(), 1.0));
                assert!(stop.is_empty() && json_schema.is_none());
            }
            other => panic!("{other:?}"),
        }
        // A message without content is refused, not taken as empty.
        assert!(serde_json::from_str::<Request>(r#"{"op":"chat_messages","messages":[{"role":"user"}]}"#).is_err());
    }

    #[test]
    fn stats_without_device_still_parse() {
        let old = r#"{"status":"stats","active_sessions":0,"total_blocks":0,"ram_blocks_used":0,"ram_blocks_capacity":64,"ssd_blocks_swapped":0,"prefix_cache_hits":0,"cow_forks":0,"ssd_evictions":0,"ssd_reloads":0,"gpu_adapter":"cpu"}"#;
        match serde_json::from_str::<Response>(old).unwrap() {
            Response::Stats(s) => assert_eq!(s.device, ""),
            other => panic!("{other:?}"),
        }
    }
}
