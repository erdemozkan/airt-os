use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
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
    /// Text to the loaded model's token ids.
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
    /// Read or set the simulated device (`airt_engine::device`): without `name`, report
    /// the current one and the presets; with a preset's name, simulate it; with "none"
    /// (or "off"), stop. Answered with `Device` (or `Error` for an unknown name).
    Device {
        #[serde(default)]
        name: Option<String>,
    },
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
        /// "eos" (the model finished), "max_tokens" or "context".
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

/// Write a single newline-delimited JSON frame.
pub fn write_message<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), ProtocolError> {
    let json = serde_json::to_string(msg)?;
    writer.write_all(json.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Read a single newline-delimited JSON frame.
pub fn read_message<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut BufReader<R>,
) -> Result<T, ProtocolError> {
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Err(ProtocolError::Closed);
    }
    Ok(serde_json::from_str(&line)?)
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
    fn stats_without_device_still_parse() {
        let old = r#"{"status":"stats","active_sessions":0,"total_blocks":0,"ram_blocks_used":0,"ram_blocks_capacity":64,"ssd_blocks_swapped":0,"prefix_cache_hits":0,"cow_forks":0,"ssd_evictions":0,"ssd_reloads":0,"gpu_adapter":"cpu"}"#;
        match serde_json::from_str::<Response>(old).unwrap() {
            Response::Stats(s) => assert_eq!(s.device, ""),
            other => panic!("{other:?}"),
        }
    }
}
