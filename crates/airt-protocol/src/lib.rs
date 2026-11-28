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
