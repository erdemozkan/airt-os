//! The airt-engine CPU inference engine as a WebAssembly module, for running
//! a GGUF model directly in a browser tab (or Node) with no emulator between.
//!
//! The interface is a small C ABI of numbers and pointers into the module's
//! memory, so that JavaScript needs no generated glue (no wasm-bindgen): it
//! writes bytes with `airt_alloc`, calls a function, and reads results from
//! the buffers named by `airt_text_ptr`, `airt_tokens_ptr` and
//! `airt_error_ptr`. One model is loaded at a time.
//!
//! | export                                   | what it does |
//! |------------------------------------------|--------------|
//! | `airt_alloc(len) -> ptr`, `airt_free(ptr, len)` | bytes for the caller; null when memory runs out |
//! | `airt_load(ptr, len) -> 0 / -1`          | a GGUF model from bytes made by `airt_alloc(len)` (it takes them over) |
//! | `airt_unload()`                          | frees the model |
//! | `airt_info() -> len`                     | the model's shape as JSON in the text buffer |
//! | `airt_set_kernel(ptr, len) -> 0 / -1`    | the matrix kernel by name (`scalar`, `simd128`, `float`) |
//! | `airt_tokenize(ptr, len) -> n / -1`      | UTF-8 text to `n` ids in the tokens buffer (markers such as `<|im_start|>` included) |
//! | `airt_token_id(ptr, len) -> id / -1`     | the id of a token given its exact text |
//! | `airt_is_control(id)`, `airt_bos()`, `airt_eos()` | marker tokens (-1: none) |
//! | `airt_reset()`, `airt_pos() -> n`        | forget the conversation; tokens in the cache |
//! | `airt_forward(id, want_logits) -> pos / -1` | run one token at the next position |
//! | `airt_sampler(temp, top_k, top_p, repeat_penalty, seed) -> 0 / -1` | sampling settings |
//! | `airt_sample() -> id / -1`               | the next token from the last logits |
//! | `airt_decode(id) -> len`, `airt_decode_flush() -> len` | text completed by a token (control tokens give none) |
//!
//! Every call that can fail returns -1 and leaves a message behind
//! `airt_error_ptr` / `airt_error_len`. A panic stores its message there too,
//! then traps; the instance is unusable afterwards (create a new one).
//!
//! Threads: wasm32-unknown-unknown cannot start threads, so the engine runs
//! with a pool of one (the calling thread only).

use airt_engine::sample::Sampling;
use airt_engine::tokenizer::Utf8Stream;
use airt_engine::{Engine, Kernel, KvStore, Model, Sampler, Slots, Tokenizer};
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;

/// Positions per cache chunk. A power of two, so finding a slot is a shift and a mask.
const KV_CHUNK: usize = 256;

/// A key/value cache in the engine's layer-major order (each layer's positions one after
/// another, each a slot in the model's cache format), held in chunks of `KV_CHUNK` positions.
/// The cache grows one chunk per layer at a time with fallible allocations, so a conversation
/// too long for the module's memory (4 GiB at most in wasm32) ends with an error instead of an
/// abort. Chunks are never moved or copied and all have one size, so the memory fills up
/// evenly instead of with the holes that growing one buffer per layer leaves behind.
struct FlatKv {
    slot_bytes: usize,
    /// Per layer, its chunks in position order.
    layers: Vec<Vec<Vec<u8>>>,
}

impl FlatKv {
    fn new(model: &Model) -> Self {
        let n_layer = model.cfg.n_layer;
        FlatKv { slot_bytes: model.kv_bytes_per_token() / n_layer.max(1), layers: vec![Vec::new(); n_layer] }
    }

    /// Room for positions `0..=pos`.
    fn reserve_through(&mut self, pos: usize) -> Result<(), String> {
        let chunks = pos / KV_CHUNK + 1;
        let chunk_bytes = KV_CHUNK * self.slot_bytes;
        let n_layer = self.layers.len();
        for layer in &mut self.layers {
            while layer.len() < chunks {
                let mut c = Vec::new();
                c.try_reserve_exact(chunk_bytes).map_err(|_| {
                    let total = chunks * chunk_bytes * n_layer;
                    format!("out of memory for the cache at {} tokens ({} MiB)", pos + 1, total >> 20)
                })?;
                c.resize(chunk_bytes, 0);
                layer.push(c);
            }
        }
        Ok(())
    }

    fn range(&self, pos: usize) -> std::ops::Range<usize> {
        let start = (pos % KV_CHUNK) * self.slot_bytes;
        start..start + self.slot_bytes
    }

    /// Forget every position. The chunks are kept and written again by the next conversation.
    fn clear(&mut self) {}
}

impl KvStore for FlatKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        &self.layers[layer][pos / KV_CHUNK][self.range(pos)]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let r = self.range(pos);
        &mut self.layers[layer][pos / KV_CHUNK][r]
    }
    /// The rest of the position's chunk.
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let count = (KV_CHUNK - pos % KV_CHUNK).min(max).max(1);
        let start = self.range(pos).start;
        Slots { bytes: &self.layers[layer][pos / KV_CHUNK][start..start + count * self.slot_bytes], stride: self.slot_bytes, count }
    }
}

/// A loaded model and one conversation with it.
struct Session {
    model: Model,
    tok: Tokenizer,
    engine: Engine,
    kv: FlatKv,
    sampler: Sampler,
    /// Tokens run so far (their count is the next position); the repeat
    /// penalty reads them.
    history: Vec<u32>,
    /// Whether `engine.logits` belongs to the last token run.
    have_logits: bool,
    utf8: Utf8Stream,
}

#[derive(Default)]
struct State {
    session: Option<Session>,
    /// Results handed to JavaScript by pointer and length.
    text: Vec<u8>,
    tokens: Vec<u32>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
    /// Apart from `STATE`, so that a panic in the middle of a call can still leave its message.
    static ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(msg: impl Into<String>) {
    ERROR.with(|e| {
        if let Ok(mut e) = e.try_borrow_mut() {
            *e = msg.into();
        }
    });
}

/// Panic messages go to the error buffer: on wasm32-unknown-unknown there is no
/// standard error to print them to, and the panic itself is only a trap.
fn install_panic_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::panic::set_hook(Box::new(|info| set_error(format!("panic: {info}")))));
}

/// Run `f` on the loaded session; -1 and an error when there is none or `f` fails.
fn with_session(f: impl FnOnce(&mut Session, &mut Vec<u8>, &mut Vec<u32>) -> Result<i32, String>) -> i32 {
    STATE.with(|s| {
        let s = &mut *s.borrow_mut();
        let result = match s.session.as_mut() {
            Some(session) => f(session, &mut s.text, &mut s.tokens),
            None => Err("no model is loaded".to_string()),
        };
        result.unwrap_or_else(|e| {
            set_error(e);
            -1
        })
    })
}

/// The UTF-8 text at `ptr`, `len` bytes, written there by the caller.
///
/// # Safety
/// `ptr` must point to `len` readable bytes (or `len` be 0).
unsafe fn text_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 {
        return Ok("");
    }
    // SAFETY: the caller's promise above.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).map_err(|e| format!("the text is not UTF-8: {e}"))
}

/// `len` bytes for the caller to fill; null when memory runs out. A length of
/// 0 gives a dangling, non-null pointer that must not be read.
#[no_mangle]
pub extern "C" fn airt_alloc(len: usize) -> *mut u8 {
    install_panic_hook();
    if len == 0 {
        return std::ptr::NonNull::dangling().as_ptr();
    }
    let Ok(layout) = Layout::array::<u8>(len) else { return std::ptr::null_mut() };
    // SAFETY: the layout has a non-zero size.
    let p = unsafe { alloc(layout) };
    if p.is_null() {
        set_error(format!("out of memory: cannot allocate {} MiB", len >> 20));
    }
    p
}

/// Free bytes from `airt_alloc(len)` (not ones handed to `airt_load`).
///
/// # Safety
/// `ptr` must come from `airt_alloc(len)` with the same `len`, and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn airt_free(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    // SAFETY: the caller's promise above; the layout is the one `airt_alloc` used.
    unsafe { dealloc(ptr, Layout::array::<u8>(len).unwrap()) }
}

/// Load a GGUF model from `len` bytes at `ptr`, which must come from
/// `airt_alloc(len)`; the module takes them over (they are the model's
/// weights from now on, and freed with it, or at once if loading fails).
/// Replaces the model loaded before. 0, or -1 and an error.
///
/// # Safety
/// `ptr` must come from `airt_alloc(len)` with the same `len`, and the caller
/// must not use or free it afterwards.
#[no_mangle]
pub unsafe extern "C" fn airt_load(ptr: *mut u8, len: usize) -> i32 {
    install_panic_hook();
    if len == 0 || ptr.is_null() {
        set_error("the model file is empty");
        return -1;
    }
    // SAFETY: allocated by `airt_alloc(len)` with the global allocator, as a
    // `Vec<u8>` of capacity `len` would have been; the caller hands it over.
    let bytes = unsafe { Vec::from_raw_parts(ptr, len, len) };
    STATE.with(|s| {
        // Free the old model first: two large models may not fit together.
        s.borrow_mut().session = None;
        let loaded = Model::from_bytes(bytes).map_err(|e| e.to_string()).and_then(|model| {
            let tok = Tokenizer::from_gguf(&model.header).map_err(|e| format!("cannot read the tokenizer: {e}"))?;
            // One thread: the pool would otherwise try to start workers.
            let engine = Engine::with_threads(&model, 1);
            let kv = FlatKv::new(&model);
            Ok(Session { model, tok, engine, kv, sampler: Sampler::with(Sampling::default()), history: Vec::new(), have_logits: false, utf8: Utf8Stream::default() })
        });
        match loaded {
            Ok(session) => {
                s.borrow_mut().session = Some(session);
                0
            }
            Err(e) => {
                set_error(e);
                -1
            }
        }
    })
}

/// Free the model and its conversation.
#[no_mangle]
pub extern "C" fn airt_unload() {
    STATE.with(|s| s.borrow_mut().session = None);
}

/// The model as JSON in the text buffer: name, architecture, kernel, shape,
/// context length, cache bytes per token, file size, and the bos/eos ids
/// (null when the vocabulary has none). Returns its length, or -1.
#[no_mangle]
pub extern "C" fn airt_info() -> i32 {
    with_session(|s, text, _| {
        let c = &s.model.cfg;
        let mut j = String::from("{");
        let mut field = |key: &str, value: String| {
            if j.len() > 1 {
                j.push(',');
            }
            airt_engine::json::write_string(key, &mut j);
            j.push(':');
            j.push_str(&value);
        };
        let string = |v: &str| {
            let mut out = String::new();
            airt_engine::json::write_string(v, &mut out);
            out
        };
        let id = |v: Option<u32>| v.map_or("null".to_string(), |v| v.to_string());
        field("name", string(&c.name));
        field("arch", string(&c.arch));
        field("kernel", string(s.model.kernel().name()));
        field("n_layer", c.n_layer.to_string());
        field("n_embd", c.n_embd.to_string());
        field("n_head", c.n_head.to_string());
        field("n_kv_head", c.n_kv_head.to_string());
        field("n_vocab", c.n_vocab.to_string());
        field("n_ctx", c.n_ctx.to_string());
        field("kv_bytes_per_token", s.model.kv_bytes_per_token().to_string());
        field("file_bytes", s.model.file_bytes().to_string());
        field("weight_bytes_per_token", s.model.weight_bytes_per_token(true).to_string());
        field("bos", id(s.tok.bos));
        field("eos", id(s.tok.eos));
        j.push('}');
        *text = j.into_bytes();
        Ok(text.len() as i32)
    })
}

/// Use the matrix kernel named by the text at `ptr` (see `Kernel::name`) if
/// this module can run it. 0, or -1 and an error.
///
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn airt_set_kernel(ptr: *const u8, len: usize) -> i32 {
    // SAFETY: passed on from the caller.
    let name = unsafe { text_arg(ptr, len) };
    with_session(|s, _, _| {
        let name = name?;
        match Kernel::parse(name) {
            Some(k) if k.available() => {
                s.model.set_kernel(k).map_err(|e| e.to_string())?;
                Ok(0)
            }
            _ => Err(format!("kernel `{name}` is not available in this module")),
        }
    })
}

/// Tokenize the UTF-8 text at `ptr` (markers such as `<|im_start|>` become
/// their own tokens; no beginning-of-text token is added). The ids are left
/// in the tokens buffer (`airt_tokens_ptr`, u32 each); returns how many, or -1.
///
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn airt_tokenize(ptr: *const u8, len: usize) -> i32 {
    // SAFETY: passed on from the caller.
    let text = unsafe { text_arg(ptr, len) };
    with_session(|s, _, tokens| {
        *tokens = s.tok.encode(text?, true);
        Ok(tokens.len() as i32)
    })
}

/// The id of the token whose text is exactly the UTF-8 text at `ptr` (for
/// example `<|im_end|>`), or -1 when the vocabulary has none (no error is set).
///
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn airt_token_id(ptr: *const u8, len: usize) -> i32 {
    // SAFETY: passed on from the caller.
    let text = unsafe { text_arg(ptr, len) };
    with_session(|s, _, _| Ok(s.tok.id_of(text?).map_or(-1, |id| id as i32)))
}

/// 1 if `id` is a control token (a marker such as `<|im_end|>`), else 0.
#[no_mangle]
pub extern "C" fn airt_is_control(id: u32) -> i32 {
    with_session(|s, _, _| Ok(s.tok.is_control(id) as i32))
}

/// The beginning-of-text token, or -1.
#[no_mangle]
pub extern "C" fn airt_bos() -> i32 {
    with_session(|s, _, _| Ok(s.tok.bos.map_or(-1, |v| v as i32)))
}

/// The end-of-text token, or -1.
#[no_mangle]
pub extern "C" fn airt_eos() -> i32 {
    with_session(|s, _, _| Ok(s.tok.eos.map_or(-1, |v| v as i32)))
}

/// Forget the conversation: an empty cache, position 0. The cache's memory
/// is kept for the next one.
#[no_mangle]
pub extern "C" fn airt_reset() -> i32 {
    with_session(|s, _, _| {
        s.kv.clear();
        s.history.clear();
        s.have_logits = false;
        s.utf8 = Utf8Stream::default();
        Ok(0)
    })
}

/// Tokens in the cache: the position the next `airt_forward` runs at.
#[no_mangle]
pub extern "C" fn airt_pos() -> i32 {
    with_session(|s, _, _| Ok(s.history.len() as i32))
}

/// Run token `id` at the next position. With `want_logits` non-zero the
/// scores of every next token are computed (needed before `airt_sample`;
/// prompt tokens other than the last can skip them). Returns the new
/// position, or -1 (a bad id, the model's context length reached, or no
/// memory left for the cache).
#[no_mangle]
pub extern "C" fn airt_forward(id: u32, want_logits: i32) -> i32 {
    with_session(|s, _, _| {
        let pos = s.history.len();
        if id as usize >= s.model.cfg.n_vocab {
            return Err(format!("token {id} is outside the vocabulary of {}", s.model.cfg.n_vocab));
        }
        if pos >= s.model.cfg.n_ctx {
            return Err(format!("the context is full ({} tokens)", s.model.cfg.n_ctx));
        }
        s.kv.reserve_through(pos)?;
        s.engine.forward(&s.model, &mut s.kv, id, pos, want_logits != 0).map_err(|e| e.to_string())?;
        s.history.push(id);
        s.have_logits = want_logits != 0;
        Ok(s.history.len() as i32)
    })
}

/// Sampling settings for `airt_sample`: temperature (0: the best token),
/// top-k (0: all), top-p (1: all), repeat penalty (1: off, over the last 64
/// tokens) and seed. 0, or -1 and an error naming the setting out of range.
#[no_mangle]
pub extern "C" fn airt_sampler(temperature: f32, top_k: u32, top_p: f32, repeat_penalty: f32, seed: u32) -> i32 {
    with_session(|s, _, _| {
        let st = Sampling { temperature, top_k: top_k as usize, top_p, repeat_penalty, seed, ..Sampling::default() };
        st.check().map_err(|e| e.to_string())?;
        s.sampler = Sampler::with(st);
        Ok(0)
    })
}

/// The next token, chosen from the logits of the last `airt_forward` (which
/// must have asked for them) with the settings of `airt_sampler`. It is not
/// run: pass it to `airt_forward` to continue.
#[no_mangle]
pub extern "C" fn airt_sample() -> i32 {
    with_session(|s, _, _| {
        if !s.have_logits {
            return Err("no logits: run a token with want_logits first".into());
        }
        Ok(s.sampler.pick(&s.engine.logits, &s.history, None) as i32)
    })
}

/// The text that token `id` completes, in the text buffer; returns its
/// length in bytes (0 while a character spread over several tokens is not
/// complete, and for control tokens, which are markers rather than text).
#[no_mangle]
pub extern "C" fn airt_decode(id: u32) -> i32 {
    with_session(|s, text, _| {
        text.clear();
        if !s.tok.is_control(id) {
            let mut bytes = Vec::new();
            s.tok.token_bytes(id, &mut bytes);
            text.extend_from_slice(s.utf8.push(&bytes).as_bytes());
        }
        Ok(text.len() as i32)
    })
}

/// What `airt_decode` held back (an incomplete character at the end of the
/// reply, written out with replacement characters), in the text buffer.
#[no_mangle]
pub extern "C" fn airt_decode_flush() -> i32 {
    with_session(|s, text, _| {
        *text = s.utf8.finish().into_bytes();
        Ok(text.len() as i32)
    })
}

/// The text buffer: the last result of `airt_info`, `airt_decode` or `airt_decode_flush`.
#[no_mangle]
pub extern "C" fn airt_text_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().text.as_ptr())
}

#[no_mangle]
pub extern "C" fn airt_text_len() -> usize {
    STATE.with(|s| s.borrow().text.len())
}

/// The tokens buffer: the ids of the last `airt_tokenize`, as u32.
#[no_mangle]
pub extern "C" fn airt_tokens_ptr() -> *const u32 {
    STATE.with(|s| s.borrow().tokens.as_ptr())
}

/// The message of the last error (or panic), UTF-8.
#[no_mangle]
pub extern "C" fn airt_error_ptr() -> *const u8 {
    ERROR.with(|e| e.try_borrow().map_or(std::ptr::null(), |e| e.as_ptr()))
}

#[no_mangle]
pub extern "C" fn airt_error_len() -> usize {
    ERROR.with(|e| e.try_borrow().map_or(0, |e| e.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error() -> String {
        ERROR.with(|e| e.borrow().clone())
    }

    #[test]
    fn calls_without_a_model_fail_with_a_message() {
        assert_eq!(airt_forward(1, 1), -1);
        assert_eq!(error(), "no model is loaded");
        assert_eq!(airt_info(), -1);
    }

    #[test]
    fn a_buffer_that_is_not_gguf_is_refused_and_freed() {
        let p = airt_alloc(64);
        assert!(!p.is_null());
        // SAFETY: 64 writable bytes from airt_alloc(64), handed over to airt_load.
        unsafe {
            std::ptr::write_bytes(p, 7, 64);
            assert_eq!(airt_load(p, 64), -1);
        }
        assert!(error().contains("GGUF"), "{}", error());
        let q = airt_alloc(0);
        // SAFETY: the zero-length buffer from airt_alloc(0).
        unsafe { airt_free(q, 0) };
    }

    #[test]
    fn the_cache_grows_to_the_position_asked_for() {
        let mut kv = FlatKv { slot_bytes: 16, layers: vec![Vec::new(); 2] };
        kv.reserve_through(3).unwrap();
        assert!(kv.layers.iter().all(|l| l.len() == 1 && l[0].len() == KV_CHUNK * 16));
        kv.slot_mut(1, 3).fill(9);
        assert_eq!(kv.slot(1, 3), &[9; 16]);
        assert_eq!(kv.slot(0, 3), &[0; 16]);
        assert_eq!(kv.range(3), 48..64);
        // The next chunk starts at KV_CHUNK; earlier chunks stay where they are.
        let first = kv.layers[1][0].as_ptr();
        kv.reserve_through(KV_CHUNK).unwrap();
        assert!(kv.layers.iter().all(|l| l.len() == 2));
        assert_eq!(kv.layers[1][0].as_ptr(), first);
        kv.slot_mut(0, KV_CHUNK + 1).fill(5);
        assert_eq!(kv.slot(0, KV_CHUNK + 1), &[5; 16]);
        assert_eq!(kv.range(KV_CHUNK + 1), 16..32);
        assert_eq!(kv.slot(1, 3), &[9; 16]);
        kv.clear();
        kv.reserve_through(0).unwrap();
        assert!(kv.layers.iter().all(|l| l.len() == 2));
    }
}
