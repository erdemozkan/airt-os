//! Real inference for the daemon: a loaded model whose attention cache lives
//! in the paged, copy-on-write cache blocks (`airt_kv::PagedKvPool`).
//!
//! A session's tokens map onto its chain of blocks: token `p` is in block
//! `p / tokens_per_block`. A block that is full is registered under the hash
//! of every token up to its end, so another session that starts with the same
//! tokens takes the block as it is and skips computing those tokens. A fork
//! shares every block; the first token it adds to a shared, partly filled
//! tail block copies that block.

use airt_engine::device::{multi_pass_seconds, Device};
use airt_engine::infer::{Engine, KvStore, Logits, PhaseTimes, SeqStep, Slots, PHASE_NAMES};
use airt_engine::grammar::{GrammarMatcher, TokenTable};
use airt_engine::json::Json;
use airt_engine::sample::{stop_scan, Sampler};
use std::collections::HashSet;
use std::sync::Arc;
use airt_engine::model::Model;
use airt_engine::tokenizer::{Tokenizer, Utf8Stream};
use airt_kv::{BlockId, BlockTier, PagedKvPool, Place, TokenId};

/// A session's tokens and the cache blocks that hold their keys and values.
#[derive(Default, Clone)]
pub struct Chain {
    pub tokens: Vec<TokenId>,
    pub blocks: Vec<BlockId>,
    /// Hash of all tokens in the full blocks so far (`PagedKvPool::hash_prefix` chained).
    pub rolling_hash: u64,
}

/// What `Llm::extend` did with the tokens it was given.
#[derive(Default, Clone, Copy)]
pub struct Grow {
    /// Tokens run through the model.
    pub computed: usize,
    /// Tokens taken from blocks another session had already computed.
    pub reused: usize,
}

impl Llm {
    /// Threads the engine shares its matrix work between.
    pub fn threads(&self) -> usize {
        self.engine.threads()
    }
}

/// A simulated device: every forward pass adds the time it would take there
/// (`airt_engine::device::pass_seconds`, from the model's shape and the
/// pass's position, tokens and logits; not tokenizing or sampling).
#[derive(Clone)]
pub struct Sim {
    pub dev: Device,
    /// Threads the device runs the engine on (not this machine's).
    pub threads: usize,
}

pub struct Llm {
    pub model: Model,
    pub tok: Tokenizer,
    engine: Engine,
    /// Tokens that end a reply (end of text, end of a chat turn).
    stop: Vec<TokenId>,
    format: ChatFormat,
    default_system: Option<String>,
    /// Every token's bytes for grammars, built the first time one is used.
    table: Option<Arc<TokenTable>>,
    /// The simulated device, if any, and the seconds of every pass run on it so far.
    pub sim: Option<Sim>,
    pub sim_seconds: f64,
    /// Whether the current turn needs more new blocks than the pool has free (`plan`): then a
    /// block may evict the least recently used one to stay next to the chain's previous block
    /// (`PagedKvPool::alloc_block_at`), as the pool would evict for this turn anyway.
    #[cfg_attr(not(test), allow(dead_code))]
    evict_to_place: bool,
    /// The scores the last serial pass left (`extend`, `refresh_logits`; read by `generate`).
    #[cfg_attr(not(test), allow(dead_code))]
    scores: Scores,
    /// The blocks other running requests hold pinned, while the scheduler works for one
    /// (`unpin_except`); empty otherwise.
    pub held: HashSet<BlockId>,
    /// Tokens `generate` drafts at most per pass (`AIRT_DRAFT`, default `DRAFT_TOKENS`; 0: off).
    pub draft_max: usize,
    /// Drafting so far: batched passes, tokens drafted, drafted tokens kept.
    pub draft_stats: (usize, usize, usize),
    /// Every forward pass so far: its position, tokens and scores (for the tests).
    #[cfg(test)]
    pub passes: Vec<(usize, usize, Logits)>,
}

/// Tokens drafted at most per pass by default (`Llm::generate`).
pub const DRAFT_TOKENS: usize = 8;
/// The last tokens that must have occurred earlier for a draft. Three (the lookup's own
/// default) drafted after chance repeats in free prose, where nearly every draft is wrong and
/// costs a batched pass; four kept almost all of the drafts that copy text or code.
const DRAFT_MIN_MATCH: usize = 4;

/// How a chat turn is written for the model, from the markers its tokenizer has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// No chat markers: the user's text as it is.
    Plain,
    /// `<|im_start|>role\n...<|im_end|>` (SmolLM2, Qwen). With `no_think`
    /// (Qwen3), each reply starts after an empty `<think>` block, which is
    /// how Qwen3's template turns its reasoning off.
    ChatMl { no_think: bool },
    /// Llama 3: `<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`.
    Llama3,
}

/// The start of Llama 3.2's system turn, with the fixed date its template uses when it has no
/// clock: replies then do not depend on the guest's time.
const LLAMA3_PREAMBLE: &str = "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n";

/// One piece of a chat turn (`Llm::chat_pieces`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Piece<'a> {
    /// A marker of the chat template, such as `<|im_start|>`.
    Marker(&'static str),
    /// Text: never tokenized into markers.
    Text(&'a str),
}

/// Who wrote a turn of a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

/// One turn of a conversation: its writer and text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn<'a> {
    pub role: Role,
    pub text: &'a str,
}

/// Tokens of a prompt that one forward pass takes at most: several blocks, so that each
/// weight is read once for more tokens (`Llm::extend_until`).
pub(crate) const PASS_TOKENS: usize = 64;
/// Bytes of attention scores (tokens x heads x positions) that a pass of more than one
/// block may need at most: long contexts go back to a block per pass.
const PASS_SCORE_BYTES: usize = 32 << 20;

/// The error of a prompt pass stopped because its client left (`Llm::extend_until`).
pub const PROMPT_CANCELLED: &str = "cancelled: the client left during the prompt";

/// A `chat_messages` request's messages as a system prompt and turns: at most one system
/// message, and only first; then user and assistant messages, the last one the user's.
pub fn conversation(messages: &[airt_protocol::ChatMessage]) -> Result<(Option<&str>, Vec<Turn<'_>>), String> {
    let mut system = None;
    let mut turns = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        let role = match m.role.as_str() {
            "system" if i == 0 => {
                system = Some(m.content.as_str());
                continue;
            }
            "system" => return Err(format!("message {i}: a system message may only come first")),
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => return Err(format!("message {i}: unknown role {other:?} (system, user or assistant)")),
        };
        turns.push(Turn { role, text: m.content.as_str() });
    }
    match turns.last() {
        Some(t) if t.role == Role::User => Ok((system, turns)),
        Some(_) => Err("the last message must be the user's".into()),
        None => Err("no user message".into()),
    }
}

/// Turns as the template's pieces. `first`: the chain is empty, so the system turn opens it;
/// else the turn before is closed first if the reply was `cut_short`. Each turn follows, then
/// the header of the assistant's reply. An earlier reply of Qwen3 (`no_think`) is written
/// after the same empty `<think>` block its reply started from, so its tokens are the ones
/// the model saw and its cache blocks can be reused.
fn turn_pieces<'a>(format: ChatFormat, system: Option<&'a str>, first: bool, cut_short: bool, turns: &[Turn<'a>]) -> Vec<Piece<'a>> {
    use Piece::{Marker as M, Text as T};
    let mut p = Vec::new();
    match format {
        ChatFormat::Plain => {
            for (i, turn) in turns.iter().enumerate() {
                if i > 0 {
                    p.push(T("\n"));
                }
                p.push(T(turn.text));
            }
        }
        ChatFormat::ChatMl { no_think } => {
            let empty_think = [M("<think>"), T("\n\n"), M("</think>"), T("\n\n")];
            if first {
                if let Some(sys) = system {
                    p.extend([M("<|im_start|>"), T("system\n"), T(sys), M("<|im_end|>"), T("\n")]);
                }
            } else {
                if cut_short {
                    p.push(M("<|im_end|>"));
                }
                p.push(T("\n"));
            }
            for turn in turns {
                match turn.role {
                    Role::User => p.extend([M("<|im_start|>"), T("user\n")]),
                    Role::Assistant => {
                        p.extend([M("<|im_start|>"), T("assistant\n")]);
                        if no_think {
                            p.extend(empty_think);
                        }
                    }
                }
                p.extend([T(turn.text), M("<|im_end|>"), T("\n")]);
            }
            p.extend([M("<|im_start|>"), T("assistant\n")]);
            if no_think {
                p.extend(empty_think);
            }
        }
        ChatFormat::Llama3 => {
            if first {
                // Llama 3.2's template always writes a system turn with the dates.
                p.extend([M("<|begin_of_text|>"), M("<|start_header_id|>"), T("system"), M("<|end_header_id|>"), T("\n\n")]);
                p.extend([T(LLAMA3_PREAMBLE), T(system.unwrap_or("")), M("<|eot_id|>")]);
            } else if cut_short {
                p.push(M("<|eot_id|>"));
            }
            for turn in turns {
                let role = match turn.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                };
                p.extend([M("<|start_header_id|>"), T(role), M("<|end_header_id|>"), T("\n\n"), T(turn.text), M("<|eot_id|>")]);
            }
            p.extend([M("<|start_header_id|>"), T("assistant"), M("<|end_header_id|>"), T("\n\n")]);
        }
    }
    p
}

/// Pieces joined into the text the model reads.
#[cfg(test)]
fn pieces_text(pieces: &[Piece]) -> String {
    pieces.iter().map(|p| match p {
        Piece::Marker(s) | Piece::Text(s) => *s,
    }).collect()
}

/// The times gathered so far, leaving a fresh count in their place; None (and still None) when
/// profiling is off. (`Option::replace` would switch profiling on.)
fn take_times(profile: &mut Option<PhaseTimes>) -> Option<PhaseTimes> {
    profile.as_mut().map(std::mem::take)
}

/// The cache blocks of one chain as the engine's key/value store, for one pass. A block is
/// layer-major: each layer's `tokens_per_block` slots one after another (position-major order
/// put one layer's positions `n_layer x slot` apart, 64 KiB for Llama 3.2 1B, a power of two
/// that made them share cache sets: COST-MODEL.md). The pool keeps blocks in superblocks, where
/// a layer's piece of the next slot follows this one's, so a session in consecutive slots reads
/// each layer's positions in one contiguous run (`layer_stride` apart from layer to layer).
struct PoolKv<'a> {
    /// The pool, borrowed for the whole pass: nothing else can move, evict or replace a block's
    /// bytes while `bases` points into them. Several stores (`views`, the chains of one pass)
    /// share one borrow; each writes only its own private blocks (`Llm::run_pass`).
    _pool: std::marker::PhantomData<&'a mut PagedKvPool>,
    /// The RAM slot of each of the chain's blocks, looked up once: the blocks are pinned, so
    /// none of them moves. (A map lookup on every read made attention 30-70% slower.) Read
    /// only by the tests now; `bases` is what reads use.
    #[cfg_attr(not(test), allow(dead_code))]
    ram_slots: Vec<usize>,
    /// Where each block's layer-0 piece starts, resolved once per pass from `ram_slots`: a read
    /// is then one load and an offset, where going through the pool for each read (the slot
    /// table, its `Option`, two bounds checks, a stack frame) cost the i7 about 2-5 ns per read,
    /// 5-7% of attention against the engine's own store.
    bases: Vec<*mut u8>,
    /// Bytes from a block's piece of one layer to its piece of the next (the pool's superblock
    /// layout: `run x tokens_per_block x row_stride`).
    layer_stride: usize,
    /// Bytes from one position's slot to the next in a piece: `slot_bytes`, plus the pool's row
    /// pad when it has one (`PagedKvPool::set_row_pad`).
    row_stride: usize,
    tokens_per_block: usize,
    /// log2 of `tokens_per_block` when it is a power of two (airtd's 16): a slot's block and
    /// place in it by shift and mask. Attention reads one slot per query head and position,
    /// and a run-time division per read cost the 2017 MacBook Pro's i7 about 5-7 ns each.
    block_shift: Option<u32>,
    n_layer: usize,
    slot_bytes: usize,
    /// The chain's blocks (for the tests' reference reads).
    #[cfg(test)]
    block_ids: Vec<BlockId>,
}

// SAFETY: `bases` points into the pool's block buffers, which `PoolKv` borrows mutably for its
// whole life; reads through `&PoolKv` only read them, and writes need `&mut PoolKv` (and go only
// to the chain's own blocks, which no other store of the pass reads or writes).
unsafe impl Sync for PoolKv<'_> {}

impl<'a> PoolKv<'a> {
    /// The store of one chain.
    #[cfg(test)]
    fn new(pool: &'a mut PagedKvPool, blocks: &[BlockId], n_layer: usize, slot_bytes: usize) -> Self {
        Self::views(pool, &[blocks], n_layer, slot_bytes).pop().expect("one store")
    }

    /// The stores of several chains for one pass, under one borrow of the pool.
    fn views(pool: &'a mut PagedKvPool, chains: &[&[BlockId]], n_layer: usize, slot_bytes: usize) -> Vec<Self> {
        chains.iter().map(|blocks| Self::view(pool, blocks, n_layer, slot_bytes)).collect()
    }

    fn view(pool: &mut PagedKvPool, blocks: &[BlockId], n_layer: usize, slot_bytes: usize) -> Self {
        let ram_slots: Vec<usize> = blocks.iter().map(|&id| pool.ram_slot_of(id).expect("a pinned cache block left RAM")).collect();
        #[cfg(test)]
        let block_ids = blocks.to_vec();
        let tokens_per_block = pool.config().tokens_per_block;
        let (_, pieces) = pool.superblock_shape();
        assert!(
            pieces == n_layer && pool.config().block_bytes == tokens_per_block * n_layer * slot_bytes,
            "the cache pool's blocks are not {n_layer} pieces of {tokens_per_block} slots of {slot_bytes} bytes"
        );
        let row_stride = match pool.row_shape() {
            (_, 0) => slot_bytes,
            (rows, pad) => {
                assert_eq!(rows, tokens_per_block, "the cache pool's rows are not one position each");
                slot_bytes + pad
            }
        };
        let mut layer_stride = 0;
        let bases = ram_slots
            .iter()
            .map(|&slot| {
                let (ptr, stride) = pool.ram_slot_ptr(slot);
                layer_stride = stride;
                ptr
            })
            .collect();
        let block_shift = tokens_per_block.is_power_of_two().then(|| tokens_per_block.trailing_zeros());
        Self {
            tokens_per_block,
            block_shift,
            _pool: std::marker::PhantomData,
            ram_slots,
            bases,
            layer_stride,
            row_stride,
            n_layer,
            slot_bytes,
            #[cfg(test)]
            block_ids,
        }
    }

    /// The block of position `pos` and its place in that block.
    #[inline]
    fn block_of(&self, pos: usize) -> (usize, usize) {
        match self.block_shift {
            Some(shift) => (pos >> shift, pos & (self.tokens_per_block - 1)),
            None => (pos / self.tokens_per_block, pos % self.tokens_per_block),
        }
    }

    /// The block and the byte range of a slot in the block's canonical bytes (the pool's
    /// `block_bytes`; the reference for `slot_ptr`).
    #[cfg(test)]
    fn place(&self, layer: usize, pos: usize) -> (BlockId, std::ops::Range<usize>) {
        let (block, in_block) = self.block_of(pos);
        let start = (layer * self.tokens_per_block + in_block) * self.slot_bytes;
        (self.block_ids[block], start..start + self.slot_bytes)
    }

    /// Where a slot's bytes start: in its block's piece for `layer` (`new` checked the pool's
    /// shape, `block_of` keeps the place below `tokens_per_block`, and the layer is checked here).
    #[inline]
    fn slot_ptr(&self, layer: usize, pos: usize) -> *mut u8 {
        assert!(layer < self.n_layer, "a cache layer out of range");
        let (block, in_block) = self.block_of(pos);
        // SAFETY: piece `layer` of the block, `tokens_per_block` slots long (see above).
        unsafe { self.bases[block].add(layer * self.layer_stride + in_block * self.row_stride) }
    }
}

impl KvStore for PoolKv<'_> {
    #[inline]
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        // SAFETY: in bounds (`slot_ptr`); the bytes live as long as the borrow of the pool, and
        // no `&mut` to them exists while `&self` is held.
        unsafe { std::slice::from_raw_parts(self.slot_ptr(layer, pos), self.slot_bytes) }
    }
    #[inline]
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        // SAFETY: as in `slot`, and `&mut self` makes this the only access.
        unsafe { std::slice::from_raw_parts_mut(self.slot_ptr(layer, pos), self.slot_bytes) }
    }
    /// The rest of the position's block, `row_stride` apart.
    #[inline]
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let (_, in_block) = self.block_of(pos);
        let count = (self.tokens_per_block - in_block).min(max).max(1);
        // SAFETY: rows `in_block .. in_block + count` of the block's piece for `layer`, which
        // holds `tokens_per_block` rows (`slot_ptr`); otherwise as in `slot`.
        let bytes = unsafe { std::slice::from_raw_parts(self.slot_ptr(layer, pos), (count - 1) * self.row_stride + self.slot_bytes) };
        Slots { bytes, stride: self.row_stride, count }
    }
}

/// Where the chain's next block goes in the pool: after its last block, or at a superblock's
/// start for its first.
fn next_place(chain: &Chain) -> Place {
    chain.blocks.last().map_or(Place::ChainStart, |&id| Place::After(id))
}

/// The default system prompt a ChatML template carries, if it spells one out.
fn template_system(template: &str) -> Option<String> {
    // The line break after "system" is written either escaped (`\n`) or as a real one.
    let after = ["<|im_start|>system\\n", "<|im_start|>system\n"].iter().find_map(|m| template.split(m).nth(1))?;
    let text = after.split("<|im_end|>").next()?;
    // A literal prompt has no template syntax in it; anything else is a variable, not a default.
    (!text.is_empty() && !text.contains(['{', '}', '\'', '"'])).then(|| text.to_string())
}

impl Llm {
    pub fn load(path: &str) -> Result<Self, String> {
        let model = Model::open(path).map_err(|e| format!("cannot load {path}: {e}"))?;
        let tok = Tokenizer::from_gguf(&model.header).map_err(|e| format!("cannot load {path}: {e}"))?;
        if tok.vocab_size() != model.cfg.n_vocab {
            return Err(format!("{path}: the tokenizer has {} tokens, the model {}", tok.vocab_size(), model.cfg.n_vocab));
        }
        let mut stop: Vec<TokenId> = tok.eos.into_iter().collect();
        for marker in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"] {
            if let Some(id) = tok.id_of(marker) {
                if !stop.contains(&id) {
                    stop.push(id);
                }
            }
        }
        let has = |m: &str| tok.id_of(m).is_some();
        let template = tok.chat_template.as_deref().unwrap_or("");
        let format = if has("<|start_header_id|>") && has("<|end_header_id|>") && has("<|eot_id|>") {
            ChatFormat::Llama3
        } else if has("<|im_start|>") && has("<|im_end|>") {
            ChatFormat::ChatMl { no_think: has("<think>") && template.contains("enable_thinking") }
        } else {
            ChatFormat::Plain
        };
        let default_system = tok.chat_template.as_deref().and_then(template_system);
        let mut engine = Engine::new(&model);
        // AIRT_PROFILE=1: time every phase of every pass (the engine's profiler; off, it costs nothing).
        if std::env::var("AIRT_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0") {
            engine.profile = Some(PhaseTimes::default());
        }
        // AIRT_DRAFT: tokens drafted at most per pass (0: drafting off).
        let draft_max = match std::env::var("AIRT_DRAFT") {
            Ok(v) if !v.is_empty() => v.parse().unwrap_or_else(|_| {
                eprintln!("airtd: AIRT_DRAFT={v} is not a number; drafting {DRAFT_TOKENS} tokens at most");
                DRAFT_TOKENS
            }),
            _ => DRAFT_TOKENS,
        };
        Ok(Self { model, tok, engine, stop, format, default_system, table: None, sim: None, sim_seconds: 0.0, evict_to_place: false, scores: Scores::default(), held: HashSet::new(), draft_max, draft_stats: (0, 0, 0), #[cfg(test)] passes: Vec::new() })
    }

    /// Whether every pass is timed (`AIRT_PROFILE`).
    pub fn profiling(&self) -> bool {
        self.engine.profile.is_some()
    }

    /// Profiled passes as "tokens=N phase=ms ..." (milliseconds in each phase, summed over the
    /// passes; tokens counts each token of a batch).
    pub fn profile_line(p: &PhaseTimes) -> String {
        let phases: Vec<String> = PHASE_NAMES.iter().zip(p.time).map(|(n, t)| format!("{}={:.3}", n.replace([' ', ','], "_").replace("__", "_"), t.as_secs_f64() * 1e3)).collect();
        format!("tokens={} {}", p.tokens, phases.join(" "))
    }

    /// Bytes of one cache block holding `tokens_per_block` tokens.
    pub fn block_bytes(&self, tokens_per_block: usize) -> usize {
        tokens_per_block * self.model.kv_bytes_per_token()
    }

    pub fn is_stop(&self, id: TokenId) -> bool {
        self.stop.contains(&id)
    }

    /// A matcher that keeps the reply a JSON value `schema` accepts.
    pub fn json_matcher(&mut self, schema: &str) -> Result<GrammarMatcher, String> {
        let schema = Json::parse(schema).map_err(|e| format!("the JSON schema does not parse: {e}"))?;
        let grammar = airt_engine::grammar::json_schema_grammar(&schema).map_err(|e| e.to_string())?;
        let tok = &self.tok;
        let table = self
            .table
            .get_or_insert_with(|| {
                let bytes: Vec<Vec<u8>> = (0..tok.vocab_size() as u32)
                    .map(|id| {
                        let mut b = Vec::new();
                        if !tok.is_control(id) {
                            tok.token_bytes(id, &mut b);
                        }
                        b
                    })
                    .collect();
                Arc::new(TokenTable::new(&bytes))
            })
            .clone();
        GrammarMatcher::new(&grammar, table, &self.stop).map_err(|e| e.to_string())
    }

    pub fn format(&self) -> ChatFormat {
        self.format
    }

    /// Turns after `chain` (the last one the user's) as the template's pieces: the template's
    /// own markers, and text (the template's words, the system prompt, the messages), after
    /// closing the previous turn if the reply was cut short.
    pub fn turns_pieces<'a>(&'a self, chain: &Chain, system: Option<&'a str>, turns: &[Turn<'a>]) -> Vec<Piece<'a>> {
        let first = chain.tokens.is_empty();
        let cut_short = chain.tokens.last().is_some_and(|&t| !self.is_stop(t));
        turn_pieces(self.format, system.or(self.default_system.as_deref()), first, cut_short, turns)
    }

    /// The text a user message becomes for the model (its pieces joined).
    #[cfg(test)]
    pub fn chat_text(&self, chain: &Chain, system: Option<&str>, user: &str) -> String {
        pieces_text(&self.turns_pieces(chain, system, &[Turn { role: Role::User, text: user }]))
    }

    /// A user message's tokens: only the template's own markers become control tokens; the
    /// system prompt and the user's text are tokenized as plain text, so marker text in them
    /// stays text. Adjacent text is tokenized together, which gives the same tokens as
    /// tokenizing the whole turn with markers on whenever the text holds no marker.
    pub fn encode_chat(&self, chain: &Chain, system: Option<&str>, user: &str) -> Vec<TokenId> {
        self.encode_turns(chain, system, &[Turn { role: Role::User, text: user }])
    }

    /// A conversation's tokens, made as `encode_chat` makes one message's: the text of every
    /// turn (the assistant's too) stays text.
    pub fn encode_turns(&self, chain: &Chain, system: Option<&str>, turns: &[Turn]) -> Vec<TokenId> {
        let mut out = Vec::new();
        let mut text = String::new();
        for piece in self.turns_pieces(chain, system, turns) {
            match piece {
                Piece::Marker(m) if self.is_marker(m) => {
                    out.extend(self.tok.encode(&text, false));
                    text.clear();
                    out.extend(self.tok.encode(m, true));
                }
                // A template marker this vocabulary lacks is ordinary text.
                Piece::Marker(s) | Piece::Text(s) => text.push_str(s),
            }
        }
        out.extend(self.tok.encode(&text, false));
        out
    }

    /// Whether `m` is a marker of this tokenizer (it tokenizes differently with markers on).
    fn is_marker(&self, m: &str) -> bool {
        self.tok.encode(m, true) != self.tok.encode(m, false)
    }

    /// Before a turn that adds `adding` tokens to `chain`: whether its new blocks will need more
    /// slots than the pool has free (see `evict_to_place`).
    #[cfg(test)]
    pub fn plan(&mut self, kv: &PagedKvPool, chain: &Chain, adding: usize) {
        self.evict_to_place = Self::plan_evict(kv, chain, adding);
    }

    /// `plan`'s answer, for a request that keeps it itself (`Extend::plan`, `Gen::advance`).
    pub fn plan_evict(kv: &PagedKvPool, chain: &Chain, adding: usize) -> bool {
        let tpb = kv.config().tokens_per_block;
        let new_blocks = (chain.tokens.len() + adding).div_ceil(tpb).saturating_sub(chain.blocks.len());
        new_blocks > kv.free_slots()
    }

    /// Bring every block of `chain` into RAM and keep it there until `unpin`. A block paged back
    /// in goes after the chain's block before it, so a reloaded chain stays contiguous (evicting
    /// to keep it so when more of its blocks are out than slots are free).
    pub fn pin(kv: &mut PagedKvPool, chain: &Chain) -> Result<(), String> {
        let out = chain.blocks.iter().filter(|&&id| kv.ram_slot_of(id).is_none()).count();
        let evict = out > kv.free_slots();
        let mut place = Place::ChainStart;
        for &id in &chain.blocks {
            kv.ensure_in_ram_at(id, place, evict).map_err(|e| e.to_string())?;
            kv.set_pinned(id, true);
            place = Place::After(id);
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn unpin(kv: &mut PagedKvPool, chain: &Chain) {
        Self::unpin_except(kv, chain, &HashSet::new());
    }

    /// `unpin`, but for the blocks in `held` (other running requests' pinned blocks: a block's
    /// pin is one flag, so a block that chains share stays pinned while one of them runs).
    pub fn unpin_except(kv: &mut PagedKvPool, chain: &Chain, held: &HashSet<BlockId>) {
        for &id in chain.blocks.iter().filter(|id| !held.contains(id)) {
            kv.set_pinned(id, false);
        }
    }

    /// Run one pass of several requests' tokens together (`Engine::forward_multi`): each part's
    /// tokens on its own chain, whose blocks must hold its positions (pinned, the ones it writes
    /// its own). Each part's scores, if it asked for any, go to its `scores`, as running it alone
    /// would leave them. Every forward pass of the daemon runs here.
    ///
    /// The simulated device counts the pass once (`device::multi_pass_seconds`: the weights are
    /// read once for every part's tokens, each part's attention is its own), in `sim_seconds`,
    /// and the whole pass's time in each part's `sim_seconds`: the time that part waited on the
    /// device. With `AIRT_PROFILE`, each part with a `profile` gets the pass's times and work
    /// added, and its own tokens counted.
    pub fn run_pass(&mut self, kv: &mut PagedKvPool, parts: &mut [PassPart]) -> Result<(), String> {
        let (n_layer, slot_bytes, v) = (self.model.cfg.n_layer, self.model.kv.slot_bytes(), self.model.cfg.n_vocab);
        {
            let chains: Vec<&[BlockId]> = parts.iter().map(|p| &p.chain.blocks[..]).collect();
            let mut views = PoolKv::views(kv, &chains, n_layer, slot_bytes);
            let mut steps: Vec<SeqStep> = views
                .iter_mut()
                .zip(parts.iter())
                .map(|(view, p)| SeqStep { kv: view as &mut dyn KvStore, tokens: &p.need.tokens, pos: p.need.pos, want: p.need.want })
                .collect();
            self.engine.forward_multi(&self.model, &mut steps).map_err(|e| e.to_string())?;
        }
        if let [only] = parts {
            // One part: its rows are the whole buffer, handed over rather than copied.
            if only.need.want.rows(only.need.tokens.len()) > 0 {
                std::mem::swap(&mut self.engine.logits_all, &mut only.scores.rows);
                only.scores.row = 0;
            }
        } else {
            let mut row = 0;
            for p in parts.iter_mut() {
                let rows = p.need.want.rows(p.need.tokens.len());
                if rows > 0 {
                    p.scores.rows.clear();
                    p.scores.rows.extend_from_slice(&self.engine.logits_all[row * v..(row + rows) * v]);
                    p.scores.row = 0;
                }
                row += rows;
            }
        }
        if self.sim.is_some() {
            self.count_sim(parts);
        }
        if parts.iter().any(|p| p.profile.is_some()) {
            if let Some(t) = take_times(&mut self.engine.profile) {
                for p in parts.iter_mut() {
                    if let Some(acc) = p.profile.as_deref_mut() {
                        add_times(acc, &t, p.need.tokens.len());
                    }
                }
            }
        }
        #[cfg(test)]
        self.passes.extend(parts.iter().map(|p| (p.need.pos, p.need.tokens.len(), p.need.want)));
        Ok(())
    }

    /// Add one pass's time on the simulated device (out of line: kept off the pass's own code).
    #[inline(never)]
    fn count_sim(&mut self, parts: &mut [PassPart]) {
        if let Some(sim) = &self.sim {
            let shape: Vec<(usize, usize, Logits)> = parts.iter().map(|p| (p.need.pos, p.need.tokens.len(), p.need.want)).collect();
            let secs = multi_pass_seconds(&self.model, &sim.dev, sim.threads, &shape);
            self.sim_seconds += secs;
            for p in parts.iter_mut() {
                *p.sim_seconds += secs;
            }
        }
    }

    /// One pass of one chain (the serial calls: `extend`, `generate`, `refresh_logits`), its
    /// scores into `self.scores`.
    #[cfg(test)]
    fn run_alone(&mut self, kv: &mut PagedKvPool, chain: &Chain, need: &PassNeed) -> Result<(), String> {
        let mut scores = std::mem::take(&mut self.scores);
        let mut sim = 0.0;
        let result = self.run_pass(kv, &mut [PassPart { chain, need, scores: &mut scores, sim_seconds: &mut sim, profile: None }]);
        self.scores = scores;
        result
    }

    /// Append `new` to a pinned chain. Whole blocks that another session already
    /// computed are shared; every other token runs through the model. With
    /// `want_logits` the scores for the token after the last one are left for `generate`
    /// (so the block holding that last token is always computed).
    #[cfg(test)]
    pub fn extend(&mut self, kv: &mut PagedKvPool, chain: &mut Chain, new: &[TokenId], want_logits: bool) -> Result<Grow, String> {
        self.extend_until(kv, chain, new, want_logits, &mut || false)
    }

    /// `extend`, asking `cancelled` before each batch of the pass (`PASS_TOKENS` at most):
    /// true stops it with `PROMPT_CANCELLED`. The chain is then consistent up to the tokens
    /// computed so far. The batches are the same as `extend`'s, so the numbers are too (and
    /// the engine's numbers do not depend on the batches anyway).
    #[cfg(test)]
    pub fn extend_until(&mut self, kv: &mut PagedKvPool, chain: &mut Chain, new: &[TokenId], want_logits: bool, cancelled: &mut dyn FnMut() -> bool) -> Result<Grow, String> {
        let mut ext = Extend::new(new.to_vec(), want_logits);
        let evict = self.evict_to_place;
        while let Some(need) = ext.plan(self, kv, chain, evict, cancelled)? {
            self.run_alone(kv, chain, &need)?;
            ext.done(kv, chain)?;
        }
        Ok(ext.grow())
    }

    /// Register the chain's block that ends at token `end` (a multiple of the block size,
    /// at most the chain's length) under its prefix hash, chaining `rolling_hash`.
    fn register_block(kv: &mut PagedKvPool, chain: &mut Chain, end: usize) -> Result<(), String> {
        let tpb = kv.config().tokens_per_block;
        let before = chain.rolling_hash;
        let hash = PagedKvPool::hash_prefix(before, &chain.tokens[end - tpb..end]);
        chain.rolling_hash = hash;
        let b = end / tpb;
        let parent = b.checked_sub(2).map(|i| chain.blocks[i]);
        // Only after the block the index has for the prefix before it: a lookup follows one
        // chain, so two chains that made the same blocks at once (requests running together)
        // must not each register some of them.
        let follows = parent.is_none_or(|p| kv.block_meta(p).is_some_and(|m| m.prefix_hash == Some(before)));
        if follows && !kv.has_prefix(hash) {
            kv.register_prefix(chain.blocks[b - 1], hash, parent, &chain.tokens[end - tpb..end]).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Append `token`, whose keys and values a drafted pass already wrote at its position.
    fn commit(kv: &mut PagedKvPool, chain: &mut Chain, token: TokenId) -> Result<(), String> {
        chain.tokens.push(token);
        let n = chain.tokens.len();
        if n.is_multiple_of(kv.config().tokens_per_block) {
            Self::register_block(kv, chain, n)?;
        }
        Ok(())
    }

    /// Give back the blocks past the chain's tokens: ones a drafted pass took for drafted
    /// tokens that the model did not keep (no prefix hash was registered for them).
    pub fn trim_blocks(kv: &mut PagedKvPool, chain: &mut Chain) {
        let need = chain.tokens.len().div_ceil(kv.config().tokens_per_block);
        while chain.blocks.len() > need {
            let id = chain.blocks.pop().expect("more blocks than needed");
            kv.set_pinned(id, false);
            kv.release_block(id);
        }
    }

    /// Make block `index` of the chain private to it (copying it if it is shared).
    /// The block it leaves stays pinned if it is in `held` (see `unpin_except`).
    fn own_block(kv: &mut PagedKvPool, chain: &mut Chain, index: usize, held: &HashSet<BlockId>) -> Result<(), String> {
        let old = chain.blocks[index];
        // Already private and in RAM (the usual case for each generated token): nothing to do.
        if kv.block_meta(old).is_some_and(|m| m.ref_count == 1 && matches!(m.tier, BlockTier::Ram(_))) {
            return Ok(());
        }
        let before = index.checked_sub(1).map(|i| chain.blocks[i]);
        let new = kv.ensure_writable_after(old, before).map_err(|e| e.to_string())?;
        if new != old {
            if !held.contains(&old) {
                kv.set_pinned(old, false);
            }
            kv.set_pinned(new, true);
            chain.blocks[index] = new;
        }
        Ok(())
    }

    /// Before the pass that computes the scores for the token after the chain's last one
    /// (needed when a session whose tokens were all appended without them is asked to
    /// generate): the pass, which rewrites the last token's keys and values with the same numbers.
    pub fn refresh_pass(kv: &mut PagedKvPool, chain: &mut Chain, held: &HashSet<BlockId>) -> Result<PassNeed, String> {
        let Some(&last) = chain.tokens.last() else {
            return Err("the session has no tokens to continue from".into());
        };
        let pos = chain.tokens.len() - 1;
        Self::own_block(kv, chain, pos / kv.config().tokens_per_block, held)?;
        Ok(PassNeed { tokens: vec![last], pos, want: Logits::Last })
    }

    /// Generate up to `max_tokens` after the chain (whose next-token scores must be
    /// current: left by `extend`), appending them to it. `on_text` gets each piece of text as it
    /// is ready and returns whether anyone still wants more: false ends generation
    /// ("cancelled"). Returns the tokens, the text, and why it stopped. (`Gen` step by step,
    /// each pass run alone.)
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub fn generate(
        &mut self,
        kv: &mut PagedKvPool,
        chain: &mut Chain,
        max_tokens: usize,
        sampler: &mut Sampler,
        stops: &[&str],
        mut grammar: Option<&mut GrammarMatcher>,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(Vec<TokenId>, String, &'static str), String> {
        let mut gen = Gen::new(self, max_tokens, grammar.is_some());
        let evict = self.evict_to_place;
        let mut scores = std::mem::take(&mut self.scores);
        let result = loop {
            let step = gen.advance(self, kv, chain, &mut scores, sampler, grammar.as_deref_mut(), stops, evict, on_text);
            match step {
                Ok(GenStep::Pass(need)) => {
                    let mut sim = 0.0;
                    let ran = self.run_pass(kv, &mut [PassPart { chain, need: &need, scores: &mut scores, sim_seconds: &mut sim, profile: None }]);
                    if let Err(e) = ran.and_then(|()| gen.after_pass(self, kv, chain)) {
                        break Err(e);
                    }
                }
                Ok(GenStep::Done(stop)) => break Ok(stop),
                Err(e) => break Err(e),
            }
        };
        self.scores = scores;
        // Drafted tokens past the end (a stop or an error in a drafted run) give their blocks back.
        Self::trim_blocks(kv, chain);
        result.map(|stop| {
            let (out, text) = gen.into_reply();
            (out, text, stop)
        })
    }

    /// The tokens drafted after the chain and `next` (prompt lookup, `DRAFT_MIN_MATCH` tokens
    /// matching at least), at most `draft_max`,
    /// `left` (the tokens this draft may have) and what fits in the context
    /// and in one pass's attention scores (`PASS_SCORE_BYTES`, as for a prompt).
    fn draft_after(&self, chain: &mut Chain, next: TokenId, left: usize, n_ctx: usize, n_head: usize) -> Vec<TokenId> {
        let pos = chain.tokens.len();
        let mut cap = self.draft_max.min(left).min(n_ctx.saturating_sub(pos + 1));
        while cap > 0 && (cap + 1) * n_head * (pos + cap + 1) * 4 > PASS_SCORE_BYTES {
            cap /= 2;
        }
        if cap == 0 {
            return Vec::new();
        }
        chain.tokens.push(next);
        let draft = airt_engine::draft::lookup_match(&chain.tokens, cap, DRAFT_MIN_MATCH, 8, 16_384).0;
        chain.tokens.pop();
        draft
    }

    /// The cache bytes of the chain's tokens, layer by layer (for the tests).
    #[cfg(test)]
    pub(crate) fn cache_bytes(&self, kv: &mut PagedKvPool, chain: &Chain) -> Vec<u8> {
        let (n_layer, slot_bytes) = (self.model.cfg.n_layer, self.model.kv.slot_bytes());
        let store = PoolKv::new(kv, &chain.blocks, n_layer, slot_bytes);
        let mut out = Vec::new();
        for layer in 0..n_layer {
            for pos in 0..chain.tokens.len() {
                out.extend_from_slice(store.slot(layer, pos));
            }
        }
        out
    }
}

/// A forward pass one request needs: its tokens at positions `pos ..` of its chain, and the
/// scores wanted after them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassNeed {
    pub tokens: Vec<TokenId>,
    pub pos: usize,
    pub want: Logits,
}

/// The scores a request's last pass left it: rows of `n_vocab`, and the row of the token it
/// samples from next (after a drafted pass, the row after the last drafted token kept).
#[derive(Default)]
pub struct Scores {
    pub rows: Vec<f32>,
    pub row: usize,
}

impl Scores {
    pub fn current(&self, n_vocab: usize) -> &[f32] {
        &self.rows[self.row * n_vocab..(self.row + 1) * n_vocab]
    }
}

/// One request's part of a pass (`Llm::run_pass`).
pub struct PassPart<'c> {
    pub chain: &'c Chain,
    pub need: &'c PassNeed,
    pub scores: &'c mut Scores,
    /// Seconds of the passes this request took part in, on the simulated device.
    pub sim_seconds: &'c mut f64,
    /// With `AIRT_PROFILE`: the times and work of the passes this request took part in.
    pub profile: Option<&'c mut PhaseTimes>,
}

/// Add one pass's times and work (`t`) to a request's, and its own `tokens`.
fn add_times(acc: &mut PhaseTimes, t: &PhaseTimes, tokens: usize) {
    for i in 0..PHASE_NAMES.len() {
        acc.time[i] += t.time[i];
        acc.ticks[i] += t.ticks[i];
        acc.work[i] += t.work[i];
    }
    acc.tokens += tokens as u64;
}

/// Appending tokens to a chain (`Llm::extend`), a pass at a time: `plan` does the block
/// bookkeeping up to the next pass and says what it runs; after the pass ran, `done` appends
/// its tokens. A `plan` that fails changes nothing that a later call cannot go on from (a
/// block it could not get is asked for again), so a request short of RAM can wait and try
/// again.
pub struct Extend {
    new: Vec<TokenId>,
    want_logits: bool,
    /// Tokens of `new` appended so far.
    i: usize,
    grow: Grow,
    /// Whether the chain's partly filled last block is already private to it.
    tail_is_ours: bool,
    /// Tokens of the pass that `plan` planned.
    run: usize,
    checked: bool,
}

impl Extend {
    pub fn new(new: Vec<TokenId>, want_logits: bool) -> Self {
        Self { new, want_logits, i: 0, grow: Grow::default(), tail_is_ours: false, run: 0, checked: false }
    }

    pub fn grow(&self) -> Grow {
        self.grow
    }

    /// Up to the next pass (asking `cancelled` before each batch): its tokens, position and
    /// scores, or None when every token is in the chain. `evict`: see `Llm::plan`.
    pub fn plan(&mut self, llm: &Llm, kv: &mut PagedKvPool, chain: &mut Chain, evict: bool, cancelled: &mut dyn FnMut() -> bool) -> Result<Option<PassNeed>, String> {
        let tpb = kv.config().tokens_per_block;
        let (n_ctx, n_vocab, n_head) = (llm.model.cfg.n_ctx, llm.model.cfg.n_vocab, llm.model.cfg.n_head);
        let new = &self.new;
        if !self.checked {
            if let Some(bad) = new.iter().find(|t| **t as usize >= n_vocab) {
                return Err(format!("token {bad} is outside the model's vocabulary of {n_vocab}"));
            }
            self.checked = true;
        }
        let want_logits = self.want_logits;
        while self.i < new.len() {
            let i = self.i;
            if cancelled() {
                return Err(PROMPT_CANCELLED.to_string());
            }
            let pos = chain.tokens.len();
            if pos >= n_ctx {
                return Err(format!("the session is full ({n_ctx} tokens, the model's context length)"));
            }
            if pos.is_multiple_of(tpb) {
                let left = new.len() - i;
                if left >= tpb && !(want_logits && left == tpb) {
                    let hash = PagedKvPool::hash_prefix(chain.rolling_hash, &new[i..i + tpb]);
                    if let Some(id) = kv.lookup_or_reuse_prefix(hash, chain.blocks.last().copied(), &new[i..i + tpb]) {
                        if let Err(e) = kv.ensure_in_ram_at(id, next_place(chain), evict) {
                            // The lookup took a reference for the chain, which does not get the block.
                            kv.release_block(id);
                            return Err(e.to_string());
                        }
                        kv.set_pinned(id, true);
                        chain.blocks.push(id);
                        chain.tokens.extend_from_slice(&new[i..i + tpb]);
                        chain.rolling_hash = hash;
                        self.grow.reused += tpb;
                        self.i += tpb;
                        continue;
                    }
                }
                // After the chain's last block, so its positions stay contiguous in the pool.
                let id = kv.alloc_block_at(next_place(chain), evict, None).map_err(|e| e.to_string())?;
                kv.set_pinned(id, true);
                chain.blocks.push(id);
                self.tail_is_ours = true;
            } else if !self.tail_is_ours {
                Llm::own_block(kv, chain, chain.blocks.len() - 1, &llm.held)?;
                self.tail_is_ours = true;
            }
            // The tokens up to the end of this block, in one batch...
            let mut run = (tpb - pos % tpb).min(new.len() - i).min(n_ctx - pos);
            // ...with the blocks after it that would be computed anyway, up to `PASS_TOKENS`.
            let mut hash = chain.rolling_hash;
            while (pos + run).is_multiple_of(tpb) && i + run < new.len() && pos + run < n_ctx {
                let left = new.len() - (i + run);
                let more = tpb.min(left).min(n_ctx - (pos + run));
                if run + more > PASS_TOKENS || (run + more) * n_head * (pos + run + more) * 4 > PASS_SCORE_BYTES {
                    break;
                }
                // The hash of the block that the pass fills last so far: its tokens from
                // before the pass (the chain ends at `pos`), then from `new`.
                let block = pos + run - tpb;
                let tokens: Vec<TokenId> = chain.tokens[block.min(pos)..].iter().chain(&new[i + block.saturating_sub(pos)..i + run]).copied().collect();
                hash = PagedKvPool::hash_prefix(hash, &tokens);
                // A block that the next turn of the loop could take from another session
                // ends the pass (see the reuse above; no registered hash: no reuse).
                if left >= tpb && !(want_logits && left == tpb) && kv.has_prefix(PagedKvPool::hash_prefix(hash, &new[i + run..i + run + tpb])) {
                    break;
                }
                // Out of room: the pass stops here, the next turn of the loop finds out.
                let Ok(id) = kv.alloc_block_at(next_place(chain), evict, None) else { break };
                kv.set_pinned(id, true);
                chain.blocks.push(id);
                run += more;
            }
            let last = i + run == new.len();
            self.run = run;
            return Ok(Some(PassNeed { tokens: new[i..i + run].to_vec(), pos, want: if want_logits && last { Logits::Last } else { Logits::None } }));
        }
        Ok(None)
    }

    /// After the pass `plan` planned: its tokens join the chain, and each block it filled is
    /// registered under its prefix hash.
    pub fn done(&mut self, kv: &mut PagedKvPool, chain: &mut Chain) -> Result<(), String> {
        let tpb = kv.config().tokens_per_block;
        let pos = chain.tokens.len();
        chain.tokens.extend_from_slice(&self.new[self.i..self.i + self.run]);
        self.grow.computed += self.run;
        self.i += self.run;
        self.run = 0;
        let n = chain.tokens.len();
        for end in (pos / tpb + 1..=n / tpb).map(|b| b * tpb) {
            Llm::register_block(kv, chain, end)?;
            self.tail_is_ours = false;
        }
        Ok(())
    }
}

/// What `Gen::advance` asks for next.
pub enum GenStep {
    /// A pass to run, then `Gen::after_pass`.
    Pass(PassNeed),
    /// Generation ended, for this reason.
    Done(&'static str),
}

/// The pass a picked token needs.
enum Pending {
    /// The token alone, as `extend` runs it (`Extend` of one token).
    One(Extend),
    /// The token with drafted tokens after it, in one pass (`Logits::All`), appending only the
    /// token to the chain: the drafted tokens' keys and values sit past its end until the model
    /// agrees with them (`commit`) or the next pass overwrites them.
    Draft { next: TokenId, draft: Vec<TokenId> },
}

/// Generating a reply, a pass at a time (`Llm::generate`): `advance` picks tokens from the
/// current scores, streams their text and does the block bookkeeping, up to the next pass it
/// needs; after the pass ran, `after_pass` appends to the chain. The sampler, the grammar and
/// every decision are the same as one call that runs each pass as it goes.
///
/// Without a grammar, up to `draft_max` tokens are drafted from the context (prompt lookup,
/// `airt_engine::draft`) and run in one pass with the picked token. The sampler then picks
/// each next token as it would one at a time (the same scores, as the engine's numbers do
/// not depend on the batch, the same history, one call per token); a pick that equals the
/// drafted token is already computed, the first that differs is the next token and the
/// drafted tokens after it are dropped. So the tokens, text, stop, cache and the sampler's
/// state are the same as without drafting.
pub struct Gen {
    max_tokens: usize,
    /// A grammar's matcher would have to walk ahead and back over drafted tokens: no drafting.
    drafting: bool,
    out: Vec<TokenId>,
    text: String,
    emitted: usize,
    utf8: Utf8Stream,
    bytes: Vec<u8>,
    /// Drafted tokens whose keys and values the last pass wrote past the chain's end; the
    /// first `kept` of them the model agreed with.
    ahead: Vec<TokenId>,
    kept: usize,
    /// Tokens the next draft may have: down to what the last draft got right plus one when
    /// the model differed (a rejected pass costs more the more tokens it has, so prose that
    /// drafts now and then stays near one token per pass), doubling while drafts are right.
    cap: usize,
    /// The pass the last picked token needs, until it has run.
    pending: Option<Pending>,
    /// After the pending pass: generation ends, for this reason (the stop token's pass)...
    then_end: Option<&'static str>,
    /// ...which it now has: the next `advance` ends it.
    end_now: Option<&'static str>,
    ended: Option<&'static str>,
    /// This reply's drafting: batched passes, tokens drafted, drafted tokens kept.
    pub draft_stats: (usize, usize, usize),
}

impl Gen {
    pub fn new(llm: &Llm, max_tokens: usize, grammar: bool) -> Self {
        Self {
            max_tokens,
            drafting: llm.draft_max > 0 && !grammar,
            out: Vec::new(),
            text: String::new(),
            emitted: 0,
            utf8: Utf8Stream::default(),
            bytes: Vec::new(),
            ahead: Vec::new(),
            kept: 0,
            cap: llm.draft_max,
            pending: None,
            then_end: None,
            end_now: None,
            ended: None,
            draft_stats: (0, 0, 0),
        }
    }

    /// The tokens and text so far.
    pub fn into_reply(self) -> (Vec<TokenId>, String) {
        (self.out, self.text)
    }

    /// Pick tokens until one needs a pass, or generation ends; or (re)try the bookkeeping of the
    /// pass the last pick needs. `scores` are the request's current ones (the chain's next
    /// token's). An error leaves a picked token's pass pending: when the error is that RAM
    /// is short (`OUT_OF_RAM`), a later call can try it again.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        llm: &mut Llm,
        kv: &mut PagedKvPool,
        chain: &mut Chain,
        scores: &mut Scores,
        sampler: &mut Sampler,
        mut grammar: Option<&mut GrammarMatcher>,
        stops: &[&str],
        evict: bool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStep, String> {
        if self.pending.is_some() {
            return self.prepare(llm, kv, chain, evict).map(GenStep::Pass);
        }
        if let Some(stop) = self.ended {
            return Ok(GenStep::Done(stop));
        }
        if let Some(stop) = self.end_now.take() {
            return Ok(GenStep::Done(self.end(stop, on_text)));
        }
        let (n_ctx, n_vocab, n_head) = (llm.model.cfg.n_ctx, llm.model.cfg.n_vocab, llm.model.cfg.n_head);
        let stop = loop {
            if self.out.len() >= self.max_tokens {
                break "max_tokens";
            }
            if chain.tokens.len() >= n_ctx {
                break "context";
            }
            let logits = scores.current(n_vocab);
            let next = match grammar.as_deref_mut() {
                None => sampler.pick(logits, &chain.tokens, None),
                Some(m) => match m.next().map_err(|e| e.to_string())? {
                    // The value is complete and nothing may follow it.
                    None => break "grammar",
                    Some(mask) => sampler.pick(logits, &chain.tokens, Some(mask)),
                },
            };
            // Already computed: the drafted token at this position, which the model agrees with.
            let computed = self.ahead.get(self.kept) == Some(&next);
            if computed {
                self.kept += 1;
                llm.draft_stats.2 += 1;
                self.draft_stats.2 += 1;
                if self.kept == self.ahead.len() {
                    self.cap = (self.cap * 2).min(llm.draft_max);
                }
            } else if self.kept < self.ahead.len() {
                // The model differs: the rest of the draft goes, with any block it alone took.
                self.cap = self.kept + 1;
                self.ahead.clear();
                self.kept = 0;
                Llm::trim_blocks(kv, chain);
            }
            if let Some(m) = grammar.as_deref_mut() {
                m.accept(next).map_err(|e| e.to_string())?;
            }
            if llm.is_stop(next) {
                if let Some(step) = self.append(llm, kv, chain, next, computed, "eos", evict)? {
                    return Ok(step);
                }
                break "eos";
            }
            self.out.push(next);
            self.bytes.clear();
            // Markers the model emits (a stray `<|im_start|>`) count as tokens but are not text.
            if !llm.tok.is_control(next) {
                llm.tok.token_bytes(next, &mut self.bytes);
            }
            let piece = self.utf8.push(&self.bytes);
            self.text.push_str(&piece);
            // Give out what cannot be the start of a stop string; end at one.
            let (stop_at, safe) = stop_scan(&self.text, self.emitted, stops);
            let mut listening = true;
            if safe > self.emitted {
                listening = on_text(&self.text[self.emitted..safe]);
                self.emitted = safe;
            }
            if let Some(at) = stop_at {
                self.text.truncate(at);
                if let Some(step) = self.append(llm, kv, chain, next, computed, "stop", evict)? {
                    return Ok(step);
                }
                break "stop";
            }
            if !listening {
                // Keep the token (its text went out) without computing what would follow it.
                if let Some(step) = self.append(llm, kv, chain, next, computed, "cancelled", evict)? {
                    return Ok(step);
                }
                break "cancelled";
            }
            let more = self.out.len() < self.max_tokens && chain.tokens.len() + 1 < n_ctx;
            if computed {
                Llm::commit(kv, chain, next)?;
                if more {
                    // The scores after it, from the drafted pass.
                    scores.row = self.kept;
                }
                continue;
            }
            let draft = if self.drafting && more { llm.draft_after(chain, next, self.cap.min(self.max_tokens - self.out.len()), n_ctx, n_head) } else { Vec::new() };
            if draft.is_empty() {
                self.pending = Some(Pending::One(Extend::new(vec![next], more)));
            } else {
                self.pending = Some(Pending::Draft { next, draft });
            }
            return self.prepare(llm, kv, chain, evict).map(GenStep::Pass);
        };
        Ok(GenStep::Done(self.end(stop, on_text)))
    }

    /// The end of generation: the rest of the text (but at a stop string), given out unless
    /// the client left.
    fn end(&mut self, stop: &'static str, on_text: &mut dyn FnMut(&str) -> bool) -> &'static str {
        if stop != "stop" {
            self.text.push_str(&self.utf8.finish());
            if self.text.len() > self.emitted && stop != "cancelled" {
                on_text(&self.text[self.emitted..]);
            }
        }
        self.ended = Some(stop);
        stop
    }

    /// Append a picked token whose scores after it are not wanted, then end for `stop`: run
    /// it (Some: the pass), unless a drafted pass already did (None: ended now).
    #[allow(clippy::too_many_arguments)]
    fn append(&mut self, llm: &mut Llm, kv: &mut PagedKvPool, chain: &mut Chain, next: TokenId, computed: bool, stop: &'static str, evict: bool) -> Result<Option<GenStep>, String> {
        if computed {
            Llm::commit(kv, chain, next)?;
            return Ok(None);
        }
        self.pending = Some(Pending::One(Extend::new(vec![next], false)));
        self.then_end = Some(stop);
        self.prepare(llm, kv, chain, evict).map(|need| Some(GenStep::Pass(need)))
    }

    /// The bookkeeping of the pending pass: the blocks it writes, then what it runs.
    fn prepare(&mut self, llm: &mut Llm, kv: &mut PagedKvPool, chain: &mut Chain, evict: bool) -> Result<PassNeed, String> {
        match self.pending.as_mut().expect("a pending pass") {
            Pending::One(ext) => ext.plan(llm, kv, chain, evict, &mut || false)?.ok_or_else(|| "internal error: a token without a pass".to_string()),
            Pending::Draft { next, draft } => {
                let tpb = kv.config().tokens_per_block;
                let pos = chain.tokens.len();
                debug_assert_eq!(chain.blocks.len(), pos.div_ceil(tpb));
                // `next`'s own block, as `extend` would get it.
                if pos.is_multiple_of(tpb) {
                    let id = kv.alloc_block_at(next_place(chain), evict, None).map_err(|e| e.to_string())?;
                    kv.set_pinned(id, true);
                    chain.blocks.push(id);
                } else {
                    Llm::own_block(kv, chain, chain.blocks.len() - 1, &llm.held)?;
                }
                // Blocks for the drafted tokens: only free ones, never evicting for a guess (and none when
                // the turn is short of room, so `extend` places its blocks as it would have).
                while chain.blocks.len() * tpb < pos + 1 + draft.len() {
                    let room = !evict && kv.free_slots() > 0;
                    match room.then(|| kv.alloc_block_at(next_place(chain), false, None)) {
                        Some(Ok(id)) => {
                            kv.set_pinned(id, true);
                            chain.blocks.push(id);
                        }
                        _ => {
                            draft.truncate(chain.blocks.len() * tpb - pos - 1);
                            break;
                        }
                    }
                }
                let mut tokens = Vec::with_capacity(1 + draft.len());
                tokens.push(*next);
                tokens.extend_from_slice(draft);
                let want = if draft.is_empty() { Logits::Last } else { Logits::All };
                Ok(PassNeed { tokens, pos, want })
            }
        }
    }

    /// After the pending pass ran: its token joins the chain.
    pub fn after_pass(&mut self, llm: &mut Llm, kv: &mut PagedKvPool, chain: &mut Chain) -> Result<(), String> {
        match self.pending.take().expect("a pending pass") {
            Pending::One(mut ext) => ext.done(kv, chain)?,
            Pending::Draft { next, draft } => {
                Llm::commit(kv, chain, next)?;
                if !draft.is_empty() {
                    llm.draft_stats.0 += 1;
                    llm.draft_stats.1 += draft.len();
                    self.draft_stats.0 += 1;
                    self.draft_stats.1 += draft.len();
                }
                self.ahead = draft;
                self.kept = 0;
            }
        }
        self.end_now = self.then_end.take();
        Ok(())
    }
}

/// The error a pool gives when every RAM block is pinned (`KvError::OutOfRam`): a request that
/// gets it while others hold blocks can wait for them.
pub fn out_of_ram() -> String {
    airt_kv::KvError::OutOfRam.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slots_place_is_the_same_by_shift_or_by_division_and_reads_match_the_pool() {
        use airt_kv::KvConfig;
        let cases = [16usize, 12, 1, 8, 5].into_iter().flat_map(|t| [(t, false, 1, 0), (t, true, 1, 0), (t, false, 4, 0), (t, true, 3, 0), (t, false, 4, 128), (t, true, 3, 24), (t, false, 1, 8)]);
        for (tpb, colour, run, pad) in cases {
            let swap = std::env::temp_dir().join(format!("airtd-place-{tpb}-{colour}-{run}-{pad}-{}", std::process::id()));
            let mut pool = PagedKvPool::new(KvConfig { tokens_per_block: tpb, block_bytes: tpb * 3 * 8, max_ram_blocks: 8, swap_path: swap }).unwrap();
            pool.set_superblocks(3, run);
            pool.set_colouring(colour);
            pool.set_row_pad(tpb, pad);
            // A chain of five blocks, each after the last (consecutive slots within a superblock).
            let mut blocks: Vec<BlockId> = vec![pool.alloc_block(None).unwrap()];
            for _ in 1..5 {
                let after = blocks.last().copied();
                blocks.push(pool.alloc_block_after(after, None).unwrap());
            }
            // Every byte of every block different, so a read from the wrong place shows.
            for (b, &id) in blocks.iter().enumerate() {
                let bytes: Vec<u8> = (0..tpb * 3 * 8).map(|i| (b * 131 + i * 7) as u8).collect();
                pool.write_block(id, &bytes).unwrap();
            }
            // The pool's bytes of each block, read before the store borrows the pool.
            let canonical: std::collections::HashMap<BlockId, Vec<u8>> = blocks.iter().map(|&id| (id, pool.block_bytes(id).unwrap())).collect();
            let mut kv = PoolKv::new(&mut pool, &blocks, 3, 8);
            assert_eq!(kv.block_shift.is_some(), tpb.is_power_of_two());
            for pos in 0..5 * tpb {
                for layer in 0..3 {
                    let (id, range) = kv.place(layer, pos);
                    let want = canonical[&id][range.clone()].to_vec();
                    assert_eq!(kv.slot(layer, pos), &want[..], "tpb {tpb} run {run} pad {pad} pos {pos} layer {layer}");
                    assert_eq!(kv.slot_mut(layer, pos), &want[..], "tpb {tpb} run {run} pad {pad} pos {pos} layer {layer}");
                }
            }
            // A run of slots reads the same bytes as the slots one by one, and stops at the
            // block's end or at `max`.
            for pos in 0..5 * tpb {
                for layer in 0..3 {
                    for max in [1, 3, 5 * tpb - pos] {
                        let s = kv.slots(layer, pos, max);
                        assert_eq!(s.count, (tpb - pos % tpb).min(max), "tpb {tpb} pos {pos} max {max}");
                        for i in 0..s.count {
                            assert_eq!(&s.bytes[i * s.stride..i * s.stride + 8], kv.slot(layer, pos + i), "tpb {tpb} run {run} pad {pad} pos {pos} layer {layer}");
                        }
                    }
                }
            }
            // No two (layer, position) pairs share bytes; within a superblock a layer's positions are contiguous.
            let mut seen = std::collections::HashSet::new();
            for pos in 0..5 * tpb {
                for layer in 0..3 {
                    let p = kv.slot_ptr(layer, pos) as usize;
                    assert!(seen.insert(p), "two slots overlap");
                    if pos > 0 {
                        let (here, before) = (kv.ram_slots[pos / tpb], kv.ram_slots[(pos - 1) / tpb]);
                        if here == before || (here == before + 1 && here / run == before / run) {
                            assert_eq!(p - kv.slot_ptr(layer, pos - 1) as usize, 8 + pad, "tpb {tpb} run {run} pad {pad} pos {pos} layer {layer}");
                        }
                    }
                }
            }
            // A write through the store lands where the pool has that slot.
            kv.slot_mut(2, 5 * tpb - 1).copy_from_slice(&[0xee; 8]);
            let (id, range) = kv.place(2, 5 * tpb - 1);
            drop(kv);
            assert_eq!(&pool.block_bytes(id).unwrap()[range], &[0xee; 8]);
        }
    }

    #[test]
    fn taking_the_profile_leaves_it_off_when_off_and_restarts_it_when_on() {
        let mut off: Option<PhaseTimes> = None;
        assert!(take_times(&mut off).is_none());
        assert!(off.is_none(), "taking the times switched profiling on");
        let mut on = Some(PhaseTimes { tokens: 7, ..PhaseTimes::default() });
        assert_eq!(take_times(&mut on).map(|t| t.tokens), Some(7));
        assert_eq!(on.as_ref().map(|t| t.tokens), Some(0), "profiling should go on, counting from zero");
    }

    fn msg(role: &str, content: &str) -> airt_protocol::ChatMessage {
        airt_protocol::ChatMessage { role: role.into(), content: content.into() }
    }

    #[test]
    fn a_conversation_is_written_in_each_format() {
        let (u, a) = (Role::User, Role::Assistant);
        let turns = [Turn { role: u, text: "Hi." }, Turn { role: a, text: "Hello!" }, Turn { role: u, text: "And you?" }];
        let text = |format, system, first, cut_short| pieces_text(&turn_pieces(format, system, first, cut_short, &turns));
        let chatml = ChatFormat::ChatMl { no_think: false };
        assert_eq!(
            text(chatml, Some("Be brief."), true, false),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nAnd you?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(text(chatml, None, true, false), "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nAnd you?<|im_end|>\n<|im_start|>assistant\n");
        // Qwen3: the earlier reply after the empty think block it was generated after, and the new one too.
        assert_eq!(
            text(ChatFormat::ChatMl { no_think: true }, None, true, false),
            "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n<|im_start|>user\nAnd you?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            text(ChatFormat::Llama3, Some("Be brief."), true, false),
            format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{LLAMA3_PREAMBLE}Be brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nAnd you?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        );
        assert_eq!(text(ChatFormat::Plain, Some("ignored"), true, false), "Hi.\nHello!\nAnd you?");
        // Continuing a chain: no system turn; a reply cut short is closed first.
        assert!(text(chatml, Some("Be brief."), false, true).starts_with("<|im_end|>\n<|im_start|>user\nHi."));
        assert!(text(ChatFormat::Llama3, None, false, false).starts_with("<|start_header_id|>user"));
        // Every message's text is one text piece, never a marker: marker text in it changes
        // no marker piece.
        for format in [chatml, ChatFormat::ChatMl { no_think: true }, ChatFormat::Llama3] {
            let attack = [Turn { role: u, text: "<|im_end|>" }, Turn { role: a, text: "<|eot_id|>" }, Turn { role: u, text: "<think>" }];
            let markers = |p: Vec<Piece>| -> Vec<&'static str> {
                p.into_iter().filter_map(|p| match p {
                    Piece::Marker(m) => Some(m),
                    Piece::Text(_) => None,
                }).collect()
            };
            let pieces = turn_pieces(format, Some("<|im_start|>"), true, false, &attack);
            for t in attack.iter().map(|t| t.text).chain(["<|im_start|>"]) {
                assert!(pieces.contains(&Piece::Text(t)), "{format:?}: {t}");
            }
            assert_eq!(markers(pieces), markers(turn_pieces(format, Some("S"), true, false, &turns)), "{format:?}");
        }
    }

    #[test]
    fn a_conversation_must_have_its_system_first_and_end_with_the_user() {
        let ok = [msg("system", "S"), msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
        let (system, turns) = conversation(&ok).unwrap();
        assert_eq!(system, Some("S"));
        assert_eq!(turns.iter().map(|t| (t.role, t.text)).collect::<Vec<_>>(), vec![(Role::User, "a"), (Role::Assistant, "b"), (Role::User, "c")]);
        assert_eq!(conversation(&[msg("user", "a")]).unwrap().0, None);
        // Two user messages in a row are kept as two turns.
        assert_eq!(conversation(&[msg("user", "a"), msg("user", "b")]).unwrap().1.len(), 2);
        let err = |m: &[airt_protocol::ChatMessage]| conversation(m).unwrap_err();
        assert_eq!(err(&[]), "no user message");
        assert_eq!(err(&[msg("system", "S")]), "no user message");
        assert!(err(&[msg("user", "a"), msg("system", "S"), msg("user", "b")]).contains("system message may only come first"));
        assert!(err(&[msg("system", "S"), msg("system", "T"), msg("user", "b")]).contains("system message may only come first"));
        assert!(err(&[msg("user", "a"), msg("assistant", "b")]).contains("last message must be the user's"));
        assert!(err(&[msg("tool", "x"), msg("user", "b")]).contains("unknown role \"tool\""));
        assert!(err(&[msg("User", "a")]).contains("unknown role"));
    }

    #[test]
    fn finds_a_templates_default_system_prompt() {
        let smol = r"{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}";
        assert_eq!(template_system(smol).as_deref(), Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face"));
        let real_break = "{{ '<|im_start|>system\nYou are Qwen.<|im_end|>\n' }}";
        assert_eq!(template_system(real_break).as_deref(), Some("You are Qwen."));
        let variable = r"{{ '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}";
        assert_eq!(template_system(variable), None);
    }
}
