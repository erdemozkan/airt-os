//! Real inference for the daemon: a loaded model whose attention cache lives
//! in the paged, copy-on-write cache blocks (`airt_kv::PagedKvPool`).
//!
//! A session's tokens map onto its chain of blocks: token `p` is in block
//! `p / tokens_per_block`. A block that is full is registered under the hash
//! of every token up to its end, so another session that starts with the same
//! tokens takes the block as it is and skips computing those tokens. A fork
//! shares every block; the first token it adds to a shared, partly filled
//! tail block copies that block.

use airt_engine::infer::{Engine, KvStore, Sampler};
use airt_engine::model::Model;
use airt_engine::tokenizer::{Tokenizer, Utf8Stream};
use airt_kv::{BlockId, PagedKvPool, TokenId};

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

pub struct Llm {
    pub model: Model,
    pub tok: Tokenizer,
    engine: Engine,
    /// Tokens that end a reply (end of text, end of a chat turn).
    stop: Vec<TokenId>,
    /// The model uses `<|im_start|>role ... <|im_end|>` chat markers.
    chatml: bool,
    default_system: Option<String>,
}

/// The cache blocks of one chain as the engine's key/value store.
struct PoolKv<'a> {
    pool: &'a mut PagedKvPool,
    blocks: &'a [BlockId],
    tokens_per_block: usize,
    n_layer: usize,
    slot_bytes: usize,
}

impl PoolKv<'_> {
    fn place(&self, layer: usize, pos: usize) -> (BlockId, std::ops::Range<usize>) {
        let start = ((pos % self.tokens_per_block) * self.n_layer + layer) * self.slot_bytes;
        (self.blocks[pos / self.tokens_per_block], start..start + self.slot_bytes)
    }
}

impl KvStore for PoolKv<'_> {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        let (id, range) = self.place(layer, pos);
        &self.pool.block_bytes(id).expect("a pinned cache block left RAM")[range]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let (id, range) = self.place(layer, pos);
        &mut self.pool.block_bytes_mut(id).expect("a pinned cache block left RAM")[range]
    }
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
        for marker in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tok.id_of(marker) {
                if !stop.contains(&id) {
                    stop.push(id);
                }
            }
        }
        let chatml = tok.id_of("<|im_start|>").is_some() && tok.id_of("<|im_end|>").is_some();
        let default_system = tok.chat_template.as_deref().and_then(template_system);
        let engine = Engine::new(&model);
        Ok(Self { model, tok, engine, stop, chatml, default_system })
    }

    /// Bytes of one cache block holding `tokens_per_block` tokens.
    pub fn block_bytes(&self, tokens_per_block: usize) -> usize {
        tokens_per_block * self.model.cfg.kv_bytes_per_token()
    }

    pub fn is_stop(&self, id: TokenId) -> bool {
        self.stop.contains(&id)
    }

    /// The text a user message becomes for the model: wrapped in chat markers,
    /// after closing the previous turn if the reply was cut short.
    pub fn chat_text(&self, chain: &Chain, system: Option<&str>, user: &str) -> String {
        if !self.chatml {
            return user.to_string();
        }
        let mut text = String::new();
        match chain.tokens.last() {
            None => {
                if let Some(sys) = system.or(self.default_system.as_deref()) {
                    text.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
                }
            }
            Some(&last) => {
                if !self.is_stop(last) {
                    text.push_str("<|im_end|>");
                }
                text.push('\n');
            }
        }
        text.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"));
        text
    }

    /// Bring every block of `chain` into RAM and keep it there until `unpin`.
    pub fn pin(kv: &mut PagedKvPool, chain: &Chain) -> Result<(), String> {
        for &id in &chain.blocks {
            kv.ensure_in_ram(id).map_err(|e| e.to_string())?;
            kv.set_pinned(id, true);
        }
        Ok(())
    }

    pub fn unpin(kv: &mut PagedKvPool, chain: &Chain) {
        for &id in &chain.blocks {
            kv.set_pinned(id, false);
        }
    }

    fn forward(&mut self, kv: &mut PagedKvPool, chain: &Chain, token: TokenId, pos: usize, want_logits: bool) {
        let mut store = PoolKv {
            tokens_per_block: kv.config().tokens_per_block,
            pool: kv,
            blocks: &chain.blocks,
            n_layer: self.model.cfg.n_layer,
            slot_bytes: 8 * self.model.cfg.kv_dim(),
        };
        self.engine.forward(&self.model, &mut store, token, pos, want_logits);
    }

    /// Append `new` to a pinned chain. Whole blocks that another session already
    /// computed are shared; every other token runs through the model. With
    /// `want_logits` the scores for the token after the last one are left in
    /// `self.logits()` (so the block holding that last token is always computed).
    pub fn extend(&mut self, kv: &mut PagedKvPool, chain: &mut Chain, new: &[TokenId], want_logits: bool) -> Result<Grow, String> {
        let tpb = kv.config().tokens_per_block;
        let (n_ctx, n_vocab) = (self.model.cfg.n_ctx, self.model.cfg.n_vocab);
        if let Some(bad) = new.iter().find(|t| **t as usize >= n_vocab) {
            return Err(format!("token {bad} is outside the model's vocabulary of {n_vocab}"));
        }
        let mut grow = Grow::default();
        let mut tail_is_ours = false;
        let mut i = 0;
        while i < new.len() {
            let pos = chain.tokens.len();
            if pos >= n_ctx {
                return Err(format!("the session is full ({n_ctx} tokens, the model's context length)"));
            }
            if pos % tpb == 0 {
                let left = new.len() - i;
                if left >= tpb && !(want_logits && left == tpb) {
                    let hash = PagedKvPool::hash_prefix(chain.rolling_hash, &new[i..i + tpb]);
                    if let Some(id) = kv.lookup_or_reuse_prefix(hash) {
                        kv.ensure_in_ram(id).map_err(|e| e.to_string())?;
                        kv.set_pinned(id, true);
                        chain.blocks.push(id);
                        chain.tokens.extend_from_slice(&new[i..i + tpb]);
                        chain.rolling_hash = hash;
                        grow.reused += tpb;
                        i += tpb;
                        continue;
                    }
                }
                let id = kv.alloc_block(None).map_err(|e| e.to_string())?;
                kv.set_pinned(id, true);
                chain.blocks.push(id);
                tail_is_ours = true;
            } else if !tail_is_ours {
                self.own_block(kv, chain, chain.blocks.len() - 1)?;
                tail_is_ours = true;
            }
            self.forward(kv, chain, new[i], pos, want_logits && i + 1 == new.len());
            chain.tokens.push(new[i]);
            grow.computed += 1;
            i += 1;

            let n = chain.tokens.len();
            if n % tpb == 0 {
                let hash = PagedKvPool::hash_prefix(chain.rolling_hash, &chain.tokens[n - tpb..]);
                chain.rolling_hash = hash;
                if !kv.has_prefix(hash) {
                    kv.register_prefix(*chain.blocks.last().unwrap(), hash, tpb).map_err(|e| e.to_string())?;
                }
                tail_is_ours = false;
            }
        }
        Ok(grow)
    }

    /// Make block `index` of the chain private to it (copying it if it is shared).
    fn own_block(&mut self, kv: &mut PagedKvPool, chain: &mut Chain, index: usize) -> Result<(), String> {
        let old = chain.blocks[index];
        let new = kv.ensure_writable(old).map_err(|e| e.to_string())?;
        if new != old {
            kv.set_pinned(old, false);
            kv.set_pinned(new, true);
            chain.blocks[index] = new;
        }
        Ok(())
    }

    /// Compute the scores for the token after the chain's last one (needed when a
    /// session whose tokens were all appended without them is asked to generate).
    pub fn refresh_logits(&mut self, kv: &mut PagedKvPool, chain: &mut Chain) -> Result<(), String> {
        let Some(&last) = chain.tokens.last() else {
            return Err("the session has no tokens to continue from".into());
        };
        let pos = chain.tokens.len() - 1;
        // The pass rewrites the last token's keys and values with the same numbers.
        self.own_block(kv, chain, pos / kv.config().tokens_per_block)?;
        self.forward(kv, chain, last, pos, true);
        Ok(())
    }

    /// Generate up to `max_tokens` after the chain (whose next-token scores must be
    /// current), appending them to it. `on_text` gets each piece of text as it is ready.
    /// Returns the tokens, the text, and why it stopped.
    pub fn generate(
        &mut self,
        kv: &mut PagedKvPool,
        chain: &mut Chain,
        max_tokens: usize,
        sampler: &mut Sampler,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<(Vec<TokenId>, String, &'static str), String> {
        let n_ctx = self.model.cfg.n_ctx;
        let mut out = Vec::new();
        let mut text = String::new();
        let mut utf8 = Utf8Stream::default();
        let mut bytes = Vec::new();
        let stop = loop {
            if out.len() >= max_tokens {
                break "max_tokens";
            }
            if chain.tokens.len() >= n_ctx {
                break "context";
            }
            let next = sampler.pick(&self.engine.logits);
            if self.is_stop(next) {
                self.extend(kv, chain, &[next], false)?;
                break "eos";
            }
            out.push(next);
            bytes.clear();
            // Markers the model emits (a stray `<|im_start|>`) count as tokens but are not text.
            if !self.tok.is_control(next) {
                self.tok.token_bytes(next, &mut bytes);
            }
            let piece = utf8.push(&bytes);
            if !piece.is_empty() {
                on_text(&piece);
                text.push_str(&piece);
            }
            let more = out.len() < max_tokens && chain.tokens.len() + 1 < n_ctx;
            self.extend(kv, chain, &[next], more)?;
        };
        let rest = utf8.finish();
        if !rest.is_empty() {
            on_text(&rest);
            text.push_str(&rest);
        }
        Ok((out, text, stop))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
