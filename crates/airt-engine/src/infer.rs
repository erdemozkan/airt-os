//! The transformer forward pass on the CPU, one token at a time, and the
//! sampler that picks the next token.
//!
//! The attention cache (each layer's key and value vectors of every earlier
//! token) lives behind `KvStore`, so that a caller can keep it wherever it
//! likes: `VecKv` is a plain buffer; `airtd` keeps it in its shared,
//! copy-on-write cache blocks.

use crate::attention::AttnSeq;
use crate::model::Model;
use crate::pool::{Padded, Pool, SyncPtr};
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::quant::Q8Vec;
use crate::work::{self, Work};
use std::time::{Duration, Instant};

/// The phases of a forward pass, in order: indices of `PhaseTimes`' arrays.
pub const PHASES: usize = 9;
pub const PHASE_NAMES: [&str; PHASES] = [
    "embed",
    "qkv projections",
    // Query/key norms, rotary positions and writing the new keys and values to the cache.
    "qk-norm, rope, cache write",
    // Scores against every earlier token, softmax, and the weighted sum of values.
    "attention",
    "attention output",
    "ffn gate + up",
    "ffn down",
    // Also the residual additions, the SwiGLU element-wise step, and quantizing
    // the norms' and SwiGLU's outputs for the next matrices.
    "norms, residuals, swiglu",
    // The final norm and the output projection over the whole vocabulary.
    "logits",
];

/// Where the forward pass spends its time, and what it asked of the machine
/// (opt-in: set `Engine::profile`). Indexed by phase (`PHASE_NAMES`).
#[derive(Debug, Default, Clone)]
pub struct PhaseTimes {
    pub time: [Duration; PHASES],
    /// Ticks of the arm64 counter (`work::counter`): time on hardware, retired
    /// instructions under kwemu or unkernel. Zero elsewhere.
    pub ticks: [u64; PHASES],
    /// Multiply-adds and bytes, counted from the model's shape (`work::pass_work`).
    pub work: [Work; PHASES],
    /// Tokens run (a batch counts each of its tokens).
    pub tokens: u64,
}

impl PhaseTimes {
    pub fn total(&self) -> Duration {
        self.time.iter().sum()
    }

    pub fn total_ticks(&self) -> u64 {
        self.ticks.iter().sum()
    }

    pub fn total_work(&self) -> Work {
        let mut w = Work::default();
        for p in &self.work {
            w += *p;
        }
        w
    }
}

/// The last checkpoint of a profiled pass: its time and counter value.
type Clock = Option<(Instant, Option<u64>)>;

fn clock_now() -> (Instant, Option<u64>) {
    (Instant::now(), crate::work::counter())
}

/// Add the time and counter ticks since the last checkpoint to one phase
/// (nothing when profiling is off).
#[inline]
fn lap(clock: &mut Clock, times: &mut Option<PhaseTimes>, phase: usize) {
    if let (Some(since), Some(t)) = (clock.as_mut(), times.as_mut()) {
        let now = clock_now();
        t.time[phase] += now.0 - since.0;
        if let (Some(a), Some(b)) = (since.1, now.1) {
            t.ticks[phase] += b.wrapping_sub(a);
        }
        *since = now;
    }
}

/// Where the keys and values of earlier tokens are kept.
///
/// A slot holds one token's keys then its values for one layer:
/// `model.kv.slot_bytes()` bytes in the model's cache format (see `kvcache`).
/// Shared by the pool's threads during attention (read only), hence `Sync`.
pub trait KvStore: Sync {
    fn slot(&self, layer: usize, pos: usize) -> &[u8];
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8];

    /// Slots `pos .. pos + count` of `layer` for some `count` in `1..=max`, that
    /// lie a fixed stride apart in memory, so that attention reads a run of
    /// positions with one call. All of them must have been written. The
    /// default is the one slot.
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let _ = max;
        let s = self.slot(layer, pos);
        Slots { bytes: s, stride: s.len(), count: 1 }
    }
}

/// A run of slots (`KvStore::slots`): slot i is `bytes[i * stride..][..slot_bytes]`.
pub struct Slots<'a> {
    /// At least `(count - 1) * stride + slot_bytes` bytes.
    pub bytes: &'a [u8],
    pub stride: usize,
    pub count: usize,
}

/// A cache in growable buffers (tests, and programs without `airtd`), layer-major: one buffer
/// per layer, its positions one after another. (Position-major order, all layers of a position
/// together, put one layer's positions `n_layer x slot` bytes apart; for Llama 3.2 1B that is
/// 64 KiB, a power of two, so they fell on the same cache sets and attention past about 150
/// positions took up to 3x as long on the M3: COST-MODEL.md.)
pub struct VecKv {
    slot_bytes: usize,
    layers: Vec<Vec<u8>>,
}

impl VecKv {
    pub fn new(model: &Model) -> Self {
        Self { slot_bytes: model.kv.slot_bytes(), layers: vec![Vec::new(); model.cfg.n_layer] }
    }
}

impl KvStore for VecKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        let start = pos * self.slot_bytes;
        &self.layers[layer][start..start + self.slot_bytes]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let (start, n) = (pos * self.slot_bytes, self.slot_bytes);
        let buf = &mut self.layers[layer];
        if buf.len() < start + n {
            buf.resize(start + n, 0);
        }
        &mut buf[start..start + n]
    }

    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let start = pos * self.slot_bytes;
        let count = ((self.layers[layer].len() - start) / self.slot_bytes).min(max).max(1);
        Slots { bytes: &self.layers[layer][start..start + count * self.slot_bytes], stride: self.slot_bytes, count }
    }
}




/// `out = x / rms(x) * weight`.
fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// The most tokens in a pass that runs on `Engine::write_threads` (one sequence
/// writing); a larger pass (a prompt, several sequences, drafted tokens) uses
/// every thread.
pub const WRITE_INPUTS: usize = 1;

/// Scratch space and tables for running one model. Holds no conversation state.
pub struct Engine {
    // Per-token buffers, `n` tokens of each in a batch.
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    att_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    /// Scratch for the query/key norms: `head_dim` values per thread.
    norm_tmp: Vec<f32>,
    /// Rotary frequencies, one per pair of a head's dimensions.
    inv_freq: Vec<f32>,
    /// `(sin, cos)` of each rotary angle for each position of the current pass.
    rope_sin_cos: Vec<(f32, f32)>,
    /// The scores of every possible next token after the last token run.
    pub logits: Vec<f32>,
    /// With `Logits::All`: the scores after each token of the batch, one row
    /// of `n_vocab` per token.
    pub logits_all: Vec<f32>,
    /// The current matrix inputs, quantized (when the model's kernel is not `float`).
    qx: Vec<Q8Vec>,
    /// Threads for the matrix-vector products, the attention and (in a batch) the per-token steps.
    pool: Pool,
    /// Threads for a pass of at most `WRITE_INPUTS` tokens (writing); larger
    /// passes use all of the pool's.
    write_threads: usize,
    /// Some: every forward pass adds its time per phase here.
    pub profile: Option<PhaseTimes>,
    /// Each step's first token among a pass's tokens, and the tokens whose scores are wanted.
    starts: Vec<usize>,
    rows: Vec<usize>,
}

/// Which next-token scores a forward pass computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    /// None: the tokens only fill the cache (a prompt's beginning).
    None,
    /// After the last token, into `Engine::logits`.
    Last,
    /// After every token, into `Engine::logits_all` (checking drafted tokens).
    All,
}

impl Engine {
    /// An engine on `Pool::default_threads()` threads (`AIRT_THREADS`, or every
    /// CPU), of which passes of one token use `Pool::default_write_threads()`
    /// (the performance cores, unless `AIRT_THREADS` is set).
    pub fn new(model: &Model) -> Self {
        Self::with_thread_counts(model, Pool::default_threads(), Pool::default_write_threads())
    }

    /// An engine on `threads` threads for every pass.
    pub fn with_threads(model: &Model, threads: usize) -> Self {
        Self::with_thread_counts(model, threads, threads)
    }

    /// An engine on `threads` threads, of which passes of at most
    /// `WRITE_INPUTS` tokens (writing) use the first `write_threads`.
    pub fn with_thread_counts(model: &Model, threads: usize, write_threads: usize) -> Self {
        let c = &model.cfg;
        let half = c.head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| c.rope_base.powf(-2.0 * i as f32 / c.head_dim as f32) / c.rope_factors.get(i).copied().unwrap_or(1.0))
            .collect();
        Self {
            x: Vec::new(),
            h: Vec::new(),
            q: Vec::new(),
            kv: Vec::new(),
            att_out: Vec::new(),
            proj: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            scores: Vec::new(),
            norm_tmp: vec![0.0; c.head_dim],
            inv_freq,
            rope_sin_cos: Vec::new(),
            logits: vec![0.0; c.n_vocab],
            logits_all: Vec::new(),
            qx: Vec::new(),
            pool: Pool::new(threads),
            write_threads: write_threads.clamp(1, threads.max(1)),
            profile: None,
            starts: Vec::new(),
            rows: Vec::new(),
        }
    }

    /// Where the attention's own buffers are now (for timing tools that report addresses):
    /// the outputs (`att_out`) and the scores.
    pub fn attention_buffers(&self) -> [(&'static str, usize); 2] {
        [("outputs", self.att_out.as_ptr() as usize), ("scores", self.scores.as_ptr() as usize)]
    }

    /// Threads the matrix-vector products run on (in a pass of more than `WRITE_INPUTS` tokens).
    pub fn threads(&self) -> usize {
        self.pool.max_threads()
    }

    /// Threads a pass of at most `WRITE_INPUTS` tokens runs on.
    pub fn write_threads(&self) -> usize {
        self.write_threads
    }


    /// Run `token` at position `pos` (every earlier position must be in `kv`),
    /// storing its keys and values there. With `want_logits`, `self.logits`
    /// then holds the scores of every possible next token. An error, and
    /// nothing run, for a token outside the vocabulary or a position past
    /// the model's context.
    pub fn forward(&mut self, model: &Model, kv: &mut dyn KvStore, token: u32, pos: usize, want_logits: bool) -> Result<(), ForwardError> {
        self.forward_batch(model, kv, &[token], pos, if want_logits { Logits::Last } else { Logits::None })
    }

    /// Run `tokens` at positions `pos .. pos + tokens.len()` together (every
    /// earlier position must be in `kv`), storing their keys and values. Each
    /// weight row is read once for the whole batch, so on hardware where
    /// memory is the limit a batch costs little more than one token: a
    /// prompt, or drafted tokens to check. Each token attends to the
    /// positions up to its own, so the result is the same as one at a time
    /// (up to the order of float additions in the attention). An error, and
    /// nothing run, when a token is outside the vocabulary or the positions
    /// run past the model's context.
    ///
    /// With `Logits::Last` the scores go to `self.logits`; with `Logits::All`
    /// to `self.logits_all`, the last token's also to `self.logits`.
    pub fn forward_batch(&mut self, model: &Model, kv: &mut dyn KvStore, tokens: &[u32], pos: usize, want: Logits) -> Result<(), ForwardError> {
        let mut seq = [SeqStep { kv, tokens, pos, want }];
        self.run(model, &mut seq, want == Logits::Last)?;
        if want == Logits::All && !tokens.is_empty() {
            let v = model.cfg.n_vocab;
            self.logits.copy_from_slice(&self.logits_all[(tokens.len() - 1) * v..tokens.len() * v]);
        }
        Ok(())
    }

    /// Run several sequences in one pass: each step's `tokens` at its positions
    /// `pos ..`, over its own cache (as `forward_batch` does for one). The
    /// tokens of all the steps go through each weight matrix together, so each
    /// weight row is read once for everyone; each sequence's attention reads
    /// only its own cache. Every step's scores and cache bytes are the same, to
    /// the bit, as running that step alone with `forward_batch` (on the integer
    /// kernels: their products do not depend on the batch).
    ///
    /// Afterwards `self.logits_all` holds the scores the steps asked for, step
    /// by step in order: `Logits::rows(want, tokens.len())` rows of `n_vocab`
    /// each (`Logits::None` none, `Last` its last token's, `All` every token's);
    /// `self.logits` is left as it was. An error, and nothing run, when any step
    /// has a token outside the vocabulary or positions past the context. Steps
    /// without tokens are left out (and have no rows).
    pub fn forward_multi(&mut self, model: &Model, steps: &mut [SeqStep]) -> Result<(), ForwardError> {
        self.run(model, steps, false)
    }

    /// `forward_batch` and `forward_multi`. `last_into_logits`: one step with
    /// `Logits::Last`, whose row goes to `self.logits` (as `forward_batch` has it).
    fn run(&mut self, model: &Model, steps: &mut [SeqStep], last_into_logits: bool) -> Result<(), ForwardError> {
        let c = &model.cfg;
        for s in steps.iter() {
            if let Some(&token) = s.tokens.iter().max().filter(|&&t| t as usize >= c.n_vocab) {
                return Err(ForwardError::Token { token, n_vocab: c.n_vocab });
            }
            let n = s.tokens.len();
            if n > 0 && s.pos.checked_add(n).is_none_or(|end| end > c.n_ctx) {
                return Err(ForwardError::Context { pos: s.pos, n, n_ctx: c.n_ctx });
            }
        }
        // Each step's first token among the pass's, and the pass's tokens.
        self.starts.clear();
        let mut n = 0;
        for s in steps.iter() {
            self.starts.push(n);
            n += s.tokens.len();
        }
        if n == 0 {
            return Ok(());
        }
        self.pool.set_threads(if n <= WRITE_INPUTS { self.write_threads } else { self.pool.max_threads() });
        let (hd, kvd, qd, e) = (c.head_dim, c.kv_dim(), c.n_head * c.head_dim, c.n_embd);
        let scale = 1.0 / (hd as f32).sqrt();
        for (buf, len) in [(&mut self.x, e), (&mut self.h, e), (&mut self.q, qd), (&mut self.kv, 2 * kvd), (&mut self.att_out, qd), (&mut self.proj, e), (&mut self.gate, c.n_ff), (&mut self.up, c.n_ff)] {
            buf.resize(n * len, 0.0);
        }
        self.qx.resize_with(n, Q8Vec::new);
        let mut clock: Clock = self.profile.is_some().then(clock_now);
        let mut t = 0;
        for s in steps.iter() {
            for &token in s.tokens {
                model.row(&model.tok_embd, token as usize, &mut self.x[t * e..(t + 1) * e]);
                t += 1;
            }
        }
        lap(&mut clock, &mut self.profile, work::EMBED);
        // The rotary angles of each token's position, once for every head and layer.
        let half = hd / 2;
        self.rope_sin_cos.clear();
        for s in steps.iter() {
            for p in s.pos..s.pos + s.tokens.len() {
                self.rope_sin_cos.extend(self.inv_freq.iter().map(|&f| (p as f32 * f).sin_cos()));
            }
        }

        // The per-token steps between the matrix products (norms, rotary
        // positions, residual additions, SwiGLU, quantizing the next matrix
        // input) run on the pool's threads, a token per job (`each_token`),
        // with neighbouring steps of a token in one job. Each token's numbers
        // go through the same functions in the same order as on one thread.
        let threads = self.pool.threads();
        self.norm_tmp.resize(threads * hd, 0.0);
        for (l, layer) in model.layers.iter().enumerate() {
            // Attention. The previous layer's feed-forward output is added to
            // the residual here, together with this layer's first norm.
            {
                let (x, h, qx, proj) = (SyncPtr(self.x.as_mut_ptr()), SyncPtr(self.h.as_mut_ptr()), SyncPtr(self.qx.as_mut_ptr()), &self.proj);
                each_token(&self.pool, n, &|_, t| {
                    // SAFETY: each token is run by one job only (`each_token`).
                    let (xt, ht, qt) = unsafe { (part(x, t, e), part(h, t, e), &mut *qx.get().add(t)) };
                    if l > 0 {
                        for (x, p) in xt.iter_mut().zip(&proj[t * e..(t + 1) * e]) {
                            *x += p;
                        }
                    }
                    rmsnorm(xt, &layer.attn_norm, c.rms_eps, ht);
                    quantize(model, ht, qt);
                });
            }
            lap(&mut clock, &mut self.profile, work::NORMS);
            // The keys of every token, then their values.
            let (k, v) = self.kv.split_at_mut(n * kvd);
            model.matmuls(&self.pool, &mut [(&layer.wq, &mut self.q), (&layer.wk, k), (&layer.wv, v)], &self.h, &self.qx, n);
            lap(&mut clock, &mut self.profile, work::QKV);
            {
                let (q, kp, tmp) = (SyncPtr(self.q.as_mut_ptr()), SyncPtr(k.as_mut_ptr()), SyncPtr(self.norm_tmp.as_mut_ptr()));
                let rope_sin_cos = &self.rope_sin_cos;
                each_token(&self.pool, n, &|i, t| {
                    // SAFETY: each token is run by one job only, and each
                    // thread `i` has its own `head_dim` of scratch.
                    let (qt, kt, tmp) = unsafe { (part(q, t, qd), part(kp, t, kvd), part(tmp, i, hd)) };
                    if let Some(w) = &layer.q_norm {
                        for head in qt.chunks_exact_mut(hd) {
                            tmp.copy_from_slice(head);
                            rmsnorm(tmp, w, c.rms_eps, head);
                        }
                    }
                    if let Some(w) = &layer.k_norm {
                        for head in kt.chunks_exact_mut(hd) {
                            tmp.copy_from_slice(head);
                            rmsnorm(tmp, w, c.rms_eps, head);
                        }
                    }
                    let sc = &rope_sin_cos[t * half..(t + 1) * half];
                    rope(sc, qt, hd, c.rope_neox);
                    rope(sc, kt, hd, c.rope_neox);
                    if model.kv.rotates() {
                        model.kv.rotate(qt);
                        model.kv.rotate(kt);
                    }
                });
            }
            // The cache is written on this thread: `KvStore::slot_mut` takes
            // the whole store mutably (and may grow it).
            for (s, &t0) in steps.iter_mut().zip(&self.starts) {
                for i in 0..s.tokens.len() {
                    let t = t0 + i;
                    model.kv.write(s.kv.slot_mut(l, s.pos + i), &k[t * kvd..(t + 1) * kvd], &v[t * kvd..(t + 1) * kvd]);
                }
            }
            lap(&mut clock, &mut self.profile, work::ROPE_CACHE);

            // Attention on the pool's threads, jobs of query heads that share a key/value head,
            // each sequence over its own cache.
            {
                let seqs: Vec<AttnSeq> = steps.iter().zip(&self.starts).filter(|(s, _)| !s.tokens.is_empty()).map(|(s, &t0)| AttnSeq { kv: &*s.kv, pos: s.pos, n: s.tokens.len(), t0 }).collect();
                crate::attention::attention(&self.pool, &seqs, &model.kv, l, &self.q, c.n_head, scale, &mut self.scores, &mut self.att_out);
            }
            lap(&mut clock, &mut self.profile, work::ATTENTION);
            {
                let (att, qx) = (&self.att_out, SyncPtr(self.qx.as_mut_ptr()));
                each_token(&self.pool, n, &|_, t| {
                    // SAFETY: each token is run by one job only.
                    quantize(model, &att[t * qd..(t + 1) * qd], unsafe { &mut *qx.get().add(t) });
                });
            }
            model.matmuls(&self.pool, &mut [(&layer.wo, &mut self.proj)], &self.att_out, &self.qx, n);
            lap(&mut clock, &mut self.profile, work::ATTN_OUT);

            // Feed-forward: down(silu(gate(h)) * up(h)), after the residual
            // addition of the attention's output and the second norm.
            {
                let (x, h, qx, proj) = (SyncPtr(self.x.as_mut_ptr()), SyncPtr(self.h.as_mut_ptr()), SyncPtr(self.qx.as_mut_ptr()), &self.proj);
                each_token(&self.pool, n, &|_, t| {
                    // SAFETY: each token is run by one job only.
                    let (xt, ht, qt) = unsafe { (part(x, t, e), part(h, t, e), &mut *qx.get().add(t)) };
                    for (x, p) in xt.iter_mut().zip(&proj[t * e..(t + 1) * e]) {
                        *x += p;
                    }
                    rmsnorm(xt, &layer.ffn_norm, c.rms_eps, ht);
                    quantize(model, ht, qt);
                });
            }
            lap(&mut clock, &mut self.profile, work::NORMS);
            model.matmuls(&self.pool, &mut [(&layer.w_gate, &mut self.gate), (&layer.w_up, &mut self.up)], &self.h, &self.qx, n);
            lap(&mut clock, &mut self.profile, work::FFN_GATE_UP);
            {
                let (gate, up, qx) = (SyncPtr(self.gate.as_mut_ptr()), &self.up, SyncPtr(self.qx.as_mut_ptr()));
                let f = c.n_ff;
                each_token(&self.pool, n, &|_, t| {
                    // SAFETY: each token is run by one job only.
                    let (gt, qt) = unsafe { (part(gate, t, f), &mut *qx.get().add(t)) };
                    crate::expf::swiglu(gt, &up[t * f..(t + 1) * f]);
                    quantize(model, gt, qt);
                });
            }
            lap(&mut clock, &mut self.profile, work::NORMS);
            model.matmuls(&self.pool, &mut [(&layer.w_down, &mut self.proj)], &self.gate, &self.qx, n);
            lap(&mut clock, &mut self.profile, work::FFN_DOWN);
        }
        // The last layer's feed-forward output into the residual (the other
        // layers' are added at the start of the next layer).
        if !model.layers.is_empty() {
            let (x, proj) = (SyncPtr(self.x.as_mut_ptr()), &self.proj);
            each_token(&self.pool, n, &|_, t| {
                // SAFETY: each token is run by one job only.
                let xt = unsafe { part(x, t, e) };
                for (x, p) in xt.iter_mut().zip(&proj[t * e..(t + 1) * e]) {
                    *x += p;
                }
            });
        }
        lap(&mut clock, &mut self.profile, work::NORMS);

        // The tokens whose scores are wanted, in order.
        self.rows.clear();
        for (s, &t0) in steps.iter().zip(&self.starts) {
            let len = s.tokens.len();
            let rows = s.want.rows(len);
            self.rows.extend(t0 + len - rows..t0 + len);
        }
        let rows = self.rows.len();
        if last_into_logits {
            let t = self.rows[0];
            rmsnorm(&self.x[t * e..(t + 1) * e], &model.out_norm, c.rms_eps, &mut self.h[..e]);
            quantize_all(model, &self.h[..e], e, &mut self.qx[..1]);
            model.matmuls(&self.pool, &mut [(&model.out, &mut self.logits)], &self.h[..e], &self.qx[..1], 1);
        } else if rows > 0 {
            {
                let (x, h, qx, which) = (&self.x, SyncPtr(self.h.as_mut_ptr()), SyncPtr(self.qx.as_mut_ptr()), &self.rows);
                each_token(&self.pool, rows, &|_, r| {
                    // SAFETY: each row is run by one job only, and `rows <= n`.
                    let (hr, qr) = unsafe { (part(h, r, e), &mut *qx.get().add(r)) };
                    let t = which[r];
                    rmsnorm(&x[t * e..(t + 1) * e], &model.out_norm, c.rms_eps, hr);
                    quantize(model, hr, qr);
                });
            }
            self.logits_all.resize(rows * c.n_vocab, 0.0);
            model.matmuls(&self.pool, &mut [(&model.out, &mut self.logits_all)], &self.h[..rows * e], &self.qx[..rows], rows);
        }
        if rows > 0 {
            lap(&mut clock, &mut self.profile, work::LOGITS);
        }
        if let Some(t) = self.profile.as_mut() {
            t.tokens += n as u64;
            let shape: Vec<(usize, usize, Logits)> = steps.iter().map(|s| (s.pos, s.tokens.len(), s.want)).collect();
            for (sum, w) in t.work.iter_mut().zip(work::multi_pass_work(model, &shape)) {
                *sum += w;
            }
        }
        Ok(())
    }
}

/// One sequence of a pass over several (`Engine::forward_multi`): its cache,
/// its tokens, the position of the first, and the scores wanted.
pub struct SeqStep<'a> {
    pub kv: &'a mut dyn KvStore,
    pub tokens: &'a [u32],
    pub pos: usize,
    pub want: Logits,
}

impl Logits {
    /// Rows of scores a step of `n` tokens gets: none, one (the last token's), or `n`.
    pub fn rows(self, n: usize) -> usize {
        match self {
            Logits::None => 0,
            Logits::Last => n.min(1),
            Logits::All => n,
        }
    }
}

/// Why a forward pass did not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForwardError {
    /// A token id at or past the vocabulary's size.
    Token { token: u32, n_vocab: usize },
    /// Positions `pos .. pos + n` run past the model's context of `n_ctx`.
    Context { pos: usize, n: usize, n_ctx: usize },
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForwardError::Token { token, n_vocab } => write!(f, "token {token} is outside the vocabulary of {n_vocab}"),
            ForwardError::Context { pos, n, n_ctx } => {
                write!(f, "positions {pos}..{} run past the context of {n_ctx} tokens", pos.saturating_add(*n))
            }
        }
    }
}

impl std::error::Error for ForwardError {}

/// Rotate each head of `v` (heads of `head_dim` floats) by the angles of one
/// position, `sin_cos[i]` for each pair i of a head's dimensions.
fn rope(sin_cos: &[(f32, f32)], v: &mut [f32], head_dim: usize, neox: bool) {
    let half = head_dim / 2;
    for head in v.chunks_exact_mut(head_dim) {
        for (i, &(sin, cos)) in sin_cos.iter().enumerate().take(half) {
            let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
            let (x0, x1) = (head[a], head[b]);
            head[a] = x0 * cos - x1 * sin;
            head[b] = x0 * sin + x1 * cos;
        }
    }
}

/// Quantize each of the `qx.len()` inputs of `dim` values in `x` (see `quantize`).
fn quantize_all(model: &Model, x: &[f32], dim: usize, qx: &mut [Q8Vec]) {
    for (xt, q) in x.chunks_exact(dim).zip(qx.iter_mut()) {
        quantize(model, xt, q);
    }
}

/// Quantize a matrix input once for every quantized matrix that reads it (nothing
/// to do on the float kernel, or when the length is not whole blocks).
fn quantize(model: &Model, x: &[f32], qx: &mut Q8Vec) {
    if model.quantizes() && x.len() % crate::quant::QK == 0 {
        qx.quantize(x);
    }
}

/// Run `f(i, t)` once for each token `t` of `0..n`, `i` being the index of
/// the thread that runs it: on the pool's threads, a token at a time, when
/// there are several tokens; on this thread (as thread 0) for a single token,
/// where waking the pool would cost more than the step.
fn each_token(pool: &Pool, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if n == 1 || pool.threads() == 1 {
        for t in 0..n {
            f(0, t);
        }
        return;
    }
    let next = Padded(AtomicUsize::new(0));
    pool.run(&|i| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= n {
            break;
        }
        f(i, t);
    });
}

/// Part `t` (of `len` values) of a buffer that the pool's jobs share.
///
/// # Safety
/// The buffer holds at least `(t + 1) * len` values, and no other reference
/// to that part is in use while the returned one is (each token is handed to
/// one job only: `each_token`).
unsafe fn part<'a, T>(p: SyncPtr<T>, t: usize, len: usize) -> &'a mut [T] {
    unsafe { std::slice::from_raw_parts_mut(p.get().add(t * len), len) }
}

pub use crate::sample::{Sampler, Sampling};

