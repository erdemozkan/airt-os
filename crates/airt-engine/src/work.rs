//! What a forward pass asks of the hardware, counted from the model's shape:
//! multiply-adds, bytes of weights and of the attention cache, and the rough
//! count of everything else. These numbers depend on the model and the
//! context, not on the machine, so a device model can turn them into time
//! (with the machine's speed per multiply-add and per byte).
//!
//! Counted per phase, in the order of `infer::PHASES`, for one
//! `Engine::forward_batch` call; the engine adds them up while profiling.

use crate::infer::{Logits, PHASES};
use crate::model::{Mat, Model};
use std::ops::AddAssign;

/// The work of one phase.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    /// Multiply-adds of the matrix products and the attention (one multiply
    /// and one add each; a quantized product counts its integer ones).
    pub macs: u64,
    /// Bytes of weights read. A batch reads each weight row once for all its
    /// tokens, so this is per pass, not per token.
    pub weight_bytes: u64,
    /// Bytes of the attention cache read (each token reads its key/value
    /// heads at every earlier position) and written (its own keys and values).
    pub kv_read: u64,
    pub kv_write: u64,
    /// Other float operations, roughly: norms, residual additions, SwiGLU,
    /// softmax, rotary positions. An exponential or a sine counts as one.
    pub other: u64,
}

impl AddAssign for Work {
    fn add_assign(&mut self, o: Self) {
        self.macs += o.macs;
        self.weight_bytes += o.weight_bytes;
        self.kv_read += o.kv_read;
        self.kv_write += o.kv_write;
        self.other += o.other;
    }
}

impl Work {
    fn matvec(m: &Mat, n: usize) -> Self {
        Work { macs: (m.rows * m.cols * n) as u64, weight_bytes: m.bytes() as u64, ..Default::default() }
    }
}

/// Phase indices (see `infer::PHASE_NAMES`).
pub(crate) const EMBED: usize = 0;
pub(crate) const QKV: usize = 1;
pub(crate) const ROPE_CACHE: usize = 2;
pub(crate) const ATTENTION: usize = 3;
pub(crate) const ATTN_OUT: usize = 4;
pub(crate) const FFN_GATE_UP: usize = 5;
pub(crate) const FFN_DOWN: usize = 6;
pub(crate) const NORMS: usize = 7;
pub(crate) const LOGITS: usize = 8;

/// The work of `Engine::forward_batch(model, _, tokens, pos, want)` with
/// `n = tokens.len()`, per phase.
pub fn pass_work(model: &Model, pos: usize, n: usize, want: Logits) -> [Work; PHASES] {
    multi_pass_work(model, &[(pos, n, want)])
}

/// The work of `Engine::forward_multi` with steps of `(pos, tokens, want)`, per
/// phase: the matrices once for all the steps' tokens (each weight is read once),
/// each step's attention over its own positions, and the scores' rows of all.
pub fn multi_pass_work(model: &Model, steps: &[(usize, usize, Logits)]) -> [Work; PHASES] {
    let mut w = [Work::default(); PHASES];
    let n: usize = steps.iter().map(|s| s.1).sum();
    if n == 0 {
        return w;
    }
    let c = &model.cfg;
    let (hd, kvd, qd, e, ff) = (c.head_dim, c.kv_dim(), c.n_head * c.head_dim, c.n_embd, c.n_ff);
    let (n64, e64) = (n as u64, e as u64);
    let slot = model.kv.slot_bytes() as u64;
    // Positions attended, summed over the batch: token t sees pos + t + 1.
    let attended = steps.iter().map(|&(pos, n, _)| (n * pos + n * (n + 1) / 2) as u64).sum::<u64>();

    w[EMBED].weight_bytes = (model.tok_embd.bytes() / model.tok_embd.rows.max(1)) as u64 * n64;
    for l in &model.layers {
        for m in [&l.wq, &l.wk, &l.wv] {
            w[QKV] += Work::matvec(m, n);
        }
        w[ATTN_OUT] += Work::matvec(&l.wo, n);
        w[FFN_GATE_UP] += Work::matvec(&l.w_gate, n);
        w[FFN_GATE_UP] += Work::matvec(&l.w_up, n);
        w[FFN_DOWN] += Work::matvec(&l.w_down, n);

        // Rotary positions: a sine, a cosine and 6 operations per pair of
        // query and key dimensions (plus the per-head norms on Qwen3).
        let pairs = ((qd + kvd) / 2) as u64;
        let qk_norm = if l.q_norm.is_some() { 3 * (qd + kvd) as u64 } else { 0 };
        w[ROPE_CACHE] += Work { kv_write: slot * n64, other: n64 * (8 * pairs + qk_norm), ..Default::default() };

        // Each query head: a dot product with every earlier key, the softmax,
        // and the weighted sum of the values.
        let heads = c.n_head as u64;
        w[ATTENTION] += Work {
            macs: 2 * heads * hd as u64 * attended,
            kv_read: slot * attended,
            other: 3 * heads * attended,
            ..Default::default()
        };

        // Two RMS norms (3 operations per value), two residual additions,
        // SwiGLU (an exponential and 3 operations per value).
        w[NORMS].other += n64 * (8 * e64 + 4 * ff as u64);
    }
    let logit_rows: usize = steps.iter().map(|&(_, n, want)| want.rows(n)).sum();
    if logit_rows > 0 {
        w[LOGITS] += Work::matvec(&model.out, logit_rows);
        w[LOGITS].other += 3 * e64 * logit_rows as u64;
    }
    w
}

/// The arm64 counter (CNTVCT_EL0). On hardware it is a clock (frequency from
/// `counter_freq`); under kwemu and unkernel it counts the guest's retired
/// instructions instead. None on other architectures.
#[inline]
pub fn counter() -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        let ticks: u64;
        // SAFETY: readable at EL0 on Linux and macOS.
        unsafe { core::arch::asm!("isb", "mrs {0}, cntvct_el0", out(reg) ticks) };
        Some(ticks)
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

/// The counter's stated frequency (CNTFRQ_EL0): 1 GHz under kwemu.
pub fn counter_freq() -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        let freq: u64;
        // SAFETY: readable at EL0 on Linux and macOS.
        unsafe { core::arch::asm!("mrs {0}, cntfrq_el0", out(reg) freq) };
        Some(freq)
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_adds_up() {
        let mut a = Work { macs: 1, weight_bytes: 2, kv_read: 3, kv_write: 4, other: 5 };
        a += a;
        assert_eq!(a, Work { macs: 2, weight_bytes: 4, kv_read: 6, kv_write: 8, other: 10 });
    }
}
