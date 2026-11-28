//! The transformer forward pass on the CPU, one token at a time, and the
//! sampler that picks the next token.
//!
//! The attention cache (each layer's key and value vectors of every earlier
//! token) lives behind `KvStore`, so that a caller can keep it wherever it
//! likes: `VecKv` is a plain buffer; `airtd` keeps it in its shared,
//! copy-on-write cache blocks.

use crate::model::Model;

/// Where the keys and values of earlier tokens are kept.
///
/// A slot holds one token's keys then its values for one layer:
/// `2 * cfg.kv_dim()` little-endian f32, so `8 * cfg.kv_dim()` bytes.
pub trait KvStore {
    fn slot(&self, layer: usize, pos: usize) -> &[u8];
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8];
}

/// A cache in one growable buffer (tests, and programs without `airtd`).
pub struct VecKv {
    n_layer: usize,
    slot_bytes: usize,
    data: Vec<u8>,
}

impl VecKv {
    pub fn new(model: &Model) -> Self {
        Self { n_layer: model.cfg.n_layer, slot_bytes: 8 * model.cfg.kv_dim(), data: Vec::new() }
    }
    fn range(&self, layer: usize, pos: usize) -> std::ops::Range<usize> {
        let start = (pos * self.n_layer + layer) * self.slot_bytes;
        start..start + self.slot_bytes
    }
}

impl KvStore for VecKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        &self.data[self.range(layer, pos)]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let r = self.range(layer, pos);
        if self.data.len() < r.end {
            self.data.resize(r.end, 0);
        }
        &mut self.data[r]
    }
}

#[inline]
fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
}

/// `x . y` where `y` is stored as little-endian f32 bytes.
#[inline]
fn dot_bytes(x: &[f32], y: &[u8]) -> f32 {
    let mut acc = [0f32; 8];
    let mut xc = x.chunks_exact(8);
    let mut yc = y.chunks_exact(32);
    for (xb, yb) in (&mut xc).zip(&mut yc) {
        for j in 0..8 {
            acc[j] += xb[j] * f32_at(yb, j);
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (i, xv) in xc.remainder().iter().enumerate() {
        s += xv * f32_at(yc.remainder(), i);
    }
    s
}

/// `out = x / rms(x) * weight`.
fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// Scratch space and tables for running one model. Holds no conversation state.
pub struct Engine {
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    att_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    norm_tmp: Vec<f32>,
    /// Rotary frequencies, one per pair of a head's dimensions.
    inv_freq: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Engine {
    pub fn new(model: &Model) -> Self {
        let c = &model.cfg;
        let half = c.head_dim / 2;
        let inv_freq = (0..half).map(|i| c.rope_base.powf(-2.0 * i as f32 / c.head_dim as f32)).collect();
        Self {
            x: vec![0.0; c.n_embd],
            h: vec![0.0; c.n_embd],
            q: vec![0.0; c.n_head * c.head_dim],
            kv: vec![0.0; 2 * c.kv_dim()],
            att_out: vec![0.0; c.n_head * c.head_dim],
            proj: vec![0.0; c.n_embd],
            gate: vec![0.0; c.n_ff],
            up: vec![0.0; c.n_ff],
            scores: Vec::new(),
            norm_tmp: vec![0.0; c.head_dim],
            inv_freq,
            logits: vec![0.0; c.n_vocab],
        }
    }

    /// Rotate each head of `v` (heads of `head_dim` floats) to position `pos`.
    fn rope(&self, v: &mut [f32], head_dim: usize, pos: usize, neox: bool) {
        let half = head_dim / 2;
        for head in v.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
                let (sin, cos) = (pos as f32 * self.inv_freq[i]).sin_cos();
                let (x0, x1) = (head[a], head[b]);
                head[a] = x0 * cos - x1 * sin;
                head[b] = x0 * sin + x1 * cos;
            }
        }
    }

    /// Run `token` at position `pos` (every earlier position must be in `kv`),
    /// storing its keys and values there. With `want_logits`, `self.logits`
    /// then holds the scores of every possible next token.
    pub fn forward(&mut self, model: &Model, kv: &mut dyn KvStore, token: u32, pos: usize, want_logits: bool) {
        let c = &model.cfg;
        let (hd, kvd) = (c.head_dim, c.kv_dim());
        let group = c.n_head / c.n_kv_head;
        let scale = 1.0 / (hd as f32).sqrt();
        model.row(&model.tok_embd, token as usize, &mut self.x);

        for (l, layer) in model.layers.iter().enumerate() {
            // Attention.
            rmsnorm(&self.x, &layer.attn_norm, c.rms_eps, &mut self.h);
            model.matvec(&layer.wq, &self.h, &mut self.q);
            let (k, v) = self.kv.split_at_mut(kvd);
            model.matvec(&layer.wk, &self.h, k);
            model.matvec(&layer.wv, &self.h, v);
            if let Some(w) = &layer.q_norm {
                for head in self.q.chunks_exact_mut(hd) {
                    self.norm_tmp.copy_from_slice(head);
                    rmsnorm(&self.norm_tmp, w, c.rms_eps, head);
                }
            }
            if let Some(w) = &layer.k_norm {
                for head in self.kv[..kvd].chunks_exact_mut(hd) {
                    self.norm_tmp.copy_from_slice(head);
                    rmsnorm(&self.norm_tmp, w, c.rms_eps, head);
                }
            }
            let mut q = std::mem::take(&mut self.q);
            let mut keys = std::mem::take(&mut self.kv);
            self.rope(&mut q, hd, pos, c.rope_neox);
            self.rope(&mut keys[..kvd], hd, pos, c.rope_neox);
            for (dst, src) in kv.slot_mut(l, pos).chunks_exact_mut(4).zip(&keys) {
                dst.copy_from_slice(&src.to_le_bytes());
            }
            self.kv = keys;

            self.scores.resize(pos + 1, 0.0);
            for head in 0..c.n_head {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut max = f32::NEG_INFINITY;
                for p in 0..=pos {
                    let s = dot_bytes(qh, &kv.slot(l, p)[kvh * hd * 4..(kvh + 1) * hd * 4]) * scale;
                    self.scores[p] = s;
                    max = max.max(s);
                }
                let mut sum = 0.0;
                for s in self.scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let out = &mut self.att_out[head * hd..(head + 1) * hd];
                out.fill(0.0);
                for p in 0..=pos {
                    let w = self.scores[p] / sum;
                    let vals = &kv.slot(l, p)[(kvd + kvh * hd) * 4..(kvd + (kvh + 1) * hd) * 4];
                    for (o, vb) in out.iter_mut().zip(vals.chunks_exact(4)) {
                        *o += w * f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]);
                    }
                }
            }
            self.q = q;
            model.matvec(&layer.wo, &self.att_out, &mut self.proj);
            for (x, p) in self.x.iter_mut().zip(&self.proj) {
                *x += p;
            }

            // Feed-forward: down(silu(gate(h)) * up(h)).
            rmsnorm(&self.x, &layer.ffn_norm, c.rms_eps, &mut self.h);
            model.matvec(&layer.w_gate, &self.h, &mut self.gate);
            model.matvec(&layer.w_up, &self.h, &mut self.up);
            for (g, u) in self.gate.iter_mut().zip(&self.up) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
            model.matvec(&layer.w_down, &self.gate, &mut self.proj);
            for (x, p) in self.x.iter_mut().zip(&self.proj) {
                *x += p;
            }
        }

        if want_logits {
            rmsnorm(&self.x, &model.out_norm, c.rms_eps, &mut self.h);
            model.matvec(&model.out, &self.h, &mut self.logits);
        }
    }
}

/// Picks the next token from the engine's logits.
pub struct Sampler {
    /// 0 picks the most likely token every time.
    pub temperature: f32,
    /// Keep the most likely tokens whose probabilities add up to this much.
    pub top_p: f32,
    state: u64,
    order: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self { temperature, top_p, state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1, order: Vec::new() }
    }

    fn next_unit(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            let mut best = 0;
            for (i, &l) in logits.iter().enumerate() {
                if l > logits[best] {
                    best = i;
                }
            }
            return best as u32;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.order.clear();
        self.order.extend(logits.iter().enumerate().map(|(i, &l)| (((l - max) / self.temperature).exp(), i as u32)));
        self.order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let total: f32 = self.order.iter().map(|p| p.0).sum();
        let mut kept = 0.0;
        let mut n = 0;
        while n < self.order.len() {
            kept += self.order[n].0;
            n += 1;
            if kept >= self.top_p * total {
                break;
            }
        }
        let mut r = self.next_unit() * kept;
        for &(p, id) in &self.order[..n] {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        self.order[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_sampler_takes_the_largest() {
        let mut s = Sampler::new(0.0, 1.0, 1);
        assert_eq!(s.pick(&[0.1, 2.0, -1.0, 1.9]), 1);
    }

    #[test]
    fn sampling_is_repeatable_and_respects_top_p() {
        let logits = [5.0, 4.9, -20.0, -20.0];
        let mut a = Sampler::new(0.8, 0.9, 42);
        let mut b = Sampler::new(0.8, 0.9, 42);
        for _ in 0..50 {
            let t = a.pick(&logits);
            assert_eq!(t, b.pick(&logits));
            assert!(t < 2, "tokens outside the top-p set must never be picked");
        }
    }

    #[test]
    fn dot_bytes_matches_plain_dot() {
        let x: Vec<f32> = (0..19).map(|i| i as f32 * 0.5 - 3.0).collect();
        let y: Vec<f32> = (0..19).map(|i| 1.0 - i as f32 * 0.25).collect();
        let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!((dot_bytes(&x, &bytes) - want).abs() < 1e-4);
    }
}
