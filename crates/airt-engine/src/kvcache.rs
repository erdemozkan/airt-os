//! How keys and values are stored in the attention cache (ported from PWL's
//! `kv: 'int8'` and `'int8-all'`).
//!
//! | format     | keys                     | values | bytes vs f32 |
//! |------------|--------------------------|--------|--------------|
//! | `f32`      | f32                      | f32    | 100%         |
//! | `int8`     | f16                      | int8   | 39%          |
//! | `int8-all` | int8, after a rotation   | int8   | 28%          |
//!
//! int8 here is blocks of 32 numbers: an f32 scale (max |x| / 127) and 32
//! signed bytes. Keys decide which earlier tokens a token attends to, and a
//! few very large numbers in a block force a coarse scale on all 32 (Qwen3's
//! keys have such numbers). So with `int8-all` every key, and every query,
//! first goes through the same fixed rotation: random signs, a Walsh-Hadamard
//! transform and 1/sqrt(d). It is orthonormal, so query-key products are
//! unchanged, but it spreads the large numbers over the whole block.
//!
//! A slot (one token of one layer) holds the keys of every key/value head,
//! then their values. `AIRT_KV=f32|int8|int8-all` picks the format when a
//! model is opened (default `f32`).

use crate::blocks::f16_at;
use crate::quant::f32_to_f16_bits;
use std::fmt;

/// Values per int8 block, and its bytes (f32 scale + 32 bytes).
const QB: usize = 32;
const QB_BYTES: usize = 4 + QB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    Int8,
    Int8All,
}

impl KvFormat {
    pub const ALL: [KvFormat; 3] = [KvFormat::F32, KvFormat::Int8, KvFormat::Int8All];

    pub fn name(self) -> &'static str {
        match self {
            KvFormat::F32 => "f32",
            KvFormat::Int8 => "int8",
            KvFormat::Int8All => "int8-all",
        }
    }

    pub fn parse(s: &str) -> Option<KvFormat> {
        Self::ALL.into_iter().find(|f| f.name().eq_ignore_ascii_case(s.trim()))
    }

    /// `AIRT_KV` if it names a format, else `f32`.
    pub fn from_env() -> KvFormat {
        std::env::var("AIRT_KV").ok().as_deref().and_then(KvFormat::parse).unwrap_or(KvFormat::F32)
    }
}

impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The cache layout of one model: its format and head shape.
#[derive(Debug, Clone)]
pub struct KvLayout {
    pub format: KvFormat,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// The rotation's random signs (`int8-all` only).
    signs: Vec<f32>,
}

impl KvLayout {
    /// The layout for `format`, or the closest one the head shape allows:
    /// int8 needs whole blocks of 32 per head, the rotation a power of two.
    pub fn new(format: KvFormat, n_kv_head: usize, head_dim: usize) -> KvLayout {
        let mut format = format;
        if format != KvFormat::F32 && head_dim % QB != 0 {
            format = KvFormat::F32;
        }
        if format == KvFormat::Int8All && !head_dim.is_power_of_two() {
            format = KvFormat::Int8;
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let signs = (0..head_dim)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state & 1 == 1 { 1.0 } else { -1.0 }
            })
            .collect();
        KvLayout { format, n_kv_head, head_dim, signs }
    }

    pub(crate) fn key_head_bytes(&self) -> usize {
        match self.format {
            KvFormat::F32 => self.head_dim * 4,
            KvFormat::Int8 => self.head_dim * 2,
            KvFormat::Int8All => self.head_dim / QB * QB_BYTES,
        }
    }

    pub(crate) fn value_head_bytes(&self) -> usize {
        match self.format {
            KvFormat::F32 => self.head_dim * 4,
            KvFormat::Int8 | KvFormat::Int8All => self.head_dim / QB * QB_BYTES,
        }
    }

    /// Bytes of one token of one layer.
    pub fn slot_bytes(&self) -> usize {
        self.n_kv_head * (self.key_head_bytes() + self.value_head_bytes())
    }

    /// Whether queries and keys are rotated before the products.
    pub fn rotates(&self) -> bool {
        self.format == KvFormat::Int8All
    }

    /// Rotate every head of `v` in place (signs, Walsh-Hadamard, 1/sqrt(d)).
    pub fn rotate(&self, v: &mut [f32]) {
        let d = self.head_dim;
        let norm = 1.0 / (d as f32).sqrt();
        for head in v.chunks_exact_mut(d) {
            for (x, s) in head.iter_mut().zip(&self.signs) {
                *x *= s;
            }
            let mut h = 1;
            while h < d {
                for i in (0..d).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, b) = (head[j], head[j + h]);
                        head[j] = a + b;
                        head[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for x in head.iter_mut() {
                *x *= norm;
            }
        }
    }

    /// Store one token's `keys` and `values` (each `n_kv_head * head_dim`,
    /// keys already rotated where the format asks) into `slot`.
    pub fn write(&self, slot: &mut [u8], keys: &[f32], values: &[f32]) {
        let (kb, vb) = (self.key_head_bytes(), self.value_head_bytes());
        let (kpart, vpart) = slot.split_at_mut(self.n_kv_head * kb);
        match self.format {
            KvFormat::F32 => {
                for (d, s) in kpart.chunks_exact_mut(4).zip(keys) {
                    d.copy_from_slice(&s.to_le_bytes());
                }
                for (d, s) in vpart.chunks_exact_mut(4).zip(values) {
                    d.copy_from_slice(&s.to_le_bytes());
                }
            }
            KvFormat::Int8 => {
                for (d, s) in kpart.chunks_exact_mut(2).zip(keys) {
                    d.copy_from_slice(&f32_to_f16_bits(*s).to_le_bytes());
                }
                quantize(vpart, values);
            }
            KvFormat::Int8All => {
                quantize(kpart, keys);
                quantize(vpart, values);
            }
        }
        debug_assert_eq!(vpart.len(), self.n_kv_head * vb);
    }

    /// The product of `q` (one head, rotated where the format asks) with the
    /// key of key/value head `kvh` in `slot`. Reads eight values at a time:
    /// `head_dim` must be a multiple of 8 (`Model` refuses other models).
    #[inline]
    pub fn key_dot(&self, slot: &[u8], kvh: usize, q: &[f32]) -> f32 {
        let kb = self.key_head_bytes();
        let k = &slot[kvh * kb..(kvh + 1) * kb];
        match self.format {
            KvFormat::F32 => {
                let mut acc = [0f32; 8];
                for (qc, kc) in q.chunks_exact(8).zip(k.chunks_exact(32)) {
                    for j in 0..8 {
                        acc[j] += qc[j] * f32::from_le_bytes([kc[4 * j], kc[4 * j + 1], kc[4 * j + 2], kc[4 * j + 3]]);
                    }
                }
                (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
            }
            KvFormat::Int8 => {
                let mut acc = [0f32; 8];
                for (qc, kc) in q.chunks_exact(8).zip(k.chunks_exact(16)) {
                    for j in 0..8 {
                        acc[j] += qc[j] * f16_at(kc, 2 * j);
                    }
                }
                (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
            }
            KvFormat::Int8All => {
                let mut s = 0f32;
                for (qc, blk) in q.chunks_exact(QB).zip(k.chunks_exact(QB_BYTES)) {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    let mut acc = [0f32; 8];
                    for (qq, bb) in qc.chunks_exact(8).zip(blk[4..].chunks_exact(8)) {
                        for j in 0..8 {
                            acc[j] += qq[j] * (bb[j] as i8) as f32;
                        }
                    }
                    s += scale * ((acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7])));
                }
                s
            }
        }
    }

    /// `out += w * value` of key/value head `kvh` in `slot`.
    #[inline]
    pub fn add_value(&self, slot: &[u8], kvh: usize, w: f32, out: &mut [f32]) {
        let (kb, vb) = (self.key_head_bytes(), self.value_head_bytes());
        let base = self.n_kv_head * kb + kvh * vb;
        let v = &slot[base..base + vb];
        match self.format {
            KvFormat::F32 => {
                for (o, c) in out.iter_mut().zip(v.chunks_exact(4)) {
                    *o += w * f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            KvFormat::Int8 | KvFormat::Int8All => {
                for (ob, blk) in out.chunks_exact_mut(QB).zip(v.chunks_exact(QB_BYTES)) {
                    let ws = w * f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    for (o, &b) in ob.iter_mut().zip(&blk[4..]) {
                        *o += ws * (b as i8) as f32;
                    }
                }
            }
        }
    }
}

/// `x` (whole blocks of 32) into int8 blocks in `out`.
fn quantize(out: &mut [u8], x: &[f32]) {
    for (blk, xb) in out.chunks_exact_mut(QB_BYTES).zip(x.chunks_exact(QB)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        blk[..4].copy_from_slice(&scale.to_le_bytes());
        for (q, v) in blk[4..].iter_mut().zip(xb) {
            *q = (v * inv).round() as i8 as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecs(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                // One large outlier per head, as Qwen3's keys have.
                if i % 64 == 3 { 40.0 } else { (s % 2001) as f32 / 1000.0 - 1.0 }
            })
            .collect()
    }

    #[test]
    fn the_rotation_keeps_products_and_lengths() {
        let l = KvLayout::new(KvFormat::Int8All, 2, 64);
        let (a, b) = (vecs(128, 1), vecs(128, 2));
        let (mut ra, mut rb) = (a.clone(), b.clone());
        l.rotate(&mut ra);
        l.rotate(&mut rb);
        for h in 0..2 {
            let r = h * 64..(h + 1) * 64;
            let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
            assert!((dot(&a[r.clone()], &b[r.clone()]) - dot(&ra[r.clone()], &rb[r.clone()])).abs() < 1e-2);
            assert!((dot(&a[r.clone()], &a[r.clone()]) - dot(&ra[r.clone()], &ra[r])).abs() < 1e-1);
        }
    }

    #[test]
    fn every_format_reads_back_what_it_wrote() {
        for format in KvFormat::ALL {
            let l = KvLayout::new(format, 2, 64);
            let (mut keys, values, q) = (vecs(128, 3), vecs(128, 4), vecs(64, 5));
            let mut qr = q.clone();
            if l.rotates() {
                l.rotate(&mut keys);
                l.rotate(&mut qr);
            }
            let mut slot = vec![0u8; l.slot_bytes()];
            l.write(&mut slot, &keys, &values);
            for kvh in 0..2 {
                let want: f32 = q.iter().zip(&vecs(128, 3)[kvh * 64..(kvh + 1) * 64]).map(|(a, b)| a * b).sum();
                let got = l.key_dot(&slot, kvh, &qr);
                let tol = if format == KvFormat::F32 { 1e-3 } else { 0.02 * want.abs().max(10.0) };
                assert!((got - want).abs() < tol, "{format} head {kvh}: {got} vs {want}");
                let mut out = vec![0f32; 64];
                l.add_value(&slot, kvh, 0.5, &mut out);
                for (o, v) in out.iter().zip(&values[kvh * 64..(kvh + 1) * 64]) {
                    assert!((o - 0.5 * v).abs() < 0.5 * 40.0 / 127.0 + 1e-6, "{format}: {o} vs {}", 0.5 * v);
                }
            }
        }
    }

    #[test]
    fn sizes_and_fallbacks() {
        assert_eq!(KvLayout::new(KvFormat::F32, 3, 64).slot_bytes(), 3 * 64 * 8);
        assert_eq!(KvLayout::new(KvFormat::Int8, 3, 64).slot_bytes(), 3 * (128 + 2 * 36));
        assert_eq!(KvLayout::new(KvFormat::Int8All, 3, 64).slot_bytes(), 3 * 4 * 36);
        assert_eq!(KvLayout::new(KvFormat::Int8All, 1, 48).format, KvFormat::F32);
        assert_eq!(KvLayout::new(KvFormat::Int8All, 1, 96).format, KvFormat::Int8);
        assert_eq!(KvFormat::parse("INT8-all"), Some(KvFormat::Int8All));
    }
}
