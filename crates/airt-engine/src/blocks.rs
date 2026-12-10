//! Weight formats as GGML stores them, and their decoding to f32 (the
//! reference that the integer kernels in `quant` and `simd` are tested
//! against). Layouts follow ggml-quants.c:
//!
//! | format | values/block | bytes | value                                          |
//! |--------|--------------|-------|------------------------------------------------|
//! | Q4_0   | 32           | 18    | d * (q4 - 8)                                   |
//! | Q4_1   | 32           | 20    | d * q4 + m                                     |
//! | Q5_0   | 32           | 22    | d * (q5 - 16)                                  |
//! | Q5_1   | 32           | 24    | d * q5 + m                                     |
//! | Q8_0   | 32           | 34    | d * q8                                         |
//! | Q4_K   | 256          | 144   | d * sc[j] * q4 - dmin * m[j], 8 sub-blocks of 32 |
//! | Q5_K   | 256          | 176   | d * sc[j] * q5 - dmin * m[j], 8 sub-blocks of 32 |
//! | Q6_K   | 256          | 210   | d * sc[j] * (q6 - 32), 16 sub-blocks of 16       |

use crate::quant::f16_scale;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl DType {
    pub const ALL: [DType; 10] = [DType::F32, DType::F16, DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q8_0, DType::Q4K, DType::Q5K, DType::Q6K];

    /// The format of GGML type id `t`, if supported.
    pub fn from_ggml(t: u32) -> Option<DType> {
        Some(match t {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            3 => DType::Q4_1,
            6 => DType::Q5_0,
            7 => DType::Q5_1,
            8 => DType::Q8_0,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::Q4_0 => "Q4_0",
            DType::Q4_1 => "Q4_1",
            DType::Q5_0 => "Q5_0",
            DType::Q5_1 => "Q5_1",
            DType::Q8_0 => "Q8_0",
            DType::Q4K => "Q4_K",
            DType::Q5K => "Q5_K",
            DType::Q6K => "Q6_K",
        }
    }

    pub fn block_values(self) -> usize {
        match self {
            DType::F32 | DType::F16 => 1,
            DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Q8_0 => 32,
            DType::Q4K | DType::Q5K | DType::Q6K => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::Q4_0 => 18,
            DType::Q4_1 => 20,
            DType::Q5_0 => 22,
            DType::Q5_1 => 24,
            DType::Q8_0 => 34,
            DType::Q4K => 144,
            DType::Q5K => 176,
            DType::Q6K => 210,
        }
    }

    /// Stored in blocks with scales (everything but F32 and F16).
    pub fn is_quantized(self) -> bool {
        !matches!(self, DType::F32 | DType::F16)
    }

    /// Bytes of a row of `cols` values, if `cols` is whole blocks.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        if !cols.is_multiple_of(self.block_values()) {
            return None;
        }
        (cols / self.block_values()).checked_mul(self.block_bytes())
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[inline(always)]
pub(crate) fn f16_at(b: &[u8], i: usize) -> f32 {
    f16_scale(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Sub-block `j` (0..8) scale and min of a Q4_K or Q5_K block, from its 12
/// scale bytes (6 bits each).
#[inline(always)]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Decode one block of a quantized format (`blk` is `block_bytes` long, `out`
/// `block_values` long).
pub fn dequant_block(dtype: DType, blk: &[u8], out: &mut [f32]) {
    match dtype {
        DType::F32 => out[0] = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]),
        DType::F16 => out[0] = f16_at(blk, 0),
        DType::Q4_0 => {
            let d = f16_at(blk, 0);
            for j in 0..16 {
                out[j] = d * ((blk[2 + j] & 0xf) as i32 - 8) as f32;
                out[j + 16] = d * ((blk[2 + j] >> 4) as i32 - 8) as f32;
            }
        }
        DType::Q4_1 => {
            let (d, m) = (f16_at(blk, 0), f16_at(blk, 2));
            for j in 0..16 {
                out[j] = d * (blk[4 + j] & 0xf) as f32 + m;
                out[j + 16] = d * (blk[4 + j] >> 4) as f32 + m;
            }
        }
        DType::Q5_0 | DType::Q5_1 => {
            let (d, m, qh_at) = if dtype == DType::Q5_0 { (f16_at(blk, 0), 0.0, 2) } else { (f16_at(blk, 0), f16_at(blk, 2), 4) };
            let qh = u32::from_le_bytes([blk[qh_at], blk[qh_at + 1], blk[qh_at + 2], blk[qh_at + 3]]);
            let qs = &blk[qh_at + 4..qh_at + 20];
            let off = if dtype == DType::Q5_0 { 16 } else { 0 };
            for j in 0..16 {
                let lo = ((qs[j] & 0xf) as u32 | (((qh >> j) & 1) << 4)) as i32 - off;
                let hi = ((qs[j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - off;
                out[j] = d * lo as f32 + m;
                out[j + 16] = d * hi as f32 + m;
            }
        }
        DType::Q8_0 => {
            let d = f16_at(blk, 0);
            for j in 0..32 {
                out[j] = d * (blk[2 + j] as i8) as f32;
            }
        }
        DType::Q4K | DType::Q5K => {
            let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
            let sc = &blk[4..16];
            let (qh, qs) = if dtype == DType::Q5K { (&blk[16..48], &blk[48..176]) } else { (&blk[0..0], &blk[16..144]) };
            for c in 0..4 {
                let (s0, m0) = scale_min_k4(2 * c, sc);
                let (s1, m1) = scale_min_k4(2 * c + 1, sc);
                let q = &qs[32 * c..32 * c + 32];
                for l in 0..32 {
                    let (mut lo, mut hi) = ((q[l] & 0xf) as u32, (q[l] >> 4) as u32);
                    if dtype == DType::Q5K {
                        lo |= ((qh[l] as u32 >> (2 * c)) & 1) << 4;
                        hi |= ((qh[l] as u32 >> (2 * c + 1)) & 1) << 4;
                    }
                    out[64 * c + l] = d * s0 as f32 * lo as f32 - dmin * m0 as f32;
                    out[64 * c + 32 + l] = d * s1 as f32 * hi as f32 - dmin * m1 as f32;
                }
            }
        }
        DType::Q6K => {
            let d = f16_at(blk, 208);
            for h in 0..2 {
                let ql = &blk[64 * h..64 * h + 64];
                let qh = &blk[128 + 32 * h..128 + 32 * h + 32];
                let sc = &blk[192 + 8 * h..192 + 8 * h + 8];
                let y = &mut out[128 * h..128 * h + 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
    }
}
