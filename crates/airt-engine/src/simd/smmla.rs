// The 4-, 5- and 6-bit formats on the i8mm kernel, for batches (see
// `i8mm::rows`): two rows' blocks are decoded to signed bytes with the NEON
// helpers of `neon_ops` (the same values dots.rs multiplies), interleaved
// eight bytes at a time, and multiplied with pairs of inputs by SMMLA. One
// SMMLA gives four integer sums, (row 0, row 1) x (input 0, input 1), so a
// block of 32 values is four SMMLAs per row pair and input pair. For Q6_K the
// two halves of 16 are summed apart, as dots.rs `dot2` does.
//
// Integer sums are exact in any order, so every (sub)block's sum is the
// integer dots.rs computes. The float steps then run in the lanes
// `[r0 x0, r0 x1, r1 x0, r1 x1]`: the row's numbers (scales, mins) as
// `[a, a, b, b]`, the input's (`Q8Pairs`: scales, sums of bytes) as
// `[x0, x1, x0, x1]`, each lane with the operations of dots.rs's one-input
// function, in its order and without fused multiply-adds. So each output
// equals the scalar kernel's to the bit.

use super::neon_ops::*;
use super::{f16p, high_bits, rd_u32, scales_mins_k4};
use crate::i8mm::arm::{smmla, Tile};
use crate::i8mm::Q8Pairs;

type Out<const P: usize> = [[float32x4_t; P]; 2];

/// `$body` four times, with `$i` = 0, 1, 2, 3 (a loop LLVM may keep rolled).
macro_rules! unroll4 {
    ($i:ident, $body:block) => {{
        {
            let $i = 0usize;
            $body
        }
        {
            let $i = 1usize;
            $body
        }
        {
            let $i = 2usize;
            $body
        }
        {
            let $i = 3usize;
            $body
        }
    }};
}

/// Two rows' 32 decoded values (`V`: values 0..16, 16..32) as the four
/// 2x8 byte blocks SMMLA takes: `[a 0..8 | b 0..8]`, `[a 8..16 | b 8..16]`, ...
#[inline(always)]
unsafe fn ilv(a: V, b: V) -> [int8x16_t; 4] {
    let (a0, a1, b0, b1) = (vreinterpretq_s64_u8(a.0), vreinterpretq_s64_u8(a.1), vreinterpretq_s64_u8(b.0), vreinterpretq_s64_u8(b.1));
    [
        vreinterpretq_s8_s64(vzip1q_s64(a0, b0)),
        vreinterpretq_s8_s64(vzip2q_s64(a0, b0)),
        vreinterpretq_s8_s64(vzip1q_s64(a1, b1)),
        vreinterpretq_s8_s64(vzip2q_s64(a1, b1)),
    ]
}

/// A row pair's numbers as lanes `[a, a, b, b]`.
#[inline(always)]
unsafe fn rv(a: f32, b: f32) -> float32x4_t {
    vcombine_f32(vdup_n_f32(a), vdup_n_f32(b))
}

#[inline(always)]
unsafe fn rvi(a: i32, b: i32) -> int32x4_t {
    vcombine_s32(vdup_n_s32(a), vdup_n_s32(b))
}

/// The paired inputs of `Q8Pairs`.
#[derive(Clone, Copy)]
struct Xp {
    q: *const i8,
    d: *const f32,
    s: *const f32,
    n: usize,
}

impl Xp {
    #[inline(always)]
    fn new(x: &Q8Pairs) -> Self {
        Xp { q: x.qs.as_ptr() as *const i8, d: x.d.as_ptr(), s: x.qsum.as_ptr(), n: x.blocks }
    }
    /// Pair p's block b: four 2x8 byte blocks.
    #[inline(always)]
    unsafe fn q(self, p: usize, b: usize) -> [int8x16_t; 4] {
        let base = self.q.add((p * self.n + b) * 64);
        [vld1q_s8(base), vld1q_s8(base.add(16)), vld1q_s8(base.add(32)), vld1q_s8(base.add(48))]
    }
    /// Pair p's block b scales, `[d0, d1, d0, d1]`.
    #[inline(always)]
    unsafe fn d(self, p: usize, b: usize) -> float32x4_t {
        vld1q_f32(self.d.add((p * self.n + b) * 4))
    }
    /// Pair p's block b sums of bytes, `[s0, s1, s0, s1]`, as (exact) floats.
    #[inline(always)]
    unsafe fn s(self, p: usize, b: usize) -> float32x4_t {
        vld1q_f32(self.s.add((p * self.n + b) * 4))
    }
}

/// The integer sums of a row pair's 32 values with an input pair's.
#[inline(always)]
unsafe fn mm(w: &[int8x16_t; 4], x: &[int8x16_t; 4]) -> int32x4_t {
    let a = smmla(smmla(vdupq_n_s32(0), w[0], x[0]), w[1], x[1]);
    smmla(smmla(a, w[2], x[2]), w[3], x[3])
}

/// `mm` for the two halves of 16 values apart.
#[inline(always)]
unsafe fn mm2(w: &[int8x16_t; 4], x: &[int8x16_t; 4]) -> (int32x4_t, int32x4_t) {
    (smmla(smmla(vdupq_n_s32(0), w[0], x[0]), w[1], x[1]), smmla(smmla(vdupq_n_s32(0), w[2], x[2]), w[3], x[3]))
}

#[inline(always)]
unsafe fn zero<const P: usize>() -> Out<P> {
    [[vdupq_n_f32(0.0); P]; 2]
}

/// The formats of 32-value blocks: Q4_0 and Q5_0 (`d * (q - offset)`), Q4_1
/// and Q5_1 (`d * q + m`). One block's decoded values, scale and min.
#[inline(always)]
unsafe fn small<const F: u8>(blk: *const u8) -> (V, f32, f32) {
    match F {
        0 => (sub(nib16(blk.add(2)), 8), f16p(blk), 0.0),
        1 => (nib16(blk.add(4)), f16p(blk), f16p(blk.add(2))),
        2 => {
            let hb = high_bits(rd_u32(blk.add(2)));
            (sub(or(nib16(blk.add(6)), ld(hb.as_ptr() as *const u8)), 16), f16p(blk), 0.0)
        }
        _ => {
            let hb = high_bits(rd_u32(blk.add(4)));
            (or(nib16(blk.add(8)), ld(hb.as_ptr() as *const u8)), f16p(blk), f16p(blk.add(2)))
        }
    }
}

/// Bytes per block of the `small` format F.
const fn small_bytes(f: u8) -> usize {
    match f {
        0 => 18,
        1 => 20,
        2 => 22,
        _ => 24,
    }
}

/// dots.rs `q4_0`/`q5_0` (`s += (d * dx) * isum`) and `q4_1`/`q5_1`
/// (`s += dx * (d * isum + m * xsum)`), per block in order.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,i8mm")]
unsafe fn small_tile<const F: u8, const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> Out<P> {
    let xp = Xp::new(x);
    let bytes = small_bytes(F);
    let with_min = F == 1 || F == 3;
    let mut s = zero::<P>();
    for b in 0..xp.n {
        let mut w = [[vdupq_n_s8(0); 4]; 2];
        let (mut ws, mut wm) = ([vdupq_n_f32(0.0); 2], [vdupq_n_f32(0.0); 2]);
        for rp in 0..2 {
            let (va, da, ma) = small::<F>(rows[2 * rp].add(bytes * b));
            let (vb, db, mb) = small::<F>(rows[2 * rp + 1].add(bytes * b));
            w[rp] = ilv(va, vb);
            ws[rp] = rv(da, db);
            wm[rp] = rv(ma, mb);
        }
        for p in 0..P {
            let (xb, xd) = (xp.q(p0 + p, b), xp.d(p0 + p, b));
            let xs = if with_min { xp.s(p0 + p, b) } else { vdupq_n_f32(0.0) };
            for rp in 0..2 {
                let isum = vcvtq_f32_s32(mm(&w[rp], &xb));
                s[rp][p] = if with_min {
                    vaddq_f32(s[rp][p], vmulq_f32(xd, vaddq_f32(vmulq_f32(ws[rp], isum), vmulq_f32(wm[rp], xs))))
                } else {
                    vaddq_f32(s[rp][p], vmulq_f32(vmulq_f32(ws[rp], xd), isum))
                };
            }
        }
    }
    s
}

/// dots.rs `k4` (Q4_K, and Q5_K with FIVE): per super-block of 256,
/// `sum += d0 * (sc0 * isum0) + d1 * (sc1 * isum1)` and
/// `mins += d0 * (m0 * xsum0) + d1 * (m1 * xsum1)` over the four pairs of
/// sub-blocks, then `s += d * sum - dmin * mins`. One row pair at a time
/// (fewer live registers).
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,i8mm")]
unsafe fn k4_tile<const FIVE: bool, const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> Out<P> {
    let xp = Xp::new(x);
    let bytes = if FIVE { 176 } else { 144 };
    let mut s = zero::<P>();
    let decode = |blk: *const u8, c: usize| -> (V, V) {
        let (qh, qs) = if FIVE { (blk.add(16), blk.add(48)) } else { (blk, blk.add(16)) };
        let (mut lo, mut hi) = nib32(qs.add(32 * c));
        if FIVE {
            lo = or(lo, bit1(qh, 2 * c as u32));
            hi = or(hi, bit1(qh, 2 * c as u32 + 1));
        }
        (lo, hi)
    };
    for sb in 0..xp.n / 8 {
        for rp in 0..2 {
            let (ba, bb) = (rows[2 * rp].add(bytes * sb), rows[2 * rp + 1].add(bytes * sb));
            let ((sca, mna), (scb, mnb)) = (scales_mins_k4(ba.add(4)), scales_mins_k4(bb.add(4)));
            // The two rows' 8 scales and 8 mins as bytes [a 0..8 | b 0..8].
            let both = |a: [u8; 8], b: [u8; 8]| vcombine_u8(vcreate_u8(u64::from_le_bytes(a)), vcreate_u8(u64::from_le_bytes(b)));
            let (sc, mn) = (both(sca, scb), both(mna, mnb));
            let mut sum = [vdupq_n_f32(0.0); P];
            let mut mins = [vdupq_n_f32(0.0); P];
            // A loop: unrolled (constant bit positions for Q5_K) it was
            // slower for both formats on the M3.
            for c in 0..4 {
                let ((la, ha), (lb, hb)) = (decode(ba, c), decode(bb, c));
                let (wl, wh) = (ilv(la, lb), ilv(ha, hb));
                let (sc0, sc1) = (pick(sc, 2 * c), pick(sc, 2 * c + 1));
                let (m0, m1) = (vcvtq_f32_s32(pick(mn, 2 * c)), vcvtq_f32_s32(pick(mn, 2 * c + 1)));
                let i = 8 * sb + 2 * c;
                for p in 0..P {
                    let (d0, d1) = (xp.d(p0 + p, i), xp.d(p0 + p, i + 1));
                    let q0 = vcvtq_f32_s32(vmulq_s32(mm(&wl, &xp.q(p0 + p, i)), sc0));
                    let q1 = vcvtq_f32_s32(vmulq_s32(mm(&wh, &xp.q(p0 + p, i + 1)), sc1));
                    sum[p] = vaddq_f32(sum[p], vaddq_f32(vmulq_f32(d0, q0), vmulq_f32(d1, q1)));
                    // m * xsum in floats is the exact integer (below 2^24).
                    let n0 = vmulq_f32(xp.s(p0 + p, i), m0);
                    let n1 = vmulq_f32(xp.s(p0 + p, i + 1), m1);
                    mins[p] = vaddq_f32(mins[p], vaddq_f32(vmulq_f32(d0, n0), vmulq_f32(d1, n1)));
                }
            }
            let (d, dmin) = (rv(f16p(ba), f16p(bb)), rv(f16p(ba.add(2)), f16p(bb.add(2))));
            for p in 0..P {
                s[rp][p] = vaddq_f32(s[rp][p], vsubq_f32(vmulq_f32(d, sum[p]), vmulq_f32(dmin, mins[p])));
            }
        }
    }
    s
}

/// Byte j of row a and of row b of `t` (`[a 0..8 | b 0..8]`) as the 32-bit
/// lanes `[a, a, b, b]` (TBL: indexes past 15 give zero bytes).
#[inline(always)]
unsafe fn pick(t: uint8x16_t, j: usize) -> int32x4_t {
    static IDX: [[u8; 16]; 8] = {
        let mut t = [[0xff; 16]; 8];
        let mut j = 0;
        while j < 8 {
            t[j][0] = j as u8;
            t[j][4] = j as u8;
            t[j][8] = 8 + j as u8;
            t[j][12] = 8 + j as u8;
            j += 1;
        }
        t
    };
    vreinterpretq_s32_u8(vqtbl1q_u8(t, vld1q_u8(IDX[j].as_ptr())))
}

/// dots.rs `q6_k`: per half block of 16, the sums times their scales added
/// in integers per block of 32 (`sc0 * isum0 + sc1 * isum1`), then
/// `sum += dx * that` over the super-block's 8 blocks and `s += d * sum`.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,i8mm")]
unsafe fn q6_k_tile<const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> Out<P> {
    let xp = Xp::new(x);
    let mut s = zero::<P>();
    // Block g (0..4) of half h of a super-block, its 32 values.
    let decode = |blk: *const u8, h: usize, g: usize| -> V {
        let (ql, qh) = (blk.add(64 * h), blk.add(128 + 32 * h));
        let (lo, hi) = nib32(ql.add(32 * (g & 1)));
        sub(or(if g < 2 { lo } else { hi }, bits2(qh, 2 * g as u32)), 32)
    };
    for sb in 0..xp.n / 8 {
        for rp in 0..2 {
            let (ba, bb) = (rows[2 * rp].add(210 * sb), rows[2 * rp + 1].add(210 * sb));
            let mut sum = [vdupq_n_f32(0.0); P];
            for h in 0..2 {
                let (sa, sbb) = (ba.add(192 + 8 * h) as *const i8, bb.add(192 + 8 * h) as *const i8);
                // Unrolled, so that the bit positions are constants.
                unroll4!(g, {
                    let w = ilv(decode(ba, h, g), decode(bb, h, g));
                    let sc0 = rvi(*sa.add(2 * g) as i32, *sbb.add(2 * g) as i32);
                    let sc1 = rvi(*sa.add(2 * g + 1) as i32, *sbb.add(2 * g + 1) as i32);
                    let i = 8 * sb + 4 * h + g;
                    for p in 0..P {
                        let (a, b) = mm2(&w, &xp.q(p0 + p, i));
                        let q = vaddq_s32(vmulq_s32(a, sc0), vmulq_s32(b, sc1));
                        sum[p] = vaddq_f32(sum[p], vmulq_f32(xp.d(p0 + p, i), vcvtq_f32_s32(q)));
                    }
                });
            }
            let d = rv(f16p(ba.add(208)), f16p(bb.add(208)));
            for p in 0..P {
                s[rp][p] = vaddq_f32(s[rp][p], vmulq_f32(d, sum[p]));
            }
        }
    }
    s
}

macro_rules! tiles {
    ($($name:ident => $f:ident [$($g:tt)*];)*) => {
        $(
            #[allow(non_camel_case_types)]
            pub(crate) struct $name;
            impl Tile for $name {
                #[inline(always)]
                unsafe fn tile<const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> Out<P> {
                    // SAFETY: as `Tile` says.
                    unsafe { $f::<$($g)* P>(rows, x, p0) }
                }
            }
        )*
    };
}

tiles! {
    Q4_0 => small_tile [0,];
    Q4_1 => small_tile [1,];
    Q5_0 => small_tile [2,];
    Q5_1 => small_tile [3,];
    Q4K => k4_tile [false,];
    Q5K => k4_tile [true,];
    Q6K => q6_k_tile [];
}
