//! Integer dot products of quantized rows in the 4-, 5- and 6-bit formats
//! (Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K) against a vector quantized to
//! 8 bits per 32 values (`Q8Vec`). Q8_0 has its own kernels in `quant`.
//!
//! Each format is written once (dots.rs) over a 32-value byte vector and a few
//! helpers, and compiled once per instruction set: `scalar` (plain Rust),
//! `neon` (ARMv8.0, only instructions unkernel's kwemu compiles), `dotprod`
//! (SDOT), `avx2` and `simd128` (WebAssembly SIMD, in modules compiled with
//! `+simd128`). Weights are decoded to small integers in registers
//! (nibbles, plus high bits for Q5 and Q6), multiplied with the input bytes in
//! integers, and scaled per block: for a block with scale d (and min m),
//! `sum = dx * (d * Σ q*qx + m * Σ qx)`.
//!
//! Each format also has a four-input version (`dot_row_x4`, for batches):
//! a block is decoded once, multiplied with four inputs' blocks (`dot4`,
//! `dot2x4`: lane t holds input t's integer sum), and scaled in the four lanes
//! of `I4`/`F4` with the single-input function's float operations in its
//! order, so each input's result is the same to the bit. The lanes are
//! vectors on `dotprod`, `avx2` and `simd128`, and arrays of scalars on
//! `scalar` and `neon` (whose floats stay out of vector registers for kwemu).

use crate::blocks::DType;
use crate::quant::{f16_scale, Kernel, Q8Vec, Q8x4, QK};

/// Byte k of `BITS_10[b]` is 0x10 when bit k of b is set: a Q5 block's 32 high
/// bits become 32 bytes with four lookups.
static BITS_10: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let mut k = 0;
        while k < 8 {
            if b & (1 << k) != 0 {
                t[b] |= 0x10 << (8 * k);
            }
            k += 1;
        }
        b += 1;
    }
    t
};

#[inline(always)]
fn high_bits(qh: u32) -> [u64; 4] {
    [BITS_10[(qh & 0xff) as usize], BITS_10[((qh >> 8) & 0xff) as usize], BITS_10[((qh >> 16) & 0xff) as usize], BITS_10[(qh >> 24) as usize]]
}

/// The 8 scales and 8 mins of a Q4_K or Q5_K block from its 12 scale bytes,
/// in 32-bit integer steps as llama.cpp does (byte-wise code here becomes
/// vector shuffles that unkernel's kwemu does not compile).
#[inline(always)]
unsafe fn scales_mins_k4(p: *const u8) -> ([u8; 8], [u8; 8]) {
    const M1: u32 = 0x3f3f_3f3f;
    const M2: u32 = 0x0f0f_0f0f;
    const M3: u32 = 0x0303_0303;
    let (a, b, c) = (rd_u32(p), rd_u32(p.add(4)), rd_u32(p.add(8)));
    let sc_hi = (c & M2) | (((a >> 6) & M3) << 4);
    let mn_hi = ((c >> 4) & M2) | (((b >> 6) & M3) << 4);
    let (s0, s1, m0, m1) = ((a & M1).to_le_bytes(), sc_hi.to_le_bytes(), (b & M1).to_le_bytes(), mn_hi.to_le_bytes());
    (
        [s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]],
        [m0[0], m0[1], m0[2], m0[3], m1[0], m1[1], m1[2], m1[3]],
    )
}

#[inline(always)]
unsafe fn f16p(p: *const u8) -> f32 {
    f16_scale(u16::from_le((p as *const u16).read_unaligned()))
}

#[inline(always)]
unsafe fn rd_u32(p: *const u8) -> u32 {
    u32::from_le((p as *const u32).read_unaligned())
}

/// Dot product of one row in `dtype` (not Q8_0, F32 or F16) with `x`, on `kernel`
/// (which must be available; `Float` runs the scalar one).
pub fn dot_row(kernel: Kernel, dtype: DType, row: &[u8], x: &Q8Vec) -> f32 {
    let n = x.d.len();
    let blocks = n * QK / dtype.block_values();
    assert!(
        dtype.is_quantized() && dtype != DType::Q8_0 && (n * QK) % dtype.block_values() == 0
            && row.len() == blocks * dtype.block_bytes() && x.qs.len() == n * QK && x.qsum.len() == n,
        "simd::dot_row: {dtype} row of {} bytes against {} values",
        row.len(),
        x.qs.len()
    );
    // SAFETY: lengths checked above; the caller picked an available kernel.
    unsafe {
        match kernel {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => neon::dot_row(dtype, row, x),
            #[cfg(target_arch = "aarch64")]
            Kernel::Dotprod | Kernel::I8mm => dotprod::dot_row(dtype, row, x),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => avx2::dot_row_fast(dtype, row, x),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::Simd128 => simd128::dot_row(dtype, row, x),
            _ => scalar::dot_row(dtype, row, x),
        }
    }
}

/// `dot_row` for the four inputs of `x` at once: each block of weights is
/// decoded once, multiplied with the four inputs' blocks in integers, and the
/// four sums are scaled and added in the lanes of `I4` and `F4` (vectors, or
/// arrays of scalars on `scalar` and `neon`), each lane with the same
/// operations in the same order as `dot_row`, so that every input's result is
/// the same to the bit.
pub fn dot_row_x4(kernel: Kernel, dtype: DType, row: &[u8], x: &Q8x4) -> [f32; 4] {
    let n = x.blocks();
    let blocks = n * QK / dtype.block_values();
    assert!(
        dtype.is_quantized() && dtype != DType::Q8_0 && (n * QK) % dtype.block_values() == 0
            && row.len() == blocks * dtype.block_bytes() && x.holds(n),
        "simd::dot_row_x4: {dtype} row of {} bytes against {} values",
        row.len(),
        n * QK
    );
    // SAFETY: lengths checked above; the caller picked an available kernel.
    unsafe {
        match kernel {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => neon::dot_row_x4(dtype, row, x),
            #[cfg(target_arch = "aarch64")]
            Kernel::Dotprod | Kernel::I8mm => dotprod::dot_row_x4(dtype, row, x),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => avx2::dot_row_x4(dtype, row, x),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::Simd128 => simd128::dot_row_x4(dtype, row, x),
            _ => scalar::dot_row_x4(dtype, row, x),
        }
    }
}

/// Four lanes as arrays, scaled in scalar floats: for `scalar`, and for
/// `neon`, which keeps floating point out of vectors (slow under kwemu).
mod lanes {
    pub(super) type I4 = [i32; 4];
    pub(super) type F4 = [f32; 4];

    #[inline(always)]
    pub(super) fn imul(a: I4, c: i32) -> I4 {
        a.map(|v| v * c)
    }
    #[inline(always)]
    pub(super) fn iadd(a: I4, b: I4) -> I4 {
        core::array::from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    pub(super) unsafe fn ild(p: *const i32) -> I4 {
        (p as *const I4).read_unaligned()
    }
    #[inline(always)]
    pub(super) unsafe fn fld(p: *const f32) -> F4 {
        (p as *const F4).read_unaligned()
    }
    #[inline(always)]
    pub(super) fn fzero() -> F4 {
        [0.0; 4]
    }
    #[inline(always)]
    pub(super) fn cvt(a: I4) -> F4 {
        a.map(|v| v as f32)
    }
    #[inline(always)]
    pub(super) fn fmul(a: F4, b: F4) -> F4 {
        core::array::from_fn(|i| a[i] * b[i])
    }
    #[inline(always)]
    pub(super) fn fmuls(a: F4, c: f32) -> F4 {
        a.map(|v| v * c)
    }
    #[inline(always)]
    pub(super) fn fadd(a: F4, b: F4) -> F4 {
        core::array::from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    pub(super) fn fsub(a: F4, b: F4) -> F4 {
        core::array::from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    pub(super) fn fout(a: F4) -> [f32; 4] {
        a
    }
}

mod scalar {
    use super::lanes::*;
    use super::*;

    macro_rules! kernel {
        ($($item:item)*) => { $( $item )* };
    }

    type V = [u8; 32];

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> V {
        (p as *const V).read_unaligned()
    }
    #[inline(always)]
    unsafe fn nib16(p: *const u8) -> V {
        let mut v = [0u8; 32];
        for i in 0..16 {
            let b = *p.add(i);
            v[i] = b & 15;
            v[i + 16] = b >> 4;
        }
        v
    }
    #[inline(always)]
    unsafe fn nib32(p: *const u8) -> (V, V) {
        let b = ld(p);
        (b.map(|e| e & 15), b.map(|e| e >> 4))
    }
    #[inline(always)]
    fn sub(v: V, c: u8) -> V {
        v.map(|e| e.wrapping_sub(c))
    }
    #[inline(always)]
    fn or(a: V, b: V) -> V {
        core::array::from_fn(|i| a[i] | b[i])
    }
    #[inline(always)]
    unsafe fn bit1(p: *const u8, bit: u32) -> V {
        ld(p).map(|e| ((e >> bit) & 1) << 4)
    }
    #[inline(always)]
    unsafe fn bits2(p: *const u8, shift: u32) -> V {
        ld(p).map(|e| ((e >> shift) & 3) << 4)
    }
    #[inline(always)]
    fn dot(w: V, x: V) -> i32 {
        w.iter().zip(&x).map(|(&a, &b)| (a as i8 as i32) * (b as i8 as i32)).sum()
    }
    #[inline(always)]
    fn dot2(w: V, x: V) -> (i32, i32) {
        let half = |r: core::ops::Range<usize>| r.map(|i| (w[i] as i8 as i32) * (x[i] as i8 as i32)).sum();
        (half(0..16), half(16..32))
    }
    /// `dot` of `w` with the 32 bytes at `off` of each of four inputs
    /// (written out: through a closure, LLVM stops inlining `dot` and
    /// vectorizing it).
    #[inline(always)]
    unsafe fn dot4(w: V, x: &[*const u8; 4], off: usize) -> I4 {
        [dot(w, ld(x[0].add(off))), dot(w, ld(x[1].add(off))), dot(w, ld(x[2].add(off))), dot(w, ld(x[3].add(off)))]
    }
    #[inline(always)]
    unsafe fn dot2x4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
        let (a0, b0) = dot2(w, ld(x[0].add(off)));
        let (a1, b1) = dot2(w, ld(x[1].add(off)));
        let (a2, b2) = dot2(w, ld(x[2].add(off)));
        let (a3, b3) = dot2(w, ld(x[3].add(off)));
        ([a0, a1, a2, a3], [b0, b1, b2, b3])
    }

    include!("dots.rs");
}

/// NEON helpers shared by the `neon` and `dotprod` modules (ARMv8.0 only).
#[cfg(target_arch = "aarch64")]
mod neon_ops {
    pub(super) use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct V(pub uint8x16_t, pub uint8x16_t);

    #[inline(always)]
    pub(super) unsafe fn ld(p: *const u8) -> V {
        V(vld1q_u8(p), vld1q_u8(p.add(16)))
    }
    #[inline(always)]
    pub(super) unsafe fn nib16(p: *const u8) -> V {
        let b = vld1q_u8(p);
        V(vandq_u8(b, vdupq_n_u8(15)), vshrq_n_u8::<4>(b))
    }
    #[inline(always)]
    pub(super) unsafe fn nib32(p: *const u8) -> (V, V) {
        let (a, b) = (vld1q_u8(p), vld1q_u8(p.add(16)));
        let m = vdupq_n_u8(15);
        (V(vandq_u8(a, m), vandq_u8(b, m)), V(vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(b)))
    }
    #[inline(always)]
    pub(super) unsafe fn sub(v: V, c: u8) -> V {
        let c = vdupq_n_u8(c);
        V(vsubq_u8(v.0, c), vsubq_u8(v.1, c))
    }
    #[inline(always)]
    pub(super) unsafe fn or(a: V, b: V) -> V {
        V(vorrq_u8(a.0, b.0), vorrq_u8(a.1, b.1))
    }
    /// `(byte & (1 << bit))` moved to 0x10 (shifts by constants only).
    #[inline(always)]
    unsafe fn to_bit4(a: uint8x16_t, bit: u32) -> uint8x16_t {
        match bit {
            0 => vshlq_n_u8::<4>(a),
            1 => vshlq_n_u8::<3>(a),
            2 => vshlq_n_u8::<2>(a),
            3 => vshlq_n_u8::<1>(a),
            4 => a,
            5 => vshrq_n_u8::<1>(a),
            6 => vshrq_n_u8::<2>(a),
            _ => vshrq_n_u8::<3>(a),
        }
    }
    #[inline(always)]
    pub(super) unsafe fn bit1(p: *const u8, bit: u32) -> V {
        let (q, m) = (ld(p), vdupq_n_u8(1 << bit));
        V(to_bit4(vandq_u8(q.0, m), bit), to_bit4(vandq_u8(q.1, m), bit))
    }
    /// `((byte >> shift) & 3) << 4` for shift 0, 2, 4 or 6.
    #[inline(always)]
    pub(super) unsafe fn bits2(p: *const u8, shift: u32) -> V {
        let (q, m) = (ld(p), vdupq_n_u8(3 << shift));
        let f = |a: uint8x16_t| match shift {
            0 => vshlq_n_u8::<4>(a),
            2 => vshlq_n_u8::<2>(a),
            4 => a,
            _ => vshrq_n_u8::<2>(a),
        };
        V(f(vandq_u8(q.0, m)), f(vandq_u8(q.1, m)))
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::lanes::*;
    use super::neon_ops::*;
    use super::*;

    macro_rules! kernel {
        ($($item:item)*) => { $( #[target_feature(enable = "neon")] $item )* };
    }

    /// Products of 16 bytes as 8 lanes of two products each (at most 2 * 128 * 127).
    #[inline(always)]
    unsafe fn pairs(w: uint8x16_t, x: uint8x16_t) -> int16x8_t {
        let (w, x) = (vreinterpretq_s8_u8(w), vreinterpretq_s8_u8(x));
        vmlal_high_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x)), w, x)
    }

    // The widening reductions are in assembly: from intrinsics LLVM picks
    // SADDLP, which kwemu does not compile.
    kernel! {
        #[inline]
        unsafe fn dot(w: V, x: V) -> i32 {
            let (h0, h1) = (pairs(w.0, x.0), pairs(w.1, x.1));
            let s: i32;
            core::arch::asm!(
                "saddl  {a:v}.4s, {h0:v}.4h, {h1:v}.4h",
                "saddl2 {b:v}.4s, {h0:v}.8h, {h1:v}.8h",
                "add    {a:v}.4s, {a:v}.4s, {b:v}.4s",
                "addv   {a:s}, {a:v}.4s",
                "fmov   {s:w}, {a:s}",
                h0 = in(vreg) h0, h1 = in(vreg) h1, a = out(vreg) _, b = out(vreg) _, s = out(reg) s,
                options(pure, nomem, nostack, preserves_flags)
            );
            s
        }

        #[inline]
        unsafe fn dot2(w: V, x: V) -> (i32, i32) {
            let (h0, h1) = (pairs(w.0, x.0), pairs(w.1, x.1));
            let (s0, s1): (i32, i32);
            // Widening adds with a zero vector (SADDL, which kwemu compiles).
            core::arch::asm!(
                "movi   {z:v}.2d, #0",
                "saddl  {a:v}.4s, {h0:v}.4h, {z:v}.4h",
                "saddl2 {b:v}.4s, {h0:v}.8h, {z:v}.8h",
                "add    {a:v}.4s, {a:v}.4s, {b:v}.4s",
                "addv   {a:s}, {a:v}.4s",
                "fmov   {s0:w}, {a:s}",
                "saddl  {a:v}.4s, {h1:v}.4h, {z:v}.4h",
                "saddl2 {b:v}.4s, {h1:v}.8h, {z:v}.8h",
                "add    {a:v}.4s, {a:v}.4s, {b:v}.4s",
                "addv   {a:s}, {a:v}.4s",
                "fmov   {s1:w}, {a:s}",
                h0 = in(vreg) h0, h1 = in(vreg) h1, a = out(vreg) _, b = out(vreg) _, z = out(vreg) _,
                s0 = out(reg) s0, s1 = out(reg) s1,
                options(pure, nomem, nostack, preserves_flags)
            );
            (s0, s1)
        }

        /// `dot` of `w` with four inputs, the four reductions done together
        /// (`quant::neon::sum4`: SADDL, SADDL2, ADD, then ADDP).
        #[inline]
        unsafe fn dot4(w: V, x: &[*const u8; 4], off: usize) -> I4 {
            let (mut lo, mut hi) = ([vdupq_n_s16(0); 4], [vdupq_n_s16(0); 4]);
            for t in 0..4 {
                let xv = ld(x[t].add(off));
                lo[t] = pairs(w.0, xv.0);
                hi[t] = pairs(w.1, xv.1);
            }
            core::mem::transmute::<int32x4_t, I4>(crate::quant::neon::sum4(lo, hi))
        }

        /// The two halves of `dot4` apart, each widened with a zero vector
        /// (as `dot2` does).
        #[inline]
        unsafe fn dot2x4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
            let (mut lo, mut hi) = ([vdupq_n_s16(0); 4], [vdupq_n_s16(0); 4]);
            for t in 0..4 {
                let xv = ld(x[t].add(off));
                lo[t] = pairs(w.0, xv.0);
                hi[t] = pairs(w.1, xv.1);
            }
            let z = [vdupq_n_s16(0); 4];
            (
                core::mem::transmute::<int32x4_t, I4>(crate::quant::neon::sum4(lo, z)),
                core::mem::transmute::<int32x4_t, I4>(crate::quant::neon::sum4(hi, z)),
            )
        }
    }

    // The float lanes as in `lanes`, each result passed through `scalar_f32`:
    // LLVM would otherwise gather the four lanes' arithmetic into vector
    // instructions, which kwemu runs slowly (this is the kernel that runs
    // under kwemu).
    #[inline(always)]
    fn cvt(a: I4) -> F4 {
        crate::quant::neon::scalar_f32(lanes::cvt(a))
    }
    #[inline(always)]
    fn fmul(a: F4, b: F4) -> F4 {
        crate::quant::neon::scalar_f32(lanes::fmul(a, b))
    }
    #[inline(always)]
    fn fmuls(a: F4, c: f32) -> F4 {
        crate::quant::neon::scalar_f32(lanes::fmuls(a, c))
    }
    #[inline(always)]
    fn fadd(a: F4, b: F4) -> F4 {
        crate::quant::neon::scalar_f32(lanes::fadd(a, b))
    }
    #[inline(always)]
    fn fsub(a: F4, b: F4) -> F4 {
        crate::quant::neon::scalar_f32(lanes::fsub(a, b))
    }

    include!("dots.rs");
}

#[cfg(target_arch = "aarch64")]
mod dotprod {
    use super::neon_ops::*;
    use super::*;

    macro_rules! kernel {
        ($($item:item)*) => { $( #[target_feature(enable = "neon,dotprod")] $item )* };
    }

    type I4 = int32x4_t;
    type F4 = float32x4_t;

    kernel! {
        /// Four groups of four byte products added to each lane (SDOT).
        #[inline]
        unsafe fn sdot(acc: int32x4_t, a: uint8x16_t, b: uint8x16_t) -> int32x4_t {
            let mut r = acc;
            core::arch::asm!(
                "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
                r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
            r
        }

        #[inline]
        unsafe fn dot(w: V, x: V) -> i32 {
            vaddvq_s32(sdot(sdot(vdupq_n_s32(0), w.0, x.0), w.1, x.1))
        }

        #[inline]
        unsafe fn dot2(w: V, x: V) -> (i32, i32) {
            (vaddvq_s32(sdot(vdupq_n_s32(0), w.0, x.0)), vaddvq_s32(sdot(vdupq_n_s32(0), w.1, x.1)))
        }

        /// Lane t: the sum of the lanes of `v[t]` (pairwise adds).
        #[inline]
        unsafe fn sum4(v: [int32x4_t; 4]) -> I4 {
            vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]))
        }
        #[inline]
        unsafe fn dot4(w: V, x: &[*const u8; 4], off: usize) -> I4 {
            sum4(core::array::from_fn(|t| {
                let xv = ld(x[t].add(off));
                sdot(sdot(vdupq_n_s32(0), w.0, xv.0), w.1, xv.1)
            }))
        }
        #[inline]
        unsafe fn dot2x4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
            let xv: [V; 4] = core::array::from_fn(|t| ld(x[t].add(off)));
            (sum4(xv.map(|xv| sdot(vdupq_n_s32(0), w.0, xv.0))), sum4(xv.map(|xv| sdot(vdupq_n_s32(0), w.1, xv.1))))
        }

        // The four lanes in vectors: lane-wise IEEE operations, so each lane
        // gets the results the single-input kernel gets in scalars.
        #[inline]
        unsafe fn imul(a: I4, c: i32) -> I4 {
            vmulq_n_s32(a, c)
        }
        #[inline]
        unsafe fn iadd(a: I4, b: I4) -> I4 {
            vaddq_s32(a, b)
        }
        #[inline]
        unsafe fn ild(p: *const i32) -> I4 {
            vld1q_s32(p)
        }
        #[inline]
        unsafe fn fld(p: *const f32) -> F4 {
            vld1q_f32(p)
        }
        #[inline]
        unsafe fn fzero() -> F4 {
            vdupq_n_f32(0.0)
        }
        #[inline]
        unsafe fn cvt(a: I4) -> F4 {
            vcvtq_f32_s32(a)
        }
        #[inline]
        unsafe fn fmul(a: F4, b: F4) -> F4 {
            vmulq_f32(a, b)
        }
        #[inline]
        unsafe fn fmuls(a: F4, c: f32) -> F4 {
            vmulq_n_f32(a, c)
        }
        #[inline]
        unsafe fn fadd(a: F4, b: F4) -> F4 {
            vaddq_f32(a, b)
        }
        #[inline]
        unsafe fn fsub(a: F4, b: F4) -> F4 {
            vsubq_f32(a, b)
        }
        #[inline]
        unsafe fn fout(a: F4) -> [f32; 4] {
            core::mem::transmute(a)
        }
    }

    include!("dots.rs");
}

/// The formats on the i8mm kernel, for batches (`i8mm::rows`).
#[cfg(target_arch = "aarch64")]
pub(crate) mod smmla {
    include!("smmla.rs");
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    macro_rules! kernel {
        ($($item:item)*) => { $( #[target_feature(enable = "avx2,fma")] $item )* };
    }

    type V = __m256i;
    type I4 = __m128i;
    type F4 = __m128;

    kernel! {
        #[inline]
        unsafe fn ld(p: *const u8) -> V {
            _mm256_loadu_si256(p as *const __m256i)
        }
        #[inline]
        unsafe fn nib16(p: *const u8) -> V {
            let b = _mm_loadu_si128(p as *const __m128i);
            let m = _mm_set1_epi8(15);
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), m), _mm_and_si128(b, m))
        }
        #[inline]
        unsafe fn nib32(p: *const u8) -> (V, V) {
            let (b, m) = (ld(p), _mm256_set1_epi8(15));
            (_mm256_and_si256(b, m), _mm256_and_si256(_mm256_srli_epi16(b, 4), m))
        }
        #[inline]
        unsafe fn sub(v: V, c: u8) -> V {
            _mm256_sub_epi8(v, _mm256_set1_epi8(c as i8))
        }
        #[inline]
        unsafe fn or(a: V, b: V) -> V {
            _mm256_or_si256(a, b)
        }
        #[inline]
        unsafe fn bit1(p: *const u8, bit: u32) -> V {
            let q = _mm256_srl_epi16(ld(p), _mm_cvtsi32_si128(bit as i32));
            _mm256_slli_epi16(_mm256_and_si256(q, _mm256_set1_epi8(1)), 4)
        }
        #[inline]
        unsafe fn bits2(p: *const u8, shift: u32) -> V {
            let q = _mm256_srl_epi16(ld(p), _mm_cvtsi32_si128(shift as i32));
            _mm256_slli_epi16(_mm256_and_si256(q, _mm256_set1_epi8(3)), 4)
        }
        /// Eight lanes of four products each: |x| times w with x's sign, as
        /// unsigned-by-signed pairs (weights here are never -128).
        #[inline]
        unsafe fn sums(w: V, x: V) -> __m256i {
            let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(w, x));
            _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
        }
        #[inline]
        unsafe fn hsum(v: __m128i) -> i32 {
            let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
            let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1));
            _mm_cvtsi128_si32(v)
        }
        #[inline]
        unsafe fn dot(w: V, x: V) -> i32 {
            let s = sums(w, x);
            hsum(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)))
        }
        #[inline]
        unsafe fn dot2(w: V, x: V) -> (i32, i32) {
            let s = sums(w, x);
            (hsum(_mm256_castsi256_si128(s)), hsum(_mm256_extracti128_si256(s, 1)))
        }

        /// `w` with four inputs: lane t of the first result is input t's sum
        /// over the first 16 bytes, of the second over the last 16
        /// (horizontal adds within each 128-bit half).
        #[inline]
        unsafe fn halves4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
            let s: [__m256i; 4] = core::array::from_fn(|t| sums(w, ld(x[t].add(off))));
            let s = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
            (_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1))
        }
        #[inline]
        unsafe fn dot4(w: V, x: &[*const u8; 4], off: usize) -> I4 {
            let (a, b) = halves4(w, x, off);
            _mm_add_epi32(a, b)
        }
        #[inline]
        unsafe fn dot2x4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
            halves4(w, x, off)
        }

        // The four lanes in vectors: lane-wise IEEE operations, so each lane
        // gets the results the single-input kernel gets in scalars.
        #[inline]
        unsafe fn imul(a: I4, c: i32) -> I4 {
            _mm_mullo_epi32(a, _mm_set1_epi32(c))
        }
        #[inline]
        unsafe fn iadd(a: I4, b: I4) -> I4 {
            _mm_add_epi32(a, b)
        }
        #[inline]
        unsafe fn ild(p: *const i32) -> I4 {
            _mm_loadu_si128(p as *const __m128i)
        }
        #[inline]
        unsafe fn fld(p: *const f32) -> F4 {
            _mm_loadu_ps(p)
        }
        #[inline]
        unsafe fn fzero() -> F4 {
            _mm_setzero_ps()
        }
        #[inline]
        unsafe fn cvt(a: I4) -> F4 {
            _mm_cvtepi32_ps(a)
        }
        #[inline]
        unsafe fn fmul(a: F4, b: F4) -> F4 {
            _mm_mul_ps(a, b)
        }
        #[inline]
        unsafe fn fmuls(a: F4, c: f32) -> F4 {
            _mm_mul_ps(a, _mm_set1_ps(c))
        }
        #[inline]
        unsafe fn fadd(a: F4, b: F4) -> F4 {
            _mm_add_ps(a, b)
        }
        #[inline]
        unsafe fn fsub(a: F4, b: F4) -> F4 {
            _mm_sub_ps(a, b)
        }
        #[inline]
        unsafe fn fout(a: F4) -> [f32; 4] {
            core::mem::transmute(a)
        }
    }

    include!("dots.rs");

    // Faster one-input Q4_K, Q5_K and Q6_K. dots.rs sums each block of 32
    // products across the vector to one integer (shuffles and a move out of
    // the vector unit) and only then multiplies it by its sub-block scale;
    // here the scale is applied inside the vector (`sums_scaled`) and four
    // blocks are summed across together (`reduce4`). Integer sums are exact in
    // any order, so every block's scaled sum is the same integer as in
    // dots.rs, and the float operations after it are the same ones in the same
    // order: the result is the same to the bit (and so is the four-input
    // kernel's, which follows dots.rs).
    kernel! {
        /// `dot_row`, with the k-quant formats on the faster paths below.
        #[inline]
        pub(super) unsafe fn dot_row_fast(dtype: DType, row: &[u8], x: &Q8Vec) -> f32 {
            match dtype {
                DType::Q4K => k4_fast::<false>(row, x),
                DType::Q5K => k4_fast::<true>(row, x),
                DType::Q6K => q6_k_fast(row, x),
                _ => dot_row(dtype, row, x),
            }
        }

        /// `sums` with the first 16 bytes' products times `s0` and the last
        /// 16's times `s1`: the eight lanes add up to s0 * (first half's sum)
        /// + s1 * (second half's). Each 16-bit pair is at most 2 * 127 * 32,
        /// so with |s| <= 128 every lane fits easily.
        #[inline]
        unsafe fn sums_scaled(w: V, x: V, s0: i16, s1: i16) -> __m256i {
            let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(w, x));
            _mm256_madd_epi16(pairs, _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0)))
        }

        /// The sum of each vector's eight lanes, for four vectors at once.
        #[inline]
        unsafe fn reduce4(a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> [i32; 4] {
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            core::mem::transmute(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)))
        }

        /// dots.rs `k4`, with the integer sums of a super-block's 8 sub-blocks
        /// scaled and summed in vectors.
        #[inline(never)]
        unsafe fn k4_fast<const FIVE: bool>(row: &[u8], x: &Q8Vec) -> f32 {
            let (r, xq, xd, xs) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr(), x.qsum.as_ptr());
            let bytes = if FIVE { 176 } else { 144 };
            let mut s = 0f32;
            for sb in 0..x.d.len() / 8 {
                let blk = r.add(bytes * sb);
                let (scales, min_q) = scales_mins_k4(blk.add(4));
                let (qh, qs) = if FIVE { (blk.add(16), blk.add(48)) } else { (blk, blk.add(16)) };
                let xb = xq.add(32 * 8 * sb);
                let mut v = [_mm256_setzero_si256(); 8];
                for c in 0..4 {
                    let (mut lo, mut hi) = nib32(qs.add(32 * c));
                    if FIVE {
                        lo = or(lo, bit1(qh, 2 * c as u32));
                        hi = or(hi, bit1(qh, 2 * c as u32 + 1));
                    }
                    let (sl, sh) = (scales[2 * c] as i16, scales[2 * c + 1] as i16);
                    v[2 * c] = sums_scaled(lo, ld(xb.add(64 * c)), sl, sl);
                    v[2 * c + 1] = sums_scaled(hi, ld(xb.add(64 * c + 32)), sh, sh);
                }
                let t01 = reduce4(v[0], v[1], v[2], v[3]);
                let t23 = reduce4(v[4], v[5], v[6], v[7]);
                let t = [t01[0], t01[1], t01[2], t01[3], t23[0], t23[1], t23[2], t23[3]];
                let (mut sum, mut mins) = (0f32, 0f32);
                for c in 0..4 {
                    let i = 8 * sb + 2 * c;
                    let (d0, d1) = (*xd.add(i), *xd.add(i + 1));
                    sum += d0 * t[2 * c] as f32 + d1 * t[2 * c + 1] as f32;
                    mins += d0 * (min_q[2 * c] as i32 * *xs.add(i)) as f32 + d1 * (min_q[2 * c + 1] as i32 * *xs.add(i + 1)) as f32;
                }
                s += f16p(blk) * sum - f16p(blk.add(2)) * mins;
            }
            s
        }

        /// dots.rs `q6_k`, with each half super-block's four blocks scaled and
        /// summed in vectors.
        #[inline(never)]
        unsafe fn q6_k_fast(row: &[u8], x: &Q8Vec) -> f32 {
            let (r, xq, xd) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr());
            let mut s = 0f32;
            for sb in 0..x.d.len() / 8 {
                let blk = r.add(210 * sb);
                // Ask for the super-block 8 ahead (1680 bytes: the next row's
                // first, at the end of a 2048-value row). Each block is read
                // back and forth (ql, qh, scales, then ql again), which the
                // Intel hardware prefetcher follows poorly: from memory, Q6_K
                // ran at half the speed it reaches in cache, Q8_0 and Q4_K at
                // three quarters. Prefetching past the end is harmless.
                let ahead = blk.wrapping_add(210 * 8) as *const i8;
                _mm_prefetch::<_MM_HINT_T0>(ahead);
                _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64));
                _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(128));
                _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(192));
                _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(209));
                let mut sum = 0f32;
                for h in 0..2 {
                    let (ql, qh, sc) = (blk.add(64 * h), blk.add(128 + 32 * h), blk.add(192 + 8 * h) as *const i8);
                    let (lo_a, hi_a) = nib32(ql);
                    let (lo_b, hi_b) = nib32(ql.add(32));
                    let i0 = 8 * sb + 4 * h;
                    let xb = xq.add(32 * i0);
                    let (s0, s1, s2, s3) = (*sc as i16, *sc.add(1) as i16, *sc.add(2) as i16, *sc.add(3) as i16);
                    let (s4, s5, s6, s7) = (*sc.add(4) as i16, *sc.add(5) as i16, *sc.add(6) as i16, *sc.add(7) as i16);
                    let t = reduce4(
                        sums_scaled(sub(or(lo_a, bits2(qh, 0)), 32), ld(xb), s0, s1),
                        sums_scaled(sub(or(lo_b, bits2(qh, 2)), 32), ld(xb.add(32)), s2, s3),
                        sums_scaled(sub(or(hi_a, bits2(qh, 4)), 32), ld(xb.add(64)), s4, s5),
                        sums_scaled(sub(or(hi_b, bits2(qh, 6)), 32), ld(xb.add(96)), s6, s7),
                    );
                    for (g, &tg) in t.iter().enumerate() {
                        sum += *xd.add(i0 + g) * tg as f32;
                    }
                }
                s += f16p(blk.add(208)) * sum;
            }
            s
        }
    }

    /// The faster paths and dots.rs on the same row, for the test.
    #[cfg(test)]
    pub(super) fn fast_matches_dots(dtype: DType, row: &[u8], x: &Q8Vec) -> (f32, f32) {
        // SAFETY: the test checks the lengths through simd::dot_row first, and AVX2 + FMA are available.
        unsafe { (dot_row_fast(dtype, row, x), dot_row(dtype, row, x)) }
    }
}

/// WebAssembly SIMD. Only compiled when the whole module is built with
/// simd128 (WebAssembly cannot test for it at run time: an engine without it
/// rejects the module), so the helpers need no target-feature attributes.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::*;
    use core::arch::wasm32::*;

    macro_rules! kernel {
        ($($item:item)*) => { $( $item )* };
    }

    #[derive(Clone, Copy)]
    struct V(v128, v128);
    type I4 = v128;
    type F4 = v128;

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> V {
        // SAFETY: the caller hands 32 readable bytes; wasm loads may be unaligned.
        unsafe { V(v128_load(p as *const v128), v128_load(p.add(16) as *const v128)) }
    }
    #[inline(always)]
    unsafe fn nib16(p: *const u8) -> V {
        // SAFETY: as for `ld`, 16 bytes.
        let b = unsafe { v128_load(p as *const v128) };
        V(v128_and(b, u8x16_splat(15)), u8x16_shr(b, 4))
    }
    #[inline(always)]
    unsafe fn nib32(p: *const u8) -> (V, V) {
        // SAFETY: as for `ld`.
        let q = unsafe { ld(p) };
        let m = u8x16_splat(15);
        (V(v128_and(q.0, m), v128_and(q.1, m)), V(u8x16_shr(q.0, 4), u8x16_shr(q.1, 4)))
    }
    #[inline(always)]
    fn sub(v: V, c: u8) -> V {
        let c = u8x16_splat(c);
        V(u8x16_sub(v.0, c), u8x16_sub(v.1, c))
    }
    #[inline(always)]
    fn or(a: V, b: V) -> V {
        V(v128_or(a.0, b.0), v128_or(a.1, b.1))
    }
    /// `((byte >> shift) & mask) << 4` for each byte.
    #[inline(always)]
    fn field4(a: v128, shift: u32, mask: u8) -> v128 {
        u8x16_shl(v128_and(u8x16_shr(a, shift), u8x16_splat(mask)), 4)
    }
    #[inline(always)]
    unsafe fn bit1(p: *const u8, bit: u32) -> V {
        // SAFETY: as for `ld`.
        let q = unsafe { ld(p) };
        V(field4(q.0, bit, 1), field4(q.1, bit, 1))
    }
    #[inline(always)]
    unsafe fn bits2(p: *const u8, shift: u32) -> V {
        // SAFETY: as for `ld`.
        let q = unsafe { ld(p) };
        V(field4(q.0, shift, 3), field4(q.1, shift, 3))
    }
    /// 16 byte products as 8 lanes of two products each, in 16 bits.
    #[inline(always)]
    fn pairs(w: v128, x: v128) -> v128 {
        i16x8_add(i16x8_extmul_low_i8x16(w, x), i16x8_extmul_high_i8x16(w, x))
    }
    #[inline(always)]
    fn hsum(v: v128) -> i32 {
        let v = i32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        let v = i32x4_add(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
        i32x4_extract_lane::<0>(v)
    }
    /// The weights in these formats are at most 32 in size (a nibble, a
    /// nibble with one or two high bits, or such a value minus its offset) and
    /// input bytes at most 127, so the 16-bit lanes can add all four products
    /// they receive here: 4 * 32 * 127 = 16256.
    #[inline(always)]
    fn dot(w: V, x: V) -> i32 {
        hsum(i32x4_extadd_pairwise_i16x8(i16x8_add(pairs(w.0, x.0), pairs(w.1, x.1))))
    }
    #[inline(always)]
    fn dot2(w: V, x: V) -> (i32, i32) {
        (hsum(i32x4_extadd_pairwise_i16x8(pairs(w.0, x.0))), hsum(i32x4_extadd_pairwise_i16x8(pairs(w.1, x.1))))
    }
    /// `dot` of `w` with four inputs, lane t input t's sum (`quant::simd128::sum4`).
    #[inline(always)]
    unsafe fn dot4(w: V, x: &[*const u8; 4], off: usize) -> I4 {
        crate::quant::simd128::sum4(core::array::from_fn(|t| {
            // SAFETY: the caller hands four inputs with 32 bytes at `off`.
            let xv = unsafe { ld(x[t].add(off)) };
            i32x4_extadd_pairwise_i16x8(i16x8_add(pairs(w.0, xv.0), pairs(w.1, xv.1)))
        }))
    }
    #[inline(always)]
    unsafe fn dot2x4(w: V, x: &[*const u8; 4], off: usize) -> (I4, I4) {
        // SAFETY: as for `dot4`.
        let xv: [V; 4] = core::array::from_fn(|t| unsafe { ld(x[t].add(off)) });
        (
            crate::quant::simd128::sum4(xv.map(|xv| i32x4_extadd_pairwise_i16x8(pairs(w.0, xv.0)))),
            crate::quant::simd128::sum4(xv.map(|xv| i32x4_extadd_pairwise_i16x8(pairs(w.1, xv.1)))),
        )
    }

    // The four lanes in vectors: lane-wise IEEE operations, so each lane gets
    // the results the single-input kernel gets in scalars.
    #[inline(always)]
    fn imul(a: I4, c: i32) -> I4 {
        i32x4_mul(a, i32x4_splat(c))
    }
    #[inline(always)]
    fn iadd(a: I4, b: I4) -> I4 {
        i32x4_add(a, b)
    }
    #[inline(always)]
    unsafe fn ild(p: *const i32) -> I4 {
        // SAFETY: the caller hands four readable values.
        unsafe { v128_load(p as *const v128) }
    }
    #[inline(always)]
    unsafe fn fld(p: *const f32) -> F4 {
        // SAFETY: the caller hands four readable values.
        unsafe { v128_load(p as *const v128) }
    }
    #[inline(always)]
    fn fzero() -> F4 {
        f32x4_splat(0.0)
    }
    #[inline(always)]
    fn cvt(a: I4) -> F4 {
        f32x4_convert_i32x4(a)
    }
    #[inline(always)]
    fn fmul(a: F4, b: F4) -> F4 {
        f32x4_mul(a, b)
    }
    #[inline(always)]
    fn fmuls(a: F4, c: f32) -> F4 {
        f32x4_mul(a, f32x4_splat(c))
    }
    #[inline(always)]
    fn fadd(a: F4, b: F4) -> F4 {
        f32x4_add(a, b)
    }
    #[inline(always)]
    fn fsub(a: F4, b: F4) -> F4 {
        f32x4_sub(a, b)
    }
    #[inline(always)]
    fn fout(a: F4) -> [f32; 4] {
        [f32x4_extract_lane::<0>(a), f32x4_extract_lane::<1>(a), f32x4_extract_lane::<2>(a), f32x4_extract_lane::<3>(a)]
    }

    include!("dots.rs");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::dequant_block;
    use crate::quant::f32_to_f16_bits;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// A row of random blocks, with sane f16 scales where the format has them.
    fn random_row(dtype: DType, values: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut row = Vec::new();
        for _ in 0..values / dtype.block_values() {
            let start = row.len();
            row.extend((0..dtype.block_bytes()).map(|_| next() as u8));
            let mut f16 = |at: usize, v: f32| row[start + at..start + at + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            let s = 0.002 + (next() % 1000) as f32 * 2e-5;
            match dtype {
                DType::Q4_0 | DType::Q5_0 | DType::Q8_0 => f16(0, s),
                DType::Q4_1 | DType::Q5_1 => {
                    f16(0, s);
                    f16(2, -0.1 + (next() % 100) as f32 * 1e-3);
                }
                DType::Q4K | DType::Q5K => {
                    f16(0, s * 0.1);
                    f16(2, s * 0.05);
                }
                DType::Q6K => f16(208, s * 0.1),
                _ => unreachable!(),
            }
        }
        row
    }

    #[test]
    fn k4_scales_match_the_reference_decoder() {
        let mut next = rng(5);
        for _ in 0..1000 {
            let q: Vec<u8> = (0..12).map(|_| next() as u8).collect();
            // SAFETY: q holds 12 bytes.
            let (sc, mn) = unsafe { scales_mins_k4(q.as_ptr()) };
            for j in 0..8 {
                assert_eq!((sc[j], mn[j]), crate::blocks::scale_min_k4(j, &q), "{q:?} sub-block {j}");
            }
        }
    }

    #[test]
    fn every_kernel_matches_the_decoded_weights() {
        let mut next = rng(99);
        for dtype in [DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q4K, DType::Q5K, DType::Q6K] {
            for values in [256, 512, 1536] {
                let row = random_row(dtype, values, &mut next);
                let x: Vec<f32> = (0..values).map(|i| if i % 11 == 0 { 3.0 } else { (next() % 2001) as f32 / 500.0 - 2.0 }).collect();
                let mut q = Q8Vec::new();
                q.quantize(&x);
                // Reference: decoded weights times the quantized input, in f64.
                let mut w = vec![0f32; values];
                for (blk, out) in row.chunks_exact(dtype.block_bytes()).zip(w.chunks_exact_mut(dtype.block_values())) {
                    dequant_block(dtype, blk, out);
                }
                let (mut want, mut norm) = (0f64, 0f64);
                for (i, &wv) in w.iter().enumerate() {
                    let xv = q.qs[i] as f64 * q.d[i / QK] as f64;
                    want += wv as f64 * xv;
                    norm += (wv as f64 * xv).abs();
                }
                for k in Kernel::ALL {
                    if k == Kernel::Float || !k.available() {
                        continue;
                    }
                    let got = dot_row(k, dtype, &row, &q) as f64;
                    assert!((got - want).abs() <= 1e-5 * norm + 1e-6, "{dtype} {k} on {values} values: {got} vs {want} (scale {norm})");
                }
            }
        }
    }

    /// Random inputs, quantized; every few values at the extremes (+-127).
    fn random_inputs(n: usize, values: usize, next: &mut impl FnMut() -> u64) -> Vec<Q8Vec> {
        (0..n)
            .map(|t| {
                let x: Vec<f32> = (0..values).map(|i| if (i + t) % 13 == 0 { -4.0 } else { (next() % 4001) as f32 / 1000.0 - 2.0 }).collect();
                let mut q = Q8Vec::new();
                q.quantize(&x);
                q
            })
            .collect()
    }

    /// The AVX2 one-input k-quant paths give dots.rs's results to the bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_fast_k_quants_match_the_shared_code_to_the_bit() {
        if !Kernel::Avx2.available() {
            return;
        }
        let mut next = rng(23);
        for dtype in [DType::Q4K, DType::Q5K, DType::Q6K] {
            for values in [256, 512, 2048] {
                for x in random_inputs(5, values, &mut next) {
                    let row = random_row(dtype, values, &mut next);
                    let _ = dot_row(Kernel::Avx2, dtype, &row, &x); // checks the lengths
                    let (fast, shared) = avx2::fast_matches_dots(dtype, &row, &x);
                    assert_eq!(fast.to_bits(), shared.to_bits(), "{dtype}, {values} values: {fast} vs {shared}");
                }
            }
        }
    }

    #[test]
    fn every_kernel_gives_a_batch_the_single_input_results_to_the_bit() {
        let mut next = rng(17);
        for dtype in [DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q4K, DType::Q5K, DType::Q6K] {
            for values in [256, 768] {
                let row = random_row(dtype, values, &mut next);
                for n in 1..=9 {
                    let xs = random_inputs(n, values, &mut next);
                    let batch = crate::quant::Q8Batch::new(&xs);
                    for k in Kernel::ALL {
                        if !k.available() {
                            continue;
                        }
                        let mut got = vec![f32::NAN; n];
                        batch.dot_row(k, dtype, &row, |t, v| got[t] = v);
                        for (t, x) in xs.iter().enumerate() {
                            let want = dot_row(k, dtype, &row, x);
                            assert_eq!(got[t].to_bits(), want.to_bits(), "{dtype} {k}, {values} values, input {t} of {n}: {} vs {want}", got[t]);
                        }
                    }
                }
            }
        }
    }
}
