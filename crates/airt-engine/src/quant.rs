//! Integer matrix-vector kernels for Q8_0 weights.
//!
//! The input vector is quantized once per matrix-vector product the way
//! llama.cpp does it: blocks of 32 values, each a scale `d = max|x| / 127` and
//! 32 signed bytes `round(x / d)`. A row's dot product is then, per block, an
//! integer sum of 32 byte products times the two scales.
//!
//! One kernel is chosen when a model is opened, from what the CPU can run:
//!
//! | kernel    | where                                   | per 32 weights |
//! |-----------|-----------------------------------------|----------------|
//! | `dotprod` | arm64 with SDOT (Pi 5, Jetson Orin, M1+) | 2 dot products |
//! | `neon`    | any arm64 (Pi 4), and unkernel's kwemu  | widening multiply-adds |
//! | `avx2`    | x86-64 with AVX2 and FMA (2013+)        | 1 multiply-add pair |
//! | `simd128` | WebAssembly built with `+simd128`       | 4 widening multiplies |
//! | `scalar`  | anything else                           | plain Rust     |
//! | `float`   | the old reference: weights times f32    | no quantized input |
//!
//! `AIRT_KERNEL=float|scalar|neon|dotprod|avx2|simd128` picks one by name
//! (for tests and comparisons); a kernel the CPU cannot run is refused and the
//! best one is used. WebAssembly has no run-time feature detection: a module
//! that uses SIMD instructions does not load at all where they are missing, so
//! `simd128` exists only in modules compiled with `-C target-feature=+simd128`. The `neon` kernel only uses instructions that kwemu, unkernel's
//! arm64 emulator, compiles to WebAssembly (SMULL/SMLAL, SXTL, ADD, ADDV),
//! so the same binary is fast there and on hardware.

use std::fmt;

/// Values per Q8_0 block.
pub const QK: usize = 32;
/// Bytes per Q8_0 block: an f16 scale, then 32 signed bytes.
pub const Q8_BLOCK_BYTES: usize = 2 + QK;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Float,
    Scalar,
    Neon,
    Dotprod,
    Avx2,
    Simd128,
}

impl Kernel {
    pub const ALL: [Kernel; 6] = [Kernel::Float, Kernel::Scalar, Kernel::Neon, Kernel::Dotprod, Kernel::Avx2, Kernel::Simd128];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Float => "float",
            Kernel::Scalar => "scalar",
            Kernel::Neon => "neon",
            Kernel::Dotprod => "dotprod",
            Kernel::Avx2 => "avx2",
            Kernel::Simd128 => "simd128",
        }
    }

    pub fn parse(s: &str) -> Option<Kernel> {
        Self::ALL.into_iter().find(|k| k.name().eq_ignore_ascii_case(s.trim()))
    }

    /// Whether this CPU can run the kernel.
    pub fn available(self) -> bool {
        match self {
            Kernel::Float | Kernel::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Kernel::Dotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            // Fixed when the module is compiled (see the module comment).
            Kernel::Simd128 => cfg!(all(target_arch = "wasm32", target_feature = "simd128")),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// The fastest kernel this CPU can run.
    pub fn best() -> Kernel {
        [Kernel::Dotprod, Kernel::Avx2, Kernel::Simd128, Kernel::Neon].into_iter().find(|k| k.available()).unwrap_or(Kernel::Scalar)
    }

    /// `AIRT_KERNEL` if it names a kernel this CPU can run, else the best one.
    pub fn from_env() -> Kernel {
        match std::env::var("AIRT_KERNEL").ok().as_deref().and_then(Kernel::parse) {
            Some(k) if k.available() => k,
            _ => Kernel::best(),
        }
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An f16 bit pattern as f32, without branches: exact for every finite value
/// (normal and subnormal). Infinities and NaNs come out as large finite
/// numbers, which a block scale never is.
#[inline(always)]
pub fn f16_scale(h: u16) -> f32 {
    // The f16 exponent and fraction, moved to f32's places, are the value
    // divided by 2^112; one exact multiplication puts it back.
    let mag = f32::from_bits(((h & 0x7fff) as u32) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(mag.to_bits() | (((h & 0x8000) as u32) << 16))
}

/// f32 to the nearest f16 (ties to even), as bits.
pub fn f32_to_f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let a = x & 0x7fff_ffff;
    if a >= 0x4780_0000 {
        // 65536 or more, infinity, NaN.
        return sign | if a > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
    }
    if a < 0x3880_0000 {
        // Below 2^-14: an f16 subnormal (or zero), counted in steps of 2^-24.
        return sign | (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u16;
    }
    let e = a - 0x3800_0000;
    sign | ((e + 0x0fff + ((e >> 13) & 1)) >> 13) as u16
}

/// A vector quantized to Q8_0: `qs[i] ~ x[i] / d[i / 32]`, every `qs` in
/// -127..=127, and each block's sum of `qs` (for formats with a min or offset).
#[derive(Debug, Default, Clone)]
pub struct Q8Vec {
    pub qs: Vec<i8>,
    pub d: Vec<f32>,
    pub qsum: Vec<i32>,
}

impl Q8Vec {
    pub fn new() -> Self {
        Self::default()
    }

    /// Quantize `x` (its length a multiple of 32), as llama.cpp does: the scale
    /// is stored rounded to f16, the bytes are rounded with the unrounded one.
    pub fn quantize(&mut self, x: &[f32]) {
        assert!(x.len() % QK == 0, "Q8Vec::quantize: length {} is not a multiple of {QK}", x.len());
        self.qs.resize(x.len(), 0);
        self.d.resize(x.len() / QK, 0.0);
        self.qsum.resize(x.len() / QK, 0);
        for (((xb, qb), d), sum) in x.chunks_exact(QK).zip(self.qs.chunks_exact_mut(QK)).zip(self.d.iter_mut()).zip(self.qsum.iter_mut()) {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            for (q, v) in qb.iter_mut().zip(xb) {
                *q = (v * inv).round_ties_even() as i8;
            }
            *d = f16_scale(f32_to_f16_bits(scale));
            *sum = qb.iter().map(|&q| q as i32).sum();
        }
    }

    pub fn len(&self) -> usize {
        self.qs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qs.is_empty()
    }
}

/// Dot product of one Q8_0 row (`row.len() / 34` blocks) with a quantized
/// vector of the same length, using `kernel` (which must be available, and
/// not `Float`).
#[inline]
pub fn dot_q8(kernel: Kernel, row: &[u8], x: &Q8Vec) -> f32 {
    let n = row.len() / Q8_BLOCK_BYTES;
    assert!(row.len() == n * Q8_BLOCK_BYTES && x.qs.len() == n * QK && x.d.len() == n, "dot_q8 shape");
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; NEON is part of every arm64 CPU.
        Kernel::Neon => unsafe { neon::dot(row, &x.qs, &x.d) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; the caller chose an available kernel.
        Kernel::Dotprod => unsafe { neon::dot_sdot(row, &x.qs, &x.d) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: lengths checked above; the caller chose an available kernel.
        Kernel::Avx2 => unsafe { avx2::dot(row, &x.qs, &x.d) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: lengths checked above; the module was compiled with simd128.
        Kernel::Simd128 => unsafe { simd128::dot(row, &x.qs, &x.d) },
        _ => dot_scalar(row, &x.qs, &x.d),
    }
}

/// Dot product of one row in any quantized format with `x` (Q8_0 here, the
/// 4-, 5- and 6-bit formats in `simd`).
#[inline]
pub fn dot_row(kernel: Kernel, dtype: crate::blocks::DType, row: &[u8], x: &Q8Vec) -> f32 {
    if dtype == crate::blocks::DType::Q8_0 {
        dot_q8(kernel, row, x)
    } else {
        crate::simd::dot_row(kernel, dtype, row, x)
    }
}

/// The portable kernel, and the reference the others are tested against.
pub fn dot_scalar(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
    let mut s = 0f32;
    for ((blk, xq), &dx) in row.chunks_exact(Q8_BLOCK_BYTES).zip(qs.chunks_exact(QK)).zip(d) {
        let dw = f16_scale(u16::from_le_bytes([blk[0], blk[1]]));
        let mut acc = 0i32;
        for (&w, &x) in blk[2..].iter().zip(xq) {
            acc += (w as i8 as i32) * (x as i32);
        }
        s += dw * dx * acc as f32;
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{f16_scale, Q8_BLOCK_BYTES, QK};
    use core::arch::aarch64::*;

    /// Baseline arm64 (ARMv8.0). Per block: two widening multiplies and two
    /// widening multiply-adds into 16-bit lanes (each lane holds two products:
    /// at most 2 * 128 * 127 = 32512, so it cannot overflow because input bytes
    /// are never -128), two widening adds to 32 bits, one add, one
    /// across-vector add. Same rounding as `dot_scalar`.
    ///
    /// The 32-bit reduction is written in assembly: from intrinsics LLVM
    /// prefers SADDLP (pairwise widening add), which kwemu does not compile,
    /// so under unkernel every block would leave compiled code.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        let mut s = 0f32;
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked row.len() == d.len() * 34 and qs.len() == d.len() * 32.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                let x0 = vld1q_s8(xp.add(b * QK));
                let x1 = vld1q_s8(xp.add(b * QK + 16));
                let lo = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)), vget_low_s8(w1), vget_low_s8(x1));
                let hi = vmlal_high_s8(vmull_high_s8(w0, x0), w1, x1);
                let isum: i32;
                core::arch::asm!(
                    "saddl  {a:v}.4s, {lo:v}.4h, {hi:v}.4h",
                    "saddl2 {b:v}.4s, {lo:v}.8h, {hi:v}.8h",
                    "add    {a:v}.4s, {a:v}.4s, {b:v}.4s",
                    "addv   {a:s}, {a:v}.4s",
                    "fmov   {r:w}, {a:s}",
                    lo = in(vreg) lo, hi = in(vreg) hi,
                    a = out(vreg) _, b = out(vreg) _, r = out(reg) isum,
                    options(pure, nomem, nostack, preserves_flags)
                );
                s += dw * dx * isum as f32;
            }
        }
        s
    }

    /// `acc + dot(a, b)` per group of four bytes (SDOT, FEAT_DotProd).
    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        // SAFETY: only called from `dot_sdot`, which requires the dotprod feature.
        unsafe {
            core::arch::asm!(
                "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
                r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// arm64 with SDOT. Two blocks per step, each block's integer sum scaled
    /// into its own float vector (as llama.cpp does), summed at the end.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_sdot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        let n = d.len();
        // SAFETY: the caller checked row.len() == n * 34 and qs.len() == n * 32.
        unsafe {
            let block = |b: usize| -> (float32x4_t, f32) {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                let x0 = vld1q_s8(xp.add(b * QK));
                let x1 = vld1q_s8(xp.add(b * QK + 16));
                let acc = sdot(sdot(vdupq_n_s32(0), w0, x0), w1, x1);
                (vcvtq_f32_s32(acc), dw * *d.get_unchecked(b))
            };
            let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut b = 0;
            while b + 1 < n {
                let (v0, c0) = block(b);
                let (v1, c1) = block(b + 1);
                s0 = vfmaq_n_f32(s0, v0, c0);
                s1 = vfmaq_n_f32(s1, v1, c1);
                b += 2;
            }
            if b < n {
                let (v0, c0) = block(b);
                s0 = vfmaq_n_f32(s0, v0, c0);
            }
            vaddvq_f32(vaddq_f32(s0, s1))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{f16_scale, Q8_BLOCK_BYTES, QK};
    use core::arch::x86_64::*;

    /// x86-64 with AVX2 and FMA. Per block: |x| times sign-adjusted w as
    /// unsigned-by-signed byte pairs into 16 bits (at most 2 * 127 * 128, no
    /// saturation), pairs of those into 32 bits, to float, scaled into one
    /// float accumulator (llama.cpp's `mul_sum_i8_pairs_float`).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        // SAFETY: the caller checked row.len() == d.len() * 34 and qs.len() == d.len() * 32.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            for (b, &dx) in d.iter().enumerate() {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let x = _mm256_loadu_si256(xp.add(b * QK) as *const __m256i);
                let ax = _mm256_sign_epi8(x, x);
                let sw = _mm256_sign_epi8(w, x);
                let pairs = _mm256_maddubs_epi16(ax, sw);
                let sums = _mm256_madd_epi16(pairs, ones);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(sums), acc);
            }
            let h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
            _mm_cvtss_f32(h)
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::{f16_scale, Q8_BLOCK_BYTES, QK};
    use core::arch::wasm32::*;

    /// One block's 32 byte products as four 32-bit lanes. Each 16-bit lane
    /// adds two products, at most 2 * 128 * 127 = 32512, which fits because
    /// input bytes are never -128 (`Q8Vec::quantize` keeps them in -127..=127).
    #[inline(always)]
    unsafe fn block_sums(blk: *const u8, xq: *const i8) -> v128 {
        // SAFETY: the caller hands 34 readable weight bytes and 32 input bytes;
        // wasm loads have no alignment requirement.
        unsafe {
            let w0 = v128_load(blk.add(2) as *const v128);
            let w1 = v128_load(blk.add(18) as *const v128);
            let x0 = v128_load(xq as *const v128);
            let x1 = v128_load(xq.add(16) as *const v128);
            let p0 = i16x8_add(i16x8_extmul_low_i8x16(w0, x0), i16x8_extmul_high_i8x16(w0, x0));
            let p1 = i16x8_add(i16x8_extmul_low_i8x16(w1, x1), i16x8_extmul_high_i8x16(w1, x1));
            i32x4_add(i32x4_extadd_pairwise_i16x8(p0), i32x4_extadd_pairwise_i16x8(p1))
        }
    }

    /// WebAssembly SIMD (128-bit). Per block: widening multiplies into 16 bits,
    /// pairwise widening adds into 32, an add across the lanes, then the block
    /// is scaled and added in floats exactly as `dot_scalar` does, so the
    /// result is the same to the bit (and a wasm build writes the same tokens
    /// as the scalar and neon kernels). Under V8 this is as fast as keeping
    /// per-lane float accumulators, which would round differently.
    pub unsafe fn dot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        let mut s = 0f32;
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked row.len() == d.len() * 34 and qs.len() == d.len() * 32.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let v = block_sums(blk, xp.add(b * QK));
                let v = i32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
                let v = i32x4_add(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
                s += dw * dx * i32x4_extract_lane::<0>(v) as f32;
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference conversion (the branchy one model.rs uses for F16 tensors).
    fn f16_exact(h: u16) -> f32 {
        crate::model::f16_to_f32(h)
    }

    #[test]
    fn f16_scale_is_exact_for_every_finite_value() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue;
            }
            assert_eq!(f16_scale(h).to_bits(), f16_exact(h).to_bits(), "{h:#06x}");
        }
    }

    #[test]
    fn f32_to_f16_round_trips_and_rounds_to_nearest_even() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue;
            }
            assert_eq!(f32_to_f16_bits(f16_exact(h)), h, "{h:#06x}");
        }
        // Halfway between 1.0 (0x3c00) and the next f16 (0x3c01): ties to even.
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(65519.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7e00, 0x7e00);
    }

    /// A small xorshift, so the tests need no crates.
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn random_row(blocks: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut row = Vec::with_capacity(blocks * Q8_BLOCK_BYTES);
        for _ in 0..blocks {
            let scale = 0.001 + (next() % 1000) as f32 * 1e-5;
            row.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
            // Include the extremes, -128 and 127.
            row.extend((0..QK).map(|i| if i == 0 { 0x80 } else if i == 1 { 0x7f } else { next() as u8 }));
        }
        row
    }

    #[test]
    fn quantized_input_stays_in_range_and_close() {
        let mut next = rng(7);
        let x: Vec<f32> = (0..256).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect();
        let mut q = Q8Vec::new();
        q.quantize(&x);
        for (i, v) in x.iter().enumerate() {
            let back = q.qs[i] as f32 * q.d[i / QK];
            assert!(q.qs[i] != -128);
            // Half a step, plus the scale's own f16 rounding (up to 127 * 2^-11 steps).
            assert!((back - v).abs() <= q.d[i / QK] * (0.5 + 127.0 / 2048.0) + 1e-6, "{i}: {v} -> {back}");
        }
        q.quantize(&[0.0; 32]);
        assert!(q.qs.iter().all(|&v| v == 0) && q.d[0] == 0.0);
    }

    #[test]
    fn every_available_kernel_matches_the_scalar_one() {
        let mut next = rng(42);
        for blocks in [1, 2, 3, 18, 48] {
            let row = random_row(blocks, &mut next);
            // Inputs that hit +-127 after quantization.
            let x: Vec<f32> = (0..blocks * QK).map(|i| if i % 7 == 0 { -5.0 } else { (next() % 2001) as f32 / 400.0 - 2.5 }).collect();
            let mut q = Q8Vec::new();
            q.quantize(&x);
            let want = dot_scalar(&row, &q.qs, &q.d);
            for k in Kernel::ALL {
                if k == Kernel::Float || !k.available() {
                    continue;
                }
                let got = dot_q8(k, &row, &q);
                let tol = 1e-5 * want.abs().max(1.0);
                assert!((got - want).abs() <= tol, "{k} on {blocks} blocks: {got} vs {want}");
                if matches!(k, Kernel::Neon | Kernel::Simd128) {
                    // These two add up blocks in the scalar kernel's order.
                    assert_eq!(got.to_bits(), want.to_bits(), "{k} on {blocks} blocks rounds differently");
                }
            }
            // And the integer result is close to the float one (weights times unquantized x).
            let float: f32 = row.chunks_exact(Q8_BLOCK_BYTES).zip(x.chunks_exact(QK))
                .map(|(b, xb)| f16_scale(u16::from_le_bytes([b[0], b[1]])) * b[2..].iter().zip(xb).map(|(&w, &v)| (w as i8) as f32 * v).sum::<f32>())
                .sum();
            let norm: f32 = row.chunks_exact(Q8_BLOCK_BYTES).zip(x.chunks_exact(QK))
                .map(|(b, xb)| f16_scale(u16::from_le_bytes([b[0], b[1]])) * b[2..].iter().zip(xb).map(|(&w, &v)| ((w as i8) as f32 * v).abs()).sum::<f32>())
                .sum();
            assert!((want - float).abs() <= 0.01 * norm, "{blocks} blocks: int {want} vs float {float} (scale {norm})");
        }
    }

    #[test]
    fn kernel_names_parse() {
        for k in Kernel::ALL {
            assert_eq!(Kernel::parse(k.name()), Some(k));
        }
        assert_eq!(Kernel::parse("NEON"), Some(Kernel::Neon));
        assert_eq!(Kernel::parse("simd128"), Some(Kernel::Simd128));
        assert_eq!(Kernel::Simd128.available(), cfg!(all(target_arch = "wasm32", target_feature = "simd128")));
        assert_eq!(Kernel::parse("gpu"), None);
        assert!(Kernel::best().available());
    }
}
