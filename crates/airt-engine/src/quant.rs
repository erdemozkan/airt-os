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
//! | `i8mm`    | arm64 with SMMLA and SDOT (M2+, A715+)  | 1/2 matrix multiply per input (batches) |
//! | `dotprod` | arm64 with SDOT (Pi 5, Jetson Orin, M1+) | 2 dot products |
//! | `neon`    | any arm64 (Pi 4), and unkernel's kwemu  | widening multiply-adds |
//! | `avx2`    | x86-64 with AVX2 and FMA (2013+)        | 1 multiply-add pair, 1/8 sum of lanes |
//! | `simd128` | WebAssembly built with `+simd128`       | 4 widening multiplies |
//! | `scalar`  | anything else                           | plain Rust     |
//! | `float`   | the old reference: weights times f32    | no quantized input |
//!
//! `AIRT_KERNEL=float|scalar|neon|dotprod|i8mm|avx2|simd128` picks one by name
//! (for tests and comparisons); a kernel the CPU cannot run is refused and the
//! best one is used. WebAssembly has no run-time feature detection: a module
//! that uses SIMD instructions does not load at all where they are missing, so
//! `simd128` exists only in modules compiled with `-C target-feature=+simd128`. The `neon` kernel only uses instructions that kwemu, unkernel's
//! arm64 emulator, compiles to WebAssembly (SMULL/SMLAL, SXTL, ADD, ADDV),
//! so the same binary is fast there and on hardware.
//!
//! `i8mm` (see the `i8mm` module) adds up each output in `dot_scalar`'s
//! order, as `neon`, `avx2` and `simd128` do, so those four give the same
//! numbers to the bit (only `dotprod` rounds differently); for one input of
//! the 4-, 5- and 6-bit formats it runs the `dotprod` code (which is exact for
//! those), for a batch its SMMLA tiles. It is also used where a Linux guest is
//! not told about i8mm but runs it (Apple's hypervisor), when a startup probe
//! says so (`probe_main_hook`). `avx2` and `simd128` run Q8_0 matrices a few
//! rows at a time (`rows_q8`).
//!
//! A batch of inputs (a prompt, drafted tokens) goes through the multi-input
//! kernels (`Q8Batch`, `dot_row_x4`): each block of weights is decoded once
//! and multiplied with four inputs, and each input's sum is still computed in
//! exactly the order of the single-input kernel, so a batch gives the same
//! logits, to the bit, as its tokens one at a time.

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
    I8mm,
}

impl Kernel {
    pub const ALL: [Kernel; 7] = [Kernel::Float, Kernel::Scalar, Kernel::Neon, Kernel::Dotprod, Kernel::Avx2, Kernel::Simd128, Kernel::I8mm];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Float => "float",
            Kernel::Scalar => "scalar",
            Kernel::Neon => "neon",
            Kernel::Dotprod => "dotprod",
            Kernel::Avx2 => "avx2",
            Kernel::Simd128 => "simd128",
            Kernel::I8mm => "i8mm",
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
            // SMMLA where the OS reports i8mm or a probe found it, and SDOT.
            #[cfg(target_arch = "aarch64")]
            Kernel::I8mm => crate::i8mm::available(),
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
        [Kernel::I8mm, Kernel::Dotprod, Kernel::Avx2, Kernel::Simd128, Kernel::Neon].into_iter().find(|k| k.available()).unwrap_or(Kernel::Scalar)
    }

    /// `AIRT_KERNEL` if it names a kernel this CPU can run, else the best one.
    pub fn from_env() -> Kernel {
        match std::env::var("AIRT_KERNEL").ok().as_deref().and_then(Kernel::parse) {
            Some(k) if k.available() => k,
            _ => Kernel::best(),
        }
    }
}

impl Kernel {
    /// The name, and for `i8mm` found by the startup probe " (probed)".
    pub fn describe(self) -> String {
        if self == Kernel::I8mm && crate::i8mm::probed() {
            format!("{self} (probed)")
        } else {
            self.name().to_string()
        }
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An f16 bit pattern as f32: exact for every finite value (normal and
/// subnormal), without arithmetic on subnormal floats. Infinities and NaNs
/// come out as large finite numbers, which a block scale never is.
///
/// Subnormal f16 scales are common (every Q6_K block scale of Llama 3.2 1B's
/// output projection is one), and Intel cores take a microcode assist, over a
/// hundred cycles, for a multiplication with a subnormal operand: computed
/// as f16 bits moved to f32's places times 2^112, such a scale made Q6_K
/// three times slower there.
///
/// So there is no float arithmetic at all: the f32 bits are built with
/// integer operations and one exact integer-to-float conversion, chosen with
/// integer selects. An earlier version computed a subnormal scale as
/// `fraction as f32 * 2^-24`; the compiler folds that into a fixed-point
/// conversion (`ucvtf s0, w0, #24`), which kwemu's JIT does not translate
/// (only the integer form), so every block of every matrix kernel called
/// its interpreter and generation under kwemu ran at half speed. A
/// leading-zero count instead of the conversion is compiled there as a
/// scalar but not as a vector (`clz v.2s`), and the compiler vectorizes the
/// two scales of a Q4_K block.
#[inline(always)]
pub fn f16_scale(h: u16) -> f32 {
    let a = (h & 0x7fff) as u32;
    // Normal: the same fraction, the exponent rebiased from 15 to 127.
    let normal = (a << 13) + (112 << 23);
    // Subnormal: a * 2^-24 with a in 1..1024. `a as f32` is exact and normal,
    // and dividing by 2^24 is subtracting 24 from its exponent field, which
    // stays at least 127 - 24. Zero's bits are 0 and would wrap, hence its
    // own case below.
    let subnormal = (a as f32).to_bits().wrapping_sub(24 << 23);
    let mag = if a >= 0x0400 {
        normal
    } else if a != 0 {
        subnormal
    } else {
        0
    };
    f32::from_bits(mag | (((h & 0x8000) as u32) << 16))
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

/// Up to four quantized inputs of the same length, laid out for the
/// multi-input kernels, which decode each block of weights once and multiply
/// it with all four: the inputs, and their block scales and sums interleaved
/// (`d[4 * b + t]` is input t's scale of block b), so that one vector load
/// gives a block's four scales. With fewer than four inputs the last one
/// fills the remaining lanes (computed, then not used).
#[derive(Debug, Clone)]
pub struct Q8x4<'a> {
    pub xs: [&'a Q8Vec; 4],
    pub d: Vec<f32>,
    pub qsum: Vec<i32>,
    /// How many of the four lanes are real inputs (1..=4).
    pub lanes: usize,
}

impl<'a> Q8x4<'a> {
    /// The tile of `xs` (1 to 4 inputs of one length).
    pub fn new(xs: &[&'a Q8Vec]) -> Self {
        assert!((1..=4).contains(&xs.len()), "Q8x4: {} inputs", xs.len());
        let lane = |t: usize| xs[t.min(xs.len() - 1)];
        let blocks = xs[0].d.len();
        assert!(xs.iter().all(|x| x.d.len() == blocks && x.qsum.len() == blocks && x.qs.len() == blocks * QK), "Q8x4: inputs of different lengths");
        let mut d = Vec::with_capacity(4 * blocks);
        let mut qsum = Vec::with_capacity(4 * blocks);
        for b in 0..blocks {
            for t in 0..4 {
                d.push(lane(t).d[b]);
                qsum.push(lane(t).qsum[b]);
            }
        }
        Self { xs: std::array::from_fn(lane), d, qsum, lanes: xs.len() }
    }

    /// Blocks of 32 values per input.
    pub fn blocks(&self) -> usize {
        self.d.len() / 4
    }

    /// Whether every input holds `blocks` blocks (and the tile was made from them).
    pub(crate) fn holds(&self, blocks: usize) -> bool {
        self.blocks() == blocks && self.qsum.len() == 4 * blocks && self.xs.iter().all(|x| x.qs.len() == blocks * QK && x.d.len() == blocks)
    }

    /// The four inputs' first bytes.
    #[inline]
    pub(crate) fn ptrs(&self) -> [*const u8; 4] {
        self.xs.map(|x| x.qs.as_ptr() as *const u8)
    }
}

/// The `n` inputs of a matrix product, in tiles of four for the multi-input
/// kernels: each weight row is decoded once per tile instead of once per
/// input. Every input's result is computed in the same order as the
/// single-input kernel computes it, so a batch gives the same numbers, to the
/// bit, as its inputs one at a time.
#[derive(Debug, Clone)]
pub struct Q8Batch<'a> {
    xs: &'a [Q8Vec],
    tiles: Vec<Q8x4<'a>>,
    /// Inputs in the tiles (all but a last single one).
    tiled: usize,
}

impl<'a> Q8Batch<'a> {
    /// Tiles of four, the last one of two or three if that is what is left; a
    /// last single input is left to the single-input kernel.
    pub fn new(xs: &'a [Q8Vec]) -> Self {
        let tiled = if xs.len() % 4 == 1 { xs.len() - 1 } else { xs.len() };
        let tiles = xs[..tiled]
            .chunks(4)
            .map(|c| Q8x4::new(&std::array::from_fn::<_, 4, _>(|i| &c[i.min(c.len() - 1)])[..c.len()]))
            .collect();
        Self { xs, tiles, tiled }
    }

    pub fn len(&self) -> usize {
        self.xs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }

    /// One row (in any quantized format) times every input: `put(t, value)`
    /// for each input t.
    #[inline]
    pub fn dot_row(&self, kernel: Kernel, dtype: crate::blocks::DType, row: &[u8], mut put: impl FnMut(usize, f32)) {
        for (k, tile) in self.tiles.iter().enumerate() {
            let v = dot_row_x4(kernel, dtype, row, tile);
            for (l, &v) in v.iter().enumerate().take(tile.lanes) {
                put(4 * k + l, v);
            }
        }
        for (t, x) in self.xs.iter().enumerate().skip(self.tiled) {
            put(t, dot_row(kernel, dtype, row, x));
        }
    }
}

/// One row in any quantized format times the four inputs of `x`, each
/// exactly as `dot_row` computes it.
#[inline]
pub fn dot_row_x4(kernel: Kernel, dtype: crate::blocks::DType, row: &[u8], x: &Q8x4) -> [f32; 4] {
    if dtype == crate::blocks::DType::Q8_0 {
        dot_q8_x4(kernel, row, x)
    } else {
        crate::simd::dot_row_x4(kernel, dtype, row, x)
    }
}

/// `dot_q8` for the four inputs of `x` at once.
#[inline]
pub fn dot_q8_x4(kernel: Kernel, row: &[u8], x: &Q8x4) -> [f32; 4] {
    let n = row.len() / Q8_BLOCK_BYTES;
    assert!(row.len() == n * Q8_BLOCK_BYTES && x.holds(n), "dot_q8_x4 shape");
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; NEON is part of every arm64 CPU.
        Kernel::Neon => unsafe { neon::dot_x4(row, x) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; the caller chose an available kernel.
        Kernel::Dotprod => unsafe { neon::dot_sdot_x4(row, x) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; the caller chose an available kernel (which has SDOT).
        Kernel::I8mm => unsafe { crate::i8mm::arm::dot_x4(row, x) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: lengths checked above; the caller chose an available kernel.
        Kernel::Avx2 => unsafe { avx2::dot_x4(row, x) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: lengths checked above; the module was compiled with simd128.
        Kernel::Simd128 => unsafe { simd128::dot_x4(row, x) },
        _ => dot_scalar_x4(row, x),
    }
}

/// `dot_scalar` for four inputs: simply once per input. A Q8_0 block has
/// nothing to decode but its scale, and written for four inputs at once
/// LLVM vectorizes plain Rust worse than one input at a time (measured on
/// arm64, where it turns `dot_scalar` into SDOT).
pub fn dot_scalar_x4(row: &[u8], x: &Q8x4) -> [f32; 4] {
    std::array::from_fn(|t| if t < x.lanes { dot_scalar(row, &x.xs[t].qs, &x.xs[t].d) } else { 0.0 })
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
        #[cfg(target_arch = "aarch64")]
        // SAFETY: lengths checked above; the caller chose an available kernel (which has SDOT).
        Kernel::I8mm => unsafe { crate::i8mm::arm::dot(row, &x.qs, &x.d) },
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

/// Whether `kernel` runs Q8_0 matrices several rows at a time (`rows_q8`):
/// `avx2` and `simd128`. (`i8mm` has its own, in the `i8mm` module.)
pub fn tiles_rows(kernel: Kernel) -> bool {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => kernel.available(),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Kernel::Simd128 => true,
        _ => false,
    }
}

/// Q8_0 rows (`rows`, each `row_bytes`, one after another) times every input
/// of `xs` on `kernel` (one for which `tiles_rows` is true): `put(row, input,
/// value)`, each value equal to the bit to `dot_scalar`'s. Rows go a few at a
/// time over each tile of four inputs of `batch` (which must be made from
/// `xs`; built here when None), and over a last single input.
pub fn rows_q8(kernel: Kernel, rows: &[u8], row_bytes: usize, xs: &[Q8Vec], batch: Option<&Q8Batch>, put: impl FnMut(usize, usize, f32)) {
    assert!(tiles_rows(kernel), "rows_q8: the {kernel} kernel has no row tiles here");
    let n = row_bytes / Q8_BLOCK_BYTES;
    assert!(
        n > 0 && row_bytes == n * Q8_BLOCK_BYTES && rows.len().is_multiple_of(row_bytes) && !xs.is_empty()
            && xs.iter().all(|x| x.qs.len() == n * QK && x.d.len() == n && x.qsum.len() == n),
        "rows_q8 shape"
    );
    if rows.is_empty() {
        return;
    }
    let own;
    let batch = match batch {
        Some(b) => {
            assert!(std::ptr::eq(b.xs, xs), "rows_q8: the batch is not made from these inputs");
            b
        }
        None => {
            own = Q8Batch::new(xs);
            &own
        }
    };
    match kernel {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: shapes checked above (a Q8Batch's tiles hold its inputs); AVX2 is available (`tiles_rows`).
        Kernel::Avx2 => unsafe { avx2::rows(rows, row_bytes, xs, batch, put) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: shapes checked above; the module was compiled with simd128.
        Kernel::Simd128 => unsafe { simd128::rows(rows, row_bytes, xs, batch, put) },
        _ => {
            let _ = (put, batch);
            unreachable!()
        }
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
pub(crate) mod neon {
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

    /// Four floats, each passed through an empty assembly statement in a
    /// register of its own, so that LLVM keeps arithmetic on them scalar: it
    /// would otherwise gather four inputs' float operations into vector
    /// instructions, which kwemu (where this kernel runs) runs slowly.
    #[inline(always)]
    pub(crate) fn scalar_f32(v: [f32; 4]) -> [f32; 4] {
        v.map(|mut f| {
            // SAFETY: an empty statement on one register.
            unsafe { core::arch::asm!("/* {f:s} */", f = inout(vreg) f, options(pure, nomem, nostack, preserves_flags)) };
            f
        })
    }

    /// Four inputs' sums at once, lane t the sum of input t: each input's
    /// 16 lanes of two products (`lo[t]`, `hi[t]`) widened and added to four
    /// 32-bit lanes (SADDL, SADDL2, ADD as in `dot`), then the four inputs'
    /// vectors added pairwise (ADDP, which kwemu compiles) instead of four
    /// across-vector adds and moves to general registers.
    #[inline(always)]
    pub(crate) unsafe fn sum4(lo: [int16x8_t; 4], hi: [int16x8_t; 4]) -> int32x4_t {
        let r: int32x4_t;
        // SAFETY: register-only arithmetic; NEON is part of every arm64 CPU.
        unsafe {
            core::arch::asm!(
                "saddl  {a:v}.4s, {l0:v}.4h, {h0:v}.4h",
                "saddl2 {b:v}.4s, {l0:v}.8h, {h0:v}.8h",
                "add    {p0:v}.4s, {a:v}.4s, {b:v}.4s",
                "saddl  {a:v}.4s, {l1:v}.4h, {h1:v}.4h",
                "saddl2 {b:v}.4s, {l1:v}.8h, {h1:v}.8h",
                "add    {p1:v}.4s, {a:v}.4s, {b:v}.4s",
                "saddl  {a:v}.4s, {l2:v}.4h, {h2:v}.4h",
                "saddl2 {b:v}.4s, {l2:v}.8h, {h2:v}.8h",
                "add    {p2:v}.4s, {a:v}.4s, {b:v}.4s",
                "saddl  {a:v}.4s, {l3:v}.4h, {h3:v}.4h",
                "saddl2 {b:v}.4s, {l3:v}.8h, {h3:v}.8h",
                "add    {a:v}.4s, {a:v}.4s, {b:v}.4s",
                "addp   {p0:v}.4s, {p0:v}.4s, {p1:v}.4s",
                "addp   {p2:v}.4s, {p2:v}.4s, {a:v}.4s",
                "addp   {r:v}.4s, {p0:v}.4s, {p2:v}.4s",
                l0 = in(vreg) lo[0], h0 = in(vreg) hi[0], l1 = in(vreg) lo[1], h1 = in(vreg) hi[1],
                l2 = in(vreg) lo[2], h2 = in(vreg) hi[2], l3 = in(vreg) lo[3], h3 = in(vreg) hi[3],
                a = out(vreg) _, b = out(vreg) _, p0 = out(vreg) _, p1 = out(vreg) _, p2 = out(vreg) _,
                r = lateout(vreg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// `dot` for four inputs: each block's weights and scale loaded once,
    /// the four sums reduced together (`sum4`), and each input's sum scaled
    /// and added in floats exactly as `dot` does.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_x4(row: &[u8], x: &super::Q8x4) -> [f32; 4] {
        let (wp, xp, xd) = (row.as_ptr(), x.ptrs(), x.d.as_ptr());
        let mut s = [0f32; 4];
        for b in 0..x.blocks() {
            // SAFETY: the caller checked row.len() == blocks * 34 and that each input holds blocks * 32 bytes.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                let mut lo = [vdupq_n_s16(0); 4];
                let mut hi = [vdupq_n_s16(0); 4];
                for t in 0..4 {
                    let x0 = vld1q_s8(xp[t].add(b * QK) as *const i8);
                    let x1 = vld1q_s8(xp[t].add(b * QK + 16) as *const i8);
                    lo[t] = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)), vget_low_s8(w1), vget_low_s8(x1));
                    hi[t] = vmlal_high_s8(vmull_high_s8(w0, x0), w1, x1);
                }
                let isum: [i32; 4] = core::mem::transmute(sum4(lo, hi));
                let c = scalar_f32(core::array::from_fn(|t| dw * *xd.add(4 * b + t)));
                let p = scalar_f32(core::array::from_fn(|t| c[t] * isum[t] as f32));
                s = scalar_f32(core::array::from_fn(|t| s[t] + p[t]));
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

    /// `dot_sdot` for four inputs: each pair of blocks' weights loaded once;
    /// every input keeps its own two float vectors, scaled and added in the
    /// same order as `dot_sdot`.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_sdot_x4(row: &[u8], x: &super::Q8x4) -> [f32; 4] {
        let (wp, xp, xd) = (row.as_ptr(), x.ptrs(), x.d.as_ptr());
        let n = x.blocks();
        // SAFETY: the caller checked row.len() == n * 34 and that each input holds n * 32 bytes.
        unsafe {
            let weights = |b: usize| -> (int8x16_t, int8x16_t, f32) {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                (vld1q_s8(blk.add(2) as *const i8), vld1q_s8(blk.add(18) as *const i8), dw)
            };
            let input = |t: usize, b: usize, (w0, w1, dw): (int8x16_t, int8x16_t, f32)| -> (float32x4_t, f32) {
                let x0 = vld1q_s8(xp[t].add(b * QK) as *const i8);
                let x1 = vld1q_s8(xp[t].add(b * QK + 16) as *const i8);
                let acc = sdot(sdot(vdupq_n_s32(0), w0, x0), w1, x1);
                (vcvtq_f32_s32(acc), dw * *xd.add(4 * b + t))
            };
            let mut s0 = [vdupq_n_f32(0.0); 4];
            let mut s1 = [vdupq_n_f32(0.0); 4];
            let mut b = 0;
            while b + 1 < n {
                let (wa, wb) = (weights(b), weights(b + 1));
                for t in 0..4 {
                    let (v0, c0) = input(t, b, wa);
                    let (v1, c1) = input(t, b + 1, wb);
                    s0[t] = vfmaq_n_f32(s0[t], v0, c0);
                    s1[t] = vfmaq_n_f32(s1[t], v1, c1);
                }
                b += 2;
            }
            if b < n {
                let wa = weights(b);
                for (t, s0) in s0.iter_mut().enumerate() {
                    let (v0, c0) = input(t, b, wa);
                    *s0 = vfmaq_n_f32(*s0, v0, c0);
                }
            }
            core::array::from_fn(|t| vaddvq_f32(vaddq_f32(s0[t], s1[t])))
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use super::{f16_scale, Q8x4, Q8_BLOCK_BYTES, QK};
    use core::arch::x86_64::*;

    // x86-64 with AVX2. Per block and row: |w| times x with w's sign as
    // unsigned-by-signed byte pairs into 16 bits (at most 2 * 128 * 127, no
    // saturation: a weight may be -128, whose negation does not fit in a
    // byte, while an input never is, and |-128| is 128 as an unsigned byte),
    // pairs of those into eight 32-bit lanes, and the lanes added up to the
    // block's exact integer sum. Then `s += (dw * dx) * isum` per block, in
    // order and without fused multiply-adds, as `dot_scalar` does: every
    // output equals the scalar kernel's to the bit (one input or a batch,
    // any tile, any thread count). Several outputs' sums are reduced
    // together (`reduce4`, `reduce8`) and scaled in the lanes of one vector.

    /// Eight lanes adding up to the integer dot product of the 32 bytes `w`
    /// (and their absolute values `aw`) with `x`.
    #[inline(always)]
    unsafe fn psum(aw: __m256i, w: __m256i, x: __m256i) -> __m256i {
        // SAFETY: register-only arithmetic; the callers require AVX2.
        unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1)) }
    }

    /// Lane t: the sum of the eight lanes of `v[t]`.
    #[inline(always)]
    unsafe fn reduce4(v: [__m256i; 4]) -> __m128i {
        // SAFETY: as `psum`.
        unsafe {
            // Per 128-bit half: [v0, v1, v2, v3] each summed over that half.
            let g = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
            _mm_add_epi32(_mm256_castsi256_si128(g), _mm256_extracti128_si256(g, 1))
        }
    }

    /// Lane t: the sum of the eight lanes of `v[t]`.
    #[inline(always)]
    unsafe fn reduce8(v: [__m256i; 8]) -> __m256i {
        // SAFETY: as `psum`.
        unsafe {
            let g0 = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
            let g1 = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
            _mm256_add_epi32(_mm256_permute2x128_si256(g0, g1, 0x20), _mm256_permute2x128_si256(g0, g1, 0x31))
        }
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256i) -> i32 {
        // SAFETY: as `psum`.
        unsafe {
            let h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
            _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1)))
        }
    }

    #[inline(always)]
    unsafe fn scale(blk: *const u8) -> f32 {
        // SAFETY: the caller hands a block's first two bytes.
        f16_scale(u16::from_le(unsafe { (blk as *const u16).read_unaligned() }))
    }

    /// `f16_scale` of the eight blocks' scales, in the lanes of a vector: the
    /// same integer steps, so the same bits.
    #[inline(always)]
    unsafe fn scales8(b: &[*const u8; 8]) -> __m256 {
        // SAFETY: the caller hands blocks' first two bytes; AVX2 as `psum`.
        unsafe {
            let rd = |p: *const u8| u16::from_le((p as *const u16).read_unaligned()) as i16;
            let h = _mm256_cvtepu16_epi32(_mm_setr_epi16(rd(b[0]), rd(b[1]), rd(b[2]), rd(b[3]), rd(b[4]), rd(b[5]), rd(b[6]), rd(b[7])));
            let a = _mm256_and_si256(h, _mm256_set1_epi32(0x7fff));
            let normal = _mm256_add_epi32(_mm256_slli_epi32(a, 13), _mm256_set1_epi32(112 << 23));
            let subnormal = _mm256_sub_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(a)), _mm256_set1_epi32(24 << 23));
            let is_normal = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x03ff));
            let is_zero = _mm256_cmpeq_epi32(a, _mm256_setzero_si256());
            let mag = _mm256_blendv_epi8(_mm256_andnot_si256(is_zero, subnormal), normal, is_normal);
            _mm256_castsi256_ps(_mm256_or_si256(mag, _mm256_slli_epi32(_mm256_and_si256(h, _mm256_set1_epi32(0x8000)), 16)))
        }
    }

    /// One row times one input, in `dot_scalar`'s order.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        let mut s = 0f32;
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked row.len() == d.len() * 34 and qs.len() == d.len() * 32.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let x = _mm256_loadu_si256(xp.add(b * QK) as *const __m256i);
                s += scale(blk) * dx * hsum(psum(_mm256_abs_epi8(w), w, x)) as f32;
            }
        }
        s
    }

    /// `dot` for four inputs: each block's weights and scale loaded once,
    /// the four sums reduced together and scaled in the lanes of one vector.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_x4(row: &[u8], x: &Q8x4) -> [f32; 4] {
        let (wp, xp, xd) = (row.as_ptr(), x.ptrs(), x.d.as_ptr());
        // SAFETY: the caller checked row.len() == blocks * 34 and that each input holds blocks * 32 bytes.
        unsafe {
            let mut s = _mm_setzero_ps();
            for b in 0..x.blocks() {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let aw = _mm256_abs_epi8(w);
                let isum = reduce4(core::array::from_fn(|t| psum(aw, w, _mm256_loadu_si256(xp[t].add(b * QK) as *const __m256i))));
                let c = _mm_mul_ps(_mm_set1_ps(scale(blk)), _mm_loadu_ps(xd.add(4 * b)));
                s = _mm_add_ps(s, _mm_mul_ps(c, _mm_cvtepi32_ps(isum)));
            }
            core::mem::transmute::<__m128, [f32; 4]>(s)
        }
    }

    /// Rows `r` (two) times the four inputs of `x`: lanes `[r0 x0..x3, r1 x0..x3]`.
    #[target_feature(enable = "avx2")]
    unsafe fn tile_2x4(r: [*const u8; 2], x: &Q8x4) -> [f32; 8] {
        let (xp, xd) = (x.ptrs(), x.d.as_ptr());
        // SAFETY: the caller checked that both rows and the inputs hold x.blocks() blocks.
        unsafe {
            let mut s = _mm256_setzero_ps();
            for b in 0..x.blocks() {
                let (b0, b1) = (r[0].add(b * Q8_BLOCK_BYTES), r[1].add(b * Q8_BLOCK_BYTES));
                let (w0, w1) = (_mm256_loadu_si256(b0.add(2) as *const __m256i), _mm256_loadu_si256(b1.add(2) as *const __m256i));
                let (a0, a1) = (_mm256_abs_epi8(w0), _mm256_abs_epi8(w1));
                let mut v = [_mm256_setzero_si256(); 8];
                for t in 0..4 {
                    let xv = _mm256_loadu_si256(xp[t].add(b * QK) as *const __m256i);
                    v[t] = psum(a0, w0, xv);
                    v[4 + t] = psum(a1, w1, xv);
                }
                let dw = _mm256_set_m128(_mm_set1_ps(scale(b1)), _mm_set1_ps(scale(b0)));
                let dx = _mm256_broadcast_ps(&*(xd.add(4 * b) as *const __m128));
                s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_mul_ps(dw, dx), _mm256_cvtepi32_ps(reduce8(v))));
            }
            core::mem::transmute::<__m256, [f32; 8]>(s)
        }
    }

    /// Rows `r` (eight) times one input: lane i is row i.
    #[target_feature(enable = "avx2")]
    unsafe fn tile_8x1(r: [*const u8; 8], qs: *const i8, d: &[f32]) -> [f32; 8] {
        // SAFETY: the caller checked that the rows and the input hold d.len() blocks.
        unsafe {
            let mut s = _mm256_setzero_ps();
            for (b, &dx) in d.iter().enumerate() {
                let blk: [*const u8; 8] = core::array::from_fn(|i| r[i].add(b * Q8_BLOCK_BYTES));
                let xv = _mm256_loadu_si256(qs.add(b * QK) as *const __m256i);
                let v: [__m256i; 8] = core::array::from_fn(|i| {
                    let w = _mm256_loadu_si256(blk[i].add(2) as *const __m256i);
                    psum(_mm256_abs_epi8(w), w, xv)
                });
                let c = _mm256_mul_ps(scales8(&blk), _mm256_set1_ps(dx));
                s = _mm256_add_ps(s, _mm256_mul_ps(c, _mm256_cvtepi32_ps(reduce8(v))));
            }
            core::mem::transmute::<__m256, [f32; 8]>(s)
        }
    }

    /// See `super::rows_q8`: rows two at a time times each tile of four
    /// inputs, and eight at a time times a single input. The caller checks
    /// the shapes and AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rows(rows: &[u8], row_bytes: usize, xs: &[super::Q8Vec], batch: &super::Q8Batch, mut put: impl FnMut(usize, usize, f32)) {
        let count = rows.len() / row_bytes;
        // SAFETY: every index is below count.
        let row = |i: usize| unsafe { rows.as_ptr().add(i.min(count - 1) * row_bytes) };
        for r0 in (0..count).step_by(2) {
            for (k, tile) in batch.tiles.iter().enumerate() {
                // SAFETY: the caller checked the shapes.
                let v = unsafe { tile_2x4([row(r0), row(r0 + 1)], tile) };
                for (i, &v) in v.iter().enumerate() {
                    let (r, l) = (r0 + i / 4, i % 4);
                    if r < count && l < tile.lanes {
                        put(r, 4 * k + l, v);
                    }
                }
            }
        }
        for (t, x) in xs.iter().enumerate().skip(batch.tiled) {
            for r0 in (0..count).step_by(8) {
                // SAFETY: the caller checked the shapes.
                let v = unsafe { tile_8x1(core::array::from_fn(|i| row(r0 + i)), x.qs.as_ptr(), &x.d) };
                for (i, &v) in v.iter().enumerate().take(count - r0) {
                    put(r0 + i, t, v);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod simd128 {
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

    /// Lane t of the result: the sum of the four lanes of `v[t]` (the four
    /// vectors transposed and added, with shuffles: wasm has no pairwise add).
    #[inline(always)]
    pub(crate) fn sum4(v: [v128; 4]) -> v128 {
        let a = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(v[0], v[1]), i32x4_shuffle::<2, 6, 3, 7>(v[0], v[1]));
        let b = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(v[2], v[3]), i32x4_shuffle::<2, 6, 3, 7>(v[2], v[3]));
        i32x4_add(i32x4_shuffle::<0, 1, 4, 5>(a, b), i32x4_shuffle::<2, 3, 6, 7>(a, b))
    }

    /// `dot` for four inputs: each block's weights and scale loaded once, the
    /// four inputs' sums in the lanes of one vector, scaled and added lane by
    /// lane with the same operations, in the same order, as `dot`.
    pub unsafe fn dot_x4(row: &[u8], x: &super::Q8x4) -> [f32; 4] {
        let (wp, xp, xd) = (row.as_ptr(), x.ptrs(), x.d.as_ptr());
        let mut s = f32x4_splat(0.0);
        for b in 0..x.blocks() {
            // SAFETY: the caller checked row.len() == blocks * 34 and that each input holds blocks * 32 bytes.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let dw = f16_scale(u16::from_le((blk as *const u16).read_unaligned()));
                let v = sum4(core::array::from_fn(|t| block_sums(blk, xp[t].add(b * QK) as *const i8)));
                let c = f32x4_mul(f32x4_splat(dw), v128_load(xd.add(4 * b) as *const v128));
                s = f32x4_add(s, f32x4_mul(c, f32x4_convert_i32x4(v)));
            }
        }
        [f32x4_extract_lane::<0>(s), f32x4_extract_lane::<1>(s), f32x4_extract_lane::<2>(s), f32x4_extract_lane::<3>(s)]
    }

    #[inline(always)]
    fn lanes(v: v128) -> [f32; 4] {
        [f32x4_extract_lane::<0>(v), f32x4_extract_lane::<1>(v), f32x4_extract_lane::<2>(v), f32x4_extract_lane::<3>(v)]
    }

    /// Rows `r` (two) times the four inputs of `x`, each input's block loaded
    /// once for both rows: per row the lanes of `dot_x4`, with its operations.
    unsafe fn tile_2x4(r: [*const u8; 2], x: &super::Q8x4) -> [[f32; 4]; 2] {
        let (xp, xd) = (x.ptrs(), x.d.as_ptr());
        let mut s = [f32x4_splat(0.0); 2];
        for b in 0..x.blocks() {
            // SAFETY: the caller checked that both rows and the inputs hold x.blocks() blocks.
            unsafe {
                let dx = v128_load(xd.add(4 * b) as *const v128);
                for (i, s) in s.iter_mut().enumerate() {
                    let blk = r[i].add(b * Q8_BLOCK_BYTES);
                    let v = sum4(core::array::from_fn(|t| block_sums(blk, xp[t].add(b * QK) as *const i8)));
                    let c = f32x4_mul(f32x4_splat(scale(blk)), dx);
                    *s = f32x4_add(*s, f32x4_mul(c, f32x4_convert_i32x4(v)));
                }
            }
        }
        s.map(lanes)
    }

    /// Rows `r` (four) times one input: lane i is row i, with `dot`'s
    /// operations in its order.
    unsafe fn tile_4x1(r: [*const u8; 4], qs: *const i8, d: &[f32]) -> [f32; 4] {
        let mut s = f32x4_splat(0.0);
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked that the rows and the input hold d.len() blocks.
            unsafe {
                let blk: [*const u8; 4] = core::array::from_fn(|i| r[i].add(b * Q8_BLOCK_BYTES));
                let v = sum4(core::array::from_fn(|i| block_sums(blk[i], qs.add(b * QK))));
                let dw = f32x4(scale(blk[0]), scale(blk[1]), scale(blk[2]), scale(blk[3]));
                s = f32x4_add(s, f32x4_mul(f32x4_mul(dw, f32x4_splat(dx)), f32x4_convert_i32x4(v)));
            }
        }
        lanes(s)
    }

    #[inline(always)]
    unsafe fn scale(blk: *const u8) -> f32 {
        // SAFETY: the caller hands a block's first two bytes.
        f16_scale(u16::from_le(unsafe { (blk as *const u16).read_unaligned() }))
    }

    /// See `super::rows_q8`: rows two at a time times each tile of four
    /// inputs, and four at a time times a single input.
    pub(crate) unsafe fn rows(rows: &[u8], row_bytes: usize, xs: &[super::Q8Vec], batch: &super::Q8Batch, mut put: impl FnMut(usize, usize, f32)) {
        let count = rows.len() / row_bytes;
        // SAFETY: every index is below count.
        let row = |i: usize| unsafe { rows.as_ptr().add(i.min(count - 1) * row_bytes) };
        for r0 in (0..count).step_by(2) {
            for (k, tile) in batch.tiles.iter().enumerate() {
                // SAFETY: the caller checked the shapes.
                let v = unsafe { tile_2x4([row(r0), row(r0 + 1)], tile) };
                for (i, v) in v.iter().enumerate() {
                    for (l, &v) in v.iter().enumerate().take(tile.lanes) {
                        if r0 + i < count {
                            put(r0 + i, 4 * k + l, v);
                        }
                    }
                }
            }
        }
        for (t, x) in xs.iter().enumerate().skip(batch.tiled) {
            for r0 in (0..count).step_by(4) {
                // SAFETY: the caller checked the shapes.
                let v = unsafe { tile_4x1(core::array::from_fn(|i| row(r0 + i)), x.qs.as_ptr(), &x.d) };
                for (i, &v) in v.iter().enumerate().take(count - r0) {
                    put(r0 + i, t, v);
                }
            }
        }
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
                if k != Kernel::Dotprod {
                    // These add up blocks in the scalar kernel's order.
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
    fn every_kernel_gives_a_batch_the_single_input_results_to_the_bit() {
        let mut next = rng(23);
        for blocks in [1, 2, 3, 8, 25] {
            let row = random_row(blocks, &mut next);
            for n in 1..=9 {
                let xs: Vec<Q8Vec> = (0..n)
                    .map(|t| {
                        let x: Vec<f32> = (0..blocks * QK).map(|i| if (i + t) % 7 == 0 { -5.0 } else { (next() % 2001) as f32 / 400.0 - 2.5 }).collect();
                        let mut q = Q8Vec::new();
                        q.quantize(&x);
                        q
                    })
                    .collect();
                let batch = Q8Batch::new(&xs);
                for k in Kernel::ALL {
                    if !k.available() {
                        continue;
                    }
                    let mut got = vec![f32::NAN; n];
                    batch.dot_row(k, crate::blocks::DType::Q8_0, &row, |t, v| got[t] = v);
                    for (t, x) in xs.iter().enumerate() {
                        let want = dot_q8(k, &row, x);
                        assert_eq!(got[t].to_bits(), want.to_bits(), "{k} on {blocks} blocks, input {t} of {n}: {} vs {want}", got[t]);
                    }
                }
            }
        }
    }

    #[test]
    fn row_tiles_equal_scalar_to_the_bit() {
        let mut next = rng(31);
        for k in Kernel::ALL {
            if !tiles_rows(k) {
                continue;
            }
            for blocks in [1, 2, 3, 5, 8, 13] {
                let nrows = 1 + (next() % 19) as usize;
                let rows: Vec<u8> = (0..nrows).flat_map(|_| random_row(blocks, &mut next)).collect();
                let rb = blocks * Q8_BLOCK_BYTES;
                for n in (1..=17).chain([31, 34, 41, 64]) {
                    let xs: Vec<Q8Vec> = (0..n)
                        .map(|t| {
                            let x: Vec<f32> = (0..blocks * QK).map(|i| if (i + t) % 7 == 0 { -5.0 } else { (next() % 2001) as f32 / 400.0 - 2.5 }).collect();
                            let mut q = Q8Vec::new();
                            q.quantize(&x);
                            q
                        })
                        .collect();
                    let mut got = vec![f32::NAN; n * nrows];
                    let batch = Q8Batch::new(&xs);
                    rows_q8(k, &rows, rb, &xs, Some(&batch), |r, t, v| got[t * nrows + r] = v);
                    for (t, x) in xs.iter().enumerate() {
                        for r in 0..nrows {
                            let row = &rows[r * rb..(r + 1) * rb];
                            let want = dot_scalar(row, &x.qs, &x.d);
                            assert_eq!(got[t * nrows + r].to_bits(), want.to_bits(), "{k}: {blocks} blocks, {nrows} rows, {n} inputs, row {r} input {t}");
                        }
                        // One input alone (the writing path) gives the same.
                        let mut one = vec![f32::NAN; nrows];
                        rows_q8(k, &rows, rb, std::slice::from_ref(x), None, |r, _, v| one[r] = v);
                        assert!((0..nrows).all(|r| one[r].to_bits() == got[t * nrows + r].to_bits()), "{k}: one input vs batch, input {t} of {n}");
                    }
                }
            }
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
