//! The `i8mm` kernel for Q8_0 matrices: arm64's SMMLA (FEAT_I8MM), which
//! multiplies a 2x8 block of signed bytes with another 2x8 block (transposed)
//! into four 32-bit sums in one instruction.
//!
//! A batch's inputs are interleaved in pairs (`Q8Pairs`), eight bytes of one
//! input, then eight of the other; two weight rows are interleaved the same way
//! in registers. One SMMLA then gives the four sums (row 0 and 1) x (input 0
//! and 1), and a tile of 4 rows x 8 inputs is 32 SMMLAs per block of 32
//! weights. A single input (writing an answer) goes through SDOT, four rows at
//! a time with the input's block loaded once.
//!
//! With more than 8 inputs a Q8_0 matrix's four rows meet several tiles, and
//! interleaving their bytes and converting their f16 scales again for each
//! one costs about a sixth of the time. So the rows go in strips of 16: the
//! first tile of each four rows also writes them, interleaved and with their
//! scales as floats, to a small buffer of the thread's (160 bytes per block of
//! four rows, about 60 KiB for 3072 values per row), and the strip's other
//! tiles read them from there. The model's weights are still read in place,
//! from the mapped file.
//!
//! A batch of the 4-, 5- and 6-bit formats takes the same path (`rows`, tiles
//! in `simd/smmla.rs`): each block is decoded to signed bytes and multiplied
//! with SMMLA, with each (sub)block's integer sum and the float steps of the
//! shared one-input code (`simd/dots.rs`), so those equal `scalar` too.
//!
//! Every output is computed with the plain sequential recipe of `dot_scalar`,
//! `neon` and `simd128`: per block an exact integer sum, then
//! `s += (dw * dx) * isum` with the blocks in order. So the results equal
//! those kernels' to the bit, for any batch, tile and thread count, and a
//! batch equals its inputs one at a time. (`dotprod` sums in two float
//! vectors and differs by about 1 part in 100,000.)
//!
//! **Detection.** The OS says whether the CPU has i8mm. Under Apple's
//! Hypervisor.framework (libkrun, QEMU HVF) a Linux guest is not told
//! (`/proc/cpuinfo` lists no `i8mm`) while SMMLA runs correctly. So on arm64
//! Linux a binary may opt in to a probe: it calls [`probe_main_hook`] as the
//! first thing in `main`; when the OS says no, the engine then runs a copy of
//! that binary (`/proc/self/exe`) with `AIRT_I8MM_PROBE=1`, which the hook
//! turns into running this kernel on known inputs, printing one line and
//! exiting. A crash (SIGILL on a CPU without i8mm), a wrong result, a timeout
//! or any failure to start it means no i8mm, and the kernel is not used. The
//! answer is kept for the life of the process. SMMLA never runs in the
//! process itself before such a check said yes; a binary that does not call
//! the hook is never started as a probe, and only uses i8mm when the OS
//! reports it.

use crate::blocks::DType;
use crate::quant::{Q8Vec, Q8_BLOCK_BYTES, QK};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The variable that turns a binary that calls `probe_main_hook` into the probe.
pub const PROBE_ENV: &str = "AIRT_I8MM_PROBE";
/// What a probe prints when the kernel ran and gave the right numbers.
const PROBE_OK: &str = "airt-i8mm-probe: ok";

/// Set by `probe_main_hook`: this binary handles the probe variable.
static HOOKED: AtomicBool = AtomicBool::new(false);
/// Whether SMMLA may run here, and whether a probe said so (not the OS).
static DETECTED: OnceLock<Option<Source>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
enum Source {
    Os,
    Probe,
}

/// Call this first in `main` of a binary that should find i8mm where the OS
/// hides it (see the module comment). In a probe child (`AIRT_I8MM_PROBE=1`)
/// it runs the kernel on known inputs, prints one line and exits: 0 when the
/// results are right, 1 otherwise (a CPU without i8mm stops it with SIGILL).
/// Otherwise it records that this binary may be started as a probe, and
/// returns.
pub fn probe_main_hook() {
    if std::env::var_os(PROBE_ENV).is_some_and(|v| v == "1") {
        // Also on a Mac (where the engine never starts a probe), to try it by hand.
        let ok = cfg!(target_arch = "aarch64") && self_test();
        if ok {
            println!("{PROBE_OK}");
        }
        std::process::exit(if ok { 0 } else { 1 });
    }
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the i8mm kernel may run here (SDOT too: a single input uses it).
pub(crate) fn available() -> bool {
    detected().is_some()
}

/// Whether i8mm is used because a probe found it (the OS did not report it).
pub fn probed() -> bool {
    detected() == Some(Source::Probe)
}

fn detected() -> Option<Source> {
    *DETECTED.get_or_init(detect)
}

#[cfg(target_arch = "aarch64")]
fn detect() -> Option<Source> {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return None;
    }
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        return Some(Source::Os);
    }
    (cfg!(target_os = "linux") && HOOKED.load(Ordering::Relaxed) && run_probe()).then_some(Source::Probe)
}

#[cfg(not(target_arch = "aarch64"))]
fn detect() -> Option<Source> {
    None
}

/// Start this binary as a probe and wait (at most 5 s) for its answer.
#[cfg(target_arch = "aarch64")]
fn run_probe() -> bool {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    // /proc/self/exe runs even when the file was replaced since this process started.
    let Ok(mut child) = Command::new("/proc/self/exe")
        .env(PROBE_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if start.elapsed() < Duration::from_secs(5) => std::thread::sleep(Duration::from_millis(2)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        let _ = stdout.read_to_string(&mut out);
    }
    status.is_some_and(|s| s.success()) && out.lines().any(|l| l == PROBE_OK)
}

/// Run the kernels on fixed pseudo-random inputs (and one SMMLA on known
/// numbers) and compare with `dot_scalar`. Executes SMMLA: only for a probe
/// child, or where `available()` said yes.
fn self_test() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SMMLA of a 2x8 block of ones with [1..8; -1..-8]: [36, -36, 36, -36].
        let a = [1i8; 16];
        let b: [i8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8];
        // SAFETY: only reached in a probe child or after detection (see above).
        if unsafe { arm::smmla_once(&a, &b) } != [36, -36, 36, -36] {
            return false;
        }
        let (blocks, nrows) = (5, 6);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut rows = Vec::new();
        for _ in 0..nrows * blocks {
            rows.extend_from_slice(&crate::quant::f32_to_f16_bits(0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes());
            rows.extend((0..QK).map(|_| next() as u8));
        }
        // Nine inputs: five pairs, so the rows are also packed and reused (`rows_q8_pairs`).
        let xs: Vec<Q8Vec> = (0..9)
            .map(|_| {
                let v: Vec<f32> = (0..blocks * QK).map(|_| (next() % 2001) as f32 / 400.0 - 2.5).collect();
                let mut q = Q8Vec::new();
                q.quantize(&v);
                q
            })
            .collect();
        let rb = blocks * Q8_BLOCK_BYTES;
        let mut got = vec![f32::NAN; nrows * xs.len()];
        let mut pairs = Q8Pairs::default();
        pairs.fill(&xs);
        // SAFETY: as above.
        unsafe { arm::rows_q8_pairs(&rows, rb, &pairs, |r, t, v| got[t * nrows + r] = v) };
        let want = |r: usize, t: usize| crate::quant::dot_scalar(&rows[r * rb..(r + 1) * rb], &xs[t].qs, &xs[t].d);
        (0..nrows).all(|r| (0..xs.len()).all(|t| got[t * nrows + r].to_bits() == want(r, t).to_bits()))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// The inputs of a batch interleaved in pairs for SMMLA: for pair p and block
/// b, 64 bytes `[x0 0..8 | x1 0..8 | x0 8..16 | x1 8..16 | ... ]`, the
/// scales `[d0, d1, d0, d1]` and the blocks' sums of bytes `[s0, s1, s0, s1]`
/// as floats (for the formats with a min; exact, as is a sum times a 6-bit
/// min: at most 32 * 127 * 63 < 2^24). An odd last input is paired with
/// itself (the second copy is computed, not used). Kept between calls to
/// reuse its memory.
#[derive(Debug, Default, Clone)]
pub struct Q8Pairs {
    pub(crate) qs: Vec<u64>,
    pub(crate) d: Vec<f32>,
    pub(crate) qsum: Vec<f32>,
    pub(crate) blocks: usize,
    n: usize,
}

impl Q8Pairs {
    /// Lay out `xs` (at least one input, all of one length).
    pub fn fill(&mut self, xs: &[Q8Vec]) {
        assert!(!xs.is_empty(), "Q8Pairs: no inputs");
        let blocks = xs[0].d.len();
        assert!(xs.iter().all(|x| x.d.len() == blocks && x.qsum.len() == blocks && x.qs.len() == blocks * QK), "Q8Pairs: inputs of different lengths");
        let pairs = xs.len().div_ceil(2);
        self.qs.resize(pairs * blocks * 8, 0);
        self.d.resize(pairs * blocks * 4, 0.0);
        self.qsum.resize(pairs * blocks * 4, 0.0);
        self.blocks = blocks;
        self.n = xs.len();
        for p in 0..pairs {
            let (x0, x1) = (&xs[2 * p], &xs[(2 * p + 1).min(xs.len() - 1)]);
            let word = |x: &Q8Vec, i: usize| {
                let b: [u8; 8] = std::array::from_fn(|j| x.qs[8 * i + j] as u8);
                u64::from_ne_bytes(b)
            };
            let qs = &mut self.qs[p * blocks * 8..(p + 1) * blocks * 8];
            for (i, w) in qs.chunks_exact_mut(2).enumerate() {
                w[0] = word(x0, i);
                w[1] = word(x1, i);
            }
            for (b, d) in self.d[p * blocks * 4..(p + 1) * blocks * 4].chunks_exact_mut(4).enumerate() {
                d.copy_from_slice(&[x0.d[b], x1.d[b], x0.d[b], x1.d[b]]);
            }
            for (b, q) in self.qsum[p * blocks * 4..(p + 1) * blocks * 4].chunks_exact_mut(4).enumerate() {
                q.copy_from_slice(&[x0.qsum[b] as f32, x1.qsum[b] as f32, x0.qsum[b] as f32, x1.qsum[b] as f32]);
            }
        }
    }

    /// Inputs (not pairs).
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Blocks of 32 values per input.
    pub fn blocks(&self) -> usize {
        self.blocks
    }
}

/// `count` Q8_0 rows (`rows`, each `row_bytes`, one after another) times every
/// input of `x`: `put(row, input, value)`, each value equal to the bit to
/// `dot_scalar`'s.
///
/// Panics unless the i8mm kernel is available (`Kernel::I8mm.available()`).
pub fn rows_q8(rows: &[u8], row_bytes: usize, x: &Q8Pairs, put: impl FnMut(usize, usize, f32)) {
    self::rows(DType::Q8_0, rows, row_bytes, x, put)
}

/// `rows_q8` for rows in any quantized format (`DType::is_quantized`): each
/// value equal to the bit to the `scalar` kernel's (`quant::dot_row`). The 4-,
/// 5- and 6-bit formats are decoded to bytes and go through SMMLA as Q8_0 does,
/// with the same integer sums per block (or half block, for Q6_K) and the same
/// float steps in the same order as the shared code in `simd/dots.rs`.
///
/// Panics unless the i8mm kernel is available (`Kernel::I8mm.available()`).
pub fn rows(dtype: DType, rows: &[u8], row_bytes: usize, x: &Q8Pairs, put: impl FnMut(usize, usize, f32)) {
    assert!(available(), "the i8mm kernel is not available on this CPU");
    assert!(dtype.is_quantized(), "i8mm rows: {dtype} is not a quantized format");
    let values = x.blocks * QK;
    assert!(
        values.is_multiple_of(dtype.block_values()) && row_bytes == values / dtype.block_values() * dtype.block_bytes() && rows.len().is_multiple_of(row_bytes) && !x.is_empty(),
        "i8mm rows shape: {dtype} rows of {row_bytes} bytes against {values} values"
    );
    if rows.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: shapes checked above; i8mm and dotprod are available.
    unsafe {
        use arm::rows_pairs;
        use crate::simd::smmla::*;
        match dtype {
            DType::Q8_0 => arm::rows_q8_pairs(rows, row_bytes, x, put),
            DType::Q4_0 => rows_pairs::<Q4_0>(rows, row_bytes, x, put),
            DType::Q4_1 => rows_pairs::<Q4_1>(rows, row_bytes, x, put),
            DType::Q5_0 => rows_pairs::<Q5_0>(rows, row_bytes, x, put),
            DType::Q5_1 => rows_pairs::<Q5_1>(rows, row_bytes, x, put),
            DType::Q4K => rows_pairs::<Q4K>(rows, row_bytes, x, put),
            DType::Q5K => rows_pairs::<Q5K>(rows, row_bytes, x, put),
            DType::Q6K => rows_pairs::<Q6K>(rows, row_bytes, x, put),
            DType::F32 | DType::F16 => unreachable!(),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = put;
        unreachable!()
    }
}

/// `rows_q8` for one input (writing an answer): `put(row, value)`.
pub fn rows_q8_one(rows: &[u8], row_bytes: usize, x: &Q8Vec, put: impl FnMut(usize, f32)) {
    assert!(available(), "the i8mm kernel is not available on this CPU");
    assert!(row_bytes == x.d.len() * Q8_BLOCK_BYTES && x.qs.len() == x.d.len() * QK && rows.len().is_multiple_of(row_bytes), "i8mm rows_q8_one shape");
    #[cfg(target_arch = "aarch64")]
    // SAFETY: shapes checked above; dotprod is available (part of `available`).
    unsafe {
        arm::rows_one(rows, row_bytes, x, put)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = put;
        unreachable!()
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod arm {
    use super::{Q8Pairs, Q8Vec, Q8_BLOCK_BYTES, QK};
    use crate::quant::f16_scale;
    use core::arch::aarch64::*;

    /// `acc + a * b^T` for 2x8 byte blocks a and b (SMMLA, FEAT_I8MM): lanes
    /// `[a0.b0, a0.b1, a1.b0, a1.b1]`.
    #[inline(always)]
    pub(crate) unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        // SAFETY: only called from functions that require i8mm.
        unsafe {
            core::arch::asm!(
                "smmla {r:v}.4s, {a:v}.16b, {b:v}.16b",
                r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// `acc + dot(a, b)` per group of four bytes (SDOT, FEAT_DotProd).
    #[inline(always)]
    pub(crate) unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        // SAFETY: only called from functions that require dotprod.
        unsafe {
            core::arch::asm!(
                "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
                r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }

    /// One SMMLA of `a` and `b` into zeros (the probe's first check).
    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn smmla_once(a: &[i8; 16], b: &[i8; 16]) -> [i32; 4] {
        // SAFETY: 16 readable bytes each; the caller checked i8mm.
        unsafe { core::mem::transmute(smmla(vdupq_n_s32(0), vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr()))) }
    }

    #[inline(always)]
    unsafe fn scale(blk: *const u8) -> f32 {
        // SAFETY: the caller hands a block's first two bytes.
        f16_scale(u16::from_le(unsafe { (blk as *const u16).read_unaligned() }))
    }

    /// A weight format's tile for `rows_pairs`: rows `rows[0..4]` (pairs 0-1
    /// and 2-3) times `P` (1 to 4) pairs of inputs from pair `p0`, per row pair
    /// and input pair the lanes `[r0 x0, r0 x1, r1 x0, r1 x1]`. The caller
    /// checks that every row holds the inputs' length in this format, that the
    /// pairs exist, and that i8mm runs.
    pub(crate) trait Tile {
        unsafe fn tile<const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2];
    }

    /// Q8_0 (`tile_q8` on the rows as they are).
    pub(crate) struct Q8;

    impl Tile for Q8 {
        #[inline(always)]
        unsafe fn tile<const P: usize>(rows: [*const u8; 4], x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2] {
            // SAFETY: as the trait says (no packed copy is used).
            unsafe { tile_q8::<P, FROM_ROWS>(rows, core::ptr::null_mut(), x, p0) }
        }
    }

    /// Where `tile_q8` takes the weights from: the rows; the rows, also
    /// writing them to `packed` as `PACKED_BLOCK`s; or `packed`.
    const FROM_ROWS: u8 = 0;
    const STORE: u8 = 1;
    const PACKED: u8 = 2;

    /// Bytes per block of four packed Q8_0 rows: the eight 2x8 byte blocks
    /// SMMLA takes (row pair 0's four, then row pair 1's), then the scales as
    /// floats, `[d0, d0, d1, d1]` and `[d2, d2, d3, d3]`.
    const PACKED_BLOCK: usize = 160;

    /// The Q8_0 tile (see `Tile`), its weights as `W` says.
    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn tile_q8<const P: usize, const W: u8>(rows: [*const u8; 4], packed: *mut u8, x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2] {
        let n = x.blocks;
        let (xq, xd) = (x.qs.as_ptr() as *const i8, x.d.as_ptr());
        let mut s = [[vdupq_n_f32(0.0); P]; 2];
        for b in 0..n {
            // SAFETY: the caller checked that every row holds n blocks, that
            // pairs p0..p0 + P exist and, unless W is FROM_ROWS, that `packed`
            // holds n packed blocks (written by a STORE tile when W is PACKED).
            unsafe {
                let mut a = [[vdupq_n_s8(0); 4]; 2];
                let mut ws = [vdupq_n_f32(0.0); 2];
                let o = packed.wrapping_add(b * PACKED_BLOCK);
                if W == PACKED {
                    let q = o as *const i8;
                    for rp in 0..2 {
                        a[rp] = core::array::from_fn(|c| vld1q_s8(q.add(64 * rp + 16 * c)));
                        ws[rp] = vld1q_f32(o.add(128 + 16 * rp) as *const f32);
                    }
                } else {
                    for rp in 0..2 {
                        let b0 = rows[2 * rp].add(b * Q8_BLOCK_BYTES);
                        let b1 = rows[2 * rp + 1].add(b * Q8_BLOCK_BYTES);
                        let (l0, h0) = (vreinterpretq_s64_s8(vld1q_s8(b0.add(2) as *const i8)), vreinterpretq_s64_s8(vld1q_s8(b0.add(18) as *const i8)));
                        let (l1, h1) = (vreinterpretq_s64_s8(vld1q_s8(b1.add(2) as *const i8)), vreinterpretq_s64_s8(vld1q_s8(b1.add(18) as *const i8)));
                        a[rp] = [
                            vreinterpretq_s8_s64(vzip1q_s64(l0, l1)),
                            vreinterpretq_s8_s64(vzip2q_s64(l0, l1)),
                            vreinterpretq_s8_s64(vzip1q_s64(h0, h1)),
                            vreinterpretq_s8_s64(vzip2q_s64(h0, h1)),
                        ];
                        ws[rp] = vcombine_f32(vdup_n_f32(scale(b0)), vdup_n_f32(scale(b1)));
                        if W == STORE {
                            let q = o as *mut i8;
                            for c in 0..4 {
                                vst1q_s8(q.add(64 * rp + 16 * c), a[rp][c]);
                            }
                            vst1q_f32(o.add(128 + 16 * rp) as *mut f32, ws[rp]);
                        }
                    }
                }
                for p in 0..P {
                    let base = xq.add(((p0 + p) * n + b) * 64);
                    let xb = [vld1q_s8(base), vld1q_s8(base.add(16)), vld1q_s8(base.add(32)), vld1q_s8(base.add(48))];
                    let xs = vld1q_f32(xd.add(((p0 + p) * n + b) * 4));
                    for rp in 0..2 {
                        let mut acc = vdupq_n_s32(0);
                        for c in 0..4 {
                            acc = smmla(acc, a[rp][c], xb[c]);
                        }
                        // s + (dw * dx) * isum, as dot_scalar (no fused multiply-add).
                        s[rp][p] = vaddq_f32(s[rp][p], vmulq_f32(vmulq_f32(ws[rp], xs), vcvtq_f32_s32(acc)));
                    }
                }
            }
        }
        s
    }

    /// Rows `[first, first + 4)` of `rows`, the ones past the end replaced by the last row.
    #[inline(always)]
    unsafe fn four_rows(rows: &[u8], row_bytes: usize, first: usize) -> [*const u8; 4] {
        let count = rows.len() / row_bytes;
        // SAFETY: every index is below count.
        core::array::from_fn(|i| unsafe { rows.as_ptr().add((first + i).min(count - 1) * row_bytes) })
    }

    /// Four rows' tiles: `P` input pairs from pair `p0`, as `Tile` says.
    trait Four {
        unsafe fn tile<const P: usize>(&mut self, x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2];
    }

    /// Four rows in the format of `T`, as they are.
    struct Plain<T>([*const u8; 4], core::marker::PhantomData<T>);

    impl<T: Tile> Four for Plain<T> {
        #[inline(always)]
        unsafe fn tile<const P: usize>(&mut self, x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2] {
            // SAFETY: as `Tile` says.
            unsafe { T::tile::<P>(self.0, x, p0) }
        }
    }

    /// Four Q8_0 rows that the first tile also writes to `to` packed, for
    /// the later tiles to read from there.
    struct Q8Packing {
        rows: [*const u8; 4],
        to: *mut u8,
        stored: bool,
    }

    impl Four for Q8Packing {
        #[inline(always)]
        unsafe fn tile<const P: usize>(&mut self, x: &Q8Pairs, p0: usize) -> [[float32x4_t; P]; 2] {
            // SAFETY: as `Tile` says; `to` holds the rows' blocks packed (see `rows_q8_pairs`).
            unsafe {
                if self.stored {
                    tile_q8::<P, PACKED>(self.rows, self.to, x, p0)
                } else {
                    self.stored = true;
                    tile_q8::<P, STORE>(self.rows, self.to, x, p0)
                }
            }
        }
    }

    /// The rows `r0..r0 + 4` of `count` times input pairs `g0..g1`, four
    /// pairs per tile, through `put`.
    #[inline(always)]
    unsafe fn pairs_of<F: Four>(four: &mut F, r0: usize, count: usize, x: &Q8Pairs, g0: usize, g1: usize, put: &mut impl FnMut(usize, usize, f32)) {
        let mut p0 = g0;
        while p0 < g1 {
            let mut emit = |s: &[[float32x4_t; 4]; 2], np: usize| {
                for (rp, s) in s.iter().enumerate() {
                    for (p, v) in s.iter().enumerate().take(np) {
                        // SAFETY: plain lanes of a float vector.
                        let v: [f32; 4] = unsafe { core::mem::transmute(*v) };
                        let (r, t) = (r0 + 2 * rp, 2 * (p0 + p));
                        for (i, &v) in v.iter().enumerate() {
                            let (r, t) = (r + i / 2, t + i % 2);
                            if r < count && t < x.n {
                                put(r, t, v);
                            }
                        }
                    }
                }
            };
            let zero = || [[vdupq_n_f32(0.0); 4]; 2];
            // SAFETY: the caller checked the shapes and i8mm; pairs p0..p0 + P exist.
            unsafe {
                match g1 - p0 {
                    1 => {
                        let t = four.tile::<1>(x, p0);
                        let mut s = zero();
                        (s[0][0], s[1][0]) = (t[0][0], t[1][0]);
                        emit(&s, 1);
                    }
                    2 => {
                        let t = four.tile::<2>(x, p0);
                        let mut s = zero();
                        s[0][..2].copy_from_slice(&t[0]);
                        s[1][..2].copy_from_slice(&t[1]);
                        emit(&s, 2);
                    }
                    3 => {
                        let t = four.tile::<3>(x, p0);
                        let mut s = zero();
                        s[0][..3].copy_from_slice(&t[0]);
                        s[1][..3].copy_from_slice(&t[1]);
                        emit(&s, 3);
                    }
                    _ => emit(&four.tile::<4>(x, p0), 4),
                }
            }
            p0 += 4;
        }
    }

    /// See `super::rows`: the rows in tiles of `T`. The caller checks the
    /// shapes and that i8mm runs.
    #[inline]
    pub(crate) unsafe fn rows_pairs<T: Tile>(rows: &[u8], row_bytes: usize, x: &Q8Pairs, mut put: impl FnMut(usize, usize, f32)) {
        let count = rows.len() / row_bytes;
        let pairs = x.n.div_ceil(2);
        // The inputs in groups of `GROUP_PAIRS` pairs, each over all the rows:
        // a group's inputs stay in the L1 cache while four rows at a time go
        // over them (the rows come from the L2 cache after the first group).
        for g0 in (0..pairs).step_by(GROUP_PAIRS) {
            let g1 = (g0 + GROUP_PAIRS).min(pairs);
            for r0 in (0..count).step_by(4) {
                // SAFETY: the caller checked the shapes.
                let mut four = Plain::<T>(unsafe { four_rows(rows, row_bytes, r0) }, core::marker::PhantomData);
                // SAFETY: as above.
                unsafe { pairs_of(&mut four, r0, count, x, g0, g1, &mut put) };
            }
        }
    }

    /// Input pairs `rows_pairs` takes over the rows at a time (16 inputs).
    const GROUP_PAIRS: usize = 8;

    /// Q8_0 rows `rows_q8_pairs` packs at a time.
    const STRIP_ROWS: usize = 16;

    std::thread_local! {
        /// The calling thread's packed rows (`rows_q8_pairs`), kept between calls.
        static PACKED_ROWS: core::cell::RefCell<Vec<u128>> = const { core::cell::RefCell::new(Vec::new()) };
    }

    /// `rows_pairs::<Q8>` with each block's weights interleaved and its scale
    /// converted once per four rows, not once per tile: rows go in strips of
    /// `STRIP_ROWS`, and the first tile of each four rows also writes them
    /// packed to this thread's buffer (`PACKED_BLOCK`s), which the strip's
    /// other tiles read. With at most four input pairs (one tile per four
    /// rows) there is nothing to reuse, and the rows are read as they are.
    /// Same products in the same order: the same bits. The caller checks the
    /// shapes and that i8mm runs.
    pub(crate) unsafe fn rows_q8_pairs(rows: &[u8], row_bytes: usize, x: &Q8Pairs, mut put: impl FnMut(usize, usize, f32)) {
        let pairs = x.n.div_ceil(2);
        if pairs <= 4 {
            // SAFETY: as the caller checked.
            return unsafe { rows_pairs::<Q8>(rows, row_bytes, x, put) };
        }
        let count = rows.len() / row_bytes;
        let four_bytes = x.blocks * PACKED_BLOCK;
        PACKED_ROWS.with_borrow_mut(|buf| {
            let need = (STRIP_ROWS / 4 * four_bytes).div_ceil(16);
            if buf.len() < need {
                buf.resize(need, 0);
            }
            let base = buf.as_mut_ptr() as *mut u8;
            for s0 in (0..count).step_by(STRIP_ROWS) {
                let s1 = (s0 + STRIP_ROWS).min(count);
                // SAFETY: the caller checked the shapes (rows past the end are
                // never used); each four rows get their own `four_bytes` of the buffer.
                let mut fours: [Q8Packing; STRIP_ROWS / 4] = core::array::from_fn(|i| Q8Packing {
                    rows: unsafe { four_rows(rows, row_bytes, s0 + 4 * i) },
                    to: unsafe { base.add(i * four_bytes) },
                    stored: false,
                });
                // As in `rows_pairs`, a group's inputs over the strip's rows.
                for g0 in (0..pairs).step_by(GROUP_PAIRS) {
                    let g1 = (g0 + GROUP_PAIRS).min(pairs);
                    for (four, r0) in fours.iter_mut().zip((s0..s1).step_by(4)) {
                        // SAFETY: as above.
                        unsafe { pairs_of(four, r0, count, x, g0, g1, &mut put) };
                    }
                }
            }
        });
    }

    /// Four rows times one input with SDOT: per block the four rows' integer
    /// sums gathered into the lanes of one vector (pairwise adds), then
    /// `s + (dw * dx) * isum` lane by lane, as `dot_scalar` does per row.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn one4(rows: [*const u8; 4], qs: *const i8, d: &[f32]) -> float32x4_t {
        let mut s = vdupq_n_f32(0.0);
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked that the rows and the input hold d.len() blocks.
            unsafe {
                let x0 = vld1q_s8(qs.add(b * QK));
                let x1 = vld1q_s8(qs.add(b * QK + 16));
                let mut v = [vdupq_n_s32(0); 4];
                let mut dw = [0f32; 4];
                for r in 0..4 {
                    let blk = rows[r].add(b * Q8_BLOCK_BYTES);
                    dw[r] = scale(blk);
                    v[r] = sdot(sdot(vdupq_n_s32(0), vld1q_s8(blk.add(2) as *const i8), x0), vld1q_s8(blk.add(18) as *const i8), x1);
                }
                let isum = vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]));
                let c = vmulq_f32(vld1q_f32(dw.as_ptr()), vdupq_n_f32(dx));
                s = vaddq_f32(s, vmulq_f32(c, vcvtq_f32_s32(isum)));
            }
        }
        s
    }

    /// See `super::rows_q8_one`. The caller checks the shapes and that dotprod runs.
    #[inline]
    pub(crate) unsafe fn rows_one(rows: &[u8], row_bytes: usize, x: &Q8Vec, mut put: impl FnMut(usize, f32)) {
        let count = rows.len() / row_bytes;
        for r0 in (0..count).step_by(4) {
            // SAFETY: the caller checked the shapes and dotprod.
            let v: [f32; 4] = unsafe { core::mem::transmute(one4(four_rows(rows, row_bytes, r0), x.qs.as_ptr(), &x.d)) };
            for (i, &v) in v.iter().enumerate().take(count - r0) {
                put(r0 + i, v);
            }
        }
    }

    /// One row times one input with SDOT, in `dot_scalar`'s order (the
    /// `i8mm` kernel's `dot_q8`).
    #[target_feature(enable = "neon,dotprod")]
    pub(crate) unsafe fn dot(row: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let (wp, xp) = (row.as_ptr(), qs.as_ptr());
        let mut s = 0f32;
        for (b, &dx) in d.iter().enumerate() {
            // SAFETY: the caller checked row.len() == d.len() * 34 and qs.len() == d.len() * 32.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let acc = sdot(sdot(vdupq_n_s32(0), vld1q_s8(blk.add(2) as *const i8), vld1q_s8(xp.add(b * QK))), vld1q_s8(blk.add(18) as *const i8), vld1q_s8(xp.add(b * QK + 16)));
                s += scale(blk) * dx * vaddvq_s32(acc) as f32;
            }
        }
        s
    }

    /// One row times the four inputs of `x` with SDOT, each in `dot_scalar`'s
    /// order (the `i8mm` kernel's `dot_q8_x4`).
    #[target_feature(enable = "neon,dotprod")]
    pub(crate) unsafe fn dot_x4(row: &[u8], x: &crate::quant::Q8x4) -> [f32; 4] {
        let (wp, xp, xd) = (row.as_ptr(), x.ptrs(), x.d.as_ptr());
        let mut s = vdupq_n_f32(0.0);
        for b in 0..x.blocks() {
            // SAFETY: the caller checked row.len() == blocks * 34 and that each input holds blocks * 32 bytes.
            unsafe {
                let blk = wp.add(b * Q8_BLOCK_BYTES);
                let (w0, w1) = (vld1q_s8(blk.add(2) as *const i8), vld1q_s8(blk.add(18) as *const i8));
                let v: [int32x4_t; 4] = core::array::from_fn(|t| {
                    sdot(sdot(vdupq_n_s32(0), w0, vld1q_s8(xp[t].add(b * QK) as *const i8)), w1, vld1q_s8(xp[t].add(b * QK + 16) as *const i8))
                });
                let isum = vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]));
                let c = vmulq_f32(vdupq_n_f32(scale(blk)), vld1q_f32(xd.add(4 * b)));
                s = vaddq_f32(s, vmulq_f32(c, vcvtq_f32_s32(isum)));
            }
        }
        // SAFETY: plain lanes of a float vector.
        unsafe { core::mem::transmute(s) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dot_q8, dot_scalar, f32_to_f16_bits, Kernel, Q8Batch};

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// `rows` rows of `blocks` blocks: random bytes with -128 and 127 in each
    /// block, scales normal or (every fifth block) subnormal in f16.
    fn random_rows(rows: usize, blocks: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut m = Vec::new();
        for i in 0..rows * blocks {
            let scale = if i % 5 == 4 { 3e-6 } else { 0.001 + (next() % 1000) as f32 * 1e-5 };
            m.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
            m.extend((0..QK).map(|j| if j == 0 { 0x80 } else if j == 1 { 0x7f } else { next() as u8 }));
        }
        m
    }

    fn inputs(n: usize, blocks: usize, next: &mut impl FnMut() -> u64) -> Vec<Q8Vec> {
        (0..n)
            .map(|t| {
                let x: Vec<f32> = (0..blocks * QK).map(|i| if (i + t) % 7 == 0 { -5.0 } else { (next() % 2001) as f32 / 400.0 - 2.5 }).collect();
                let mut q = Q8Vec::new();
                q.quantize(&x);
                q
            })
            .collect()
    }

    /// Skipped (passes) where this CPU cannot run the kernel.
    fn runs_here() -> bool {
        let yes = Kernel::I8mm.available();
        if !yes {
            eprintln!("i8mm is not available on this CPU: skipped");
        }
        yes
    }

    #[test]
    fn i8mm_equals_scalar_and_neon_to_the_bit_for_every_shape() {
        if !runs_here() {
            return;
        }
        let mut next = rng(11);
        for blocks in 1..=12 {
            let nrows = 1 + (next() % 11) as usize;
            let rows = random_rows(nrows, blocks, &mut next);
            let rb = blocks * Q8_BLOCK_BYTES;
            let row = |r: usize| &rows[r * rb..(r + 1) * rb];
            // Past 16 inputs, more than one group of `rows_pairs`.
            for n in (1..=17).chain([31, 34, 41]) {
                let xs = inputs(n, blocks, &mut next);
                let mut pairs = Q8Pairs::default();
                pairs.fill(&xs);
                let mut got = vec![f32::NAN; n * nrows];
                rows_q8(&rows, rb, &pairs, |r, t, v| got[t * nrows + r] = v);
                for (t, x) in xs.iter().enumerate() {
                    for r in 0..nrows {
                        let want = dot_scalar(row(r), &x.qs, &x.d);
                        let g = got[t * nrows + r];
                        assert_eq!(g.to_bits(), want.to_bits(), "{blocks} blocks, {nrows} rows, {n} inputs: row {r} input {t}: {g} vs {want}");
                        assert_eq!(dot_q8(Kernel::Neon, row(r), x).to_bits(), want.to_bits(), "neon differs from scalar");
                        // One row, one input, and the batch of four rows on one input.
                        assert_eq!(dot_q8(Kernel::I8mm, row(r), x).to_bits(), want.to_bits(), "i8mm dot_q8, {blocks} blocks");
                    }
                    let mut one = vec![f32::NAN; nrows];
                    rows_q8_one(&rows, rb, x, |r, v| one[r] = v);
                    for (r, v) in one.iter().enumerate() {
                        assert_eq!(v.to_bits(), got[t * nrows + r].to_bits(), "single input vs batch: {blocks} blocks, row {r}, input {t} of {n}");
                    }
                }
                // The four-input path (`Q8Batch`, used for the other formats' kernels' fallback).
                let batch = Q8Batch::new(&xs);
                for r in 0..nrows {
                    batch.dot_row(Kernel::I8mm, crate::blocks::DType::Q8_0, row(r), |t, v| assert_eq!(v.to_bits(), got[t * nrows + r].to_bits(), "Q8Batch i8mm, row {r} input {t}"));
                }
            }
        }
    }

    /// `rows` rows of `values` values in `dtype`: random bytes, with f16
    /// scales (and mins) that are normal or, every fifth block, subnormal.
    fn random_format_rows(dtype: DType, rows: usize, values: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut m = Vec::new();
        for i in 0..rows * values / dtype.block_values() {
            let start = m.len();
            m.extend((0..dtype.block_bytes()).map(|_| next() as u8));
            let s = if i % 5 == 4 { 3e-6 } else { 0.002 + (next() % 1000) as f32 * 2e-5 };
            let mut f16 = |at: usize, v: f32| m[start + at..start + at + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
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
        m
    }

    #[test]
    fn i8mm_every_format_equals_scalar_to_the_bit() {
        if !runs_here() {
            return;
        }
        let mut next = rng(29);
        for dtype in [DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8_0] {
            let sizes: &[usize] = if dtype.block_values() == 256 { &[256, 512, 768, 1280] } else { &[32, 64, 96, 224, 352] };
            for &values in sizes {
                let blocks = values / QK;
                let nrows = 1 + (next() % 11) as usize;
                let rows = random_format_rows(dtype, nrows, values, &mut next);
                let rb = rows.len() / nrows;
                let row = |r: usize| &rows[r * rb..(r + 1) * rb];
                // Past 16 inputs, more than one group of `rows_pairs`.
                for n in (1..=17).chain([31, 34, 41, 64]) {
                    let xs = inputs(n, blocks, &mut next);
                    let mut pairs = Q8Pairs::default();
                    pairs.fill(&xs);
                    let mut got = vec![f32::NAN; n * nrows];
                    super::rows(dtype, &rows, rb, &pairs, |r, t, v| got[t * nrows + r] = v);
                    for (t, x) in xs.iter().enumerate() {
                        for r in 0..nrows {
                            let want = crate::quant::dot_row(Kernel::Scalar, dtype, row(r), x);
                            let g = got[t * nrows + r];
                            assert_eq!(g.to_bits(), want.to_bits(), "{dtype}, {values} values, {nrows} rows, {n} inputs: row {r} input {t}: {g} vs {want}");
                            // The one-input path the engine uses when writing.
                            assert_eq!(crate::quant::dot_row(Kernel::I8mm, dtype, row(r), x).to_bits(), want.to_bits(), "{dtype} one input");
                        }
                    }
                }
            }
        }
    }

    /// Rows whose blocks have extreme bytes (-128, 127, all of one sign) and
    /// odd scales: zero, negative, subnormal in f16 (smallest and largest),
    /// the largest finite f16.
    fn odd_rows(rows: usize, blocks: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let scales: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x03ff, 0x83ff, 0x7bff, 0xbc00, 0x2e66];
        let mut m = Vec::new();
        for i in 0..rows * blocks {
            let h = if next().is_multiple_of(3) { scales[(next() % 8) as usize] } else { f32_to_f16_bits(-0.01 + (next() % 1000) as f32 * 2e-5) };
            m.extend_from_slice(&h.to_le_bytes());
            let kind = i % 4;
            m.extend((0..QK).map(|j| match kind {
                0 => 0x80,
                1 => 0x7f,
                _ if j % 3 == 0 => [0x80, 0x7f][(next() % 2) as usize],
                _ => next() as u8,
            }));
        }
        m
    }

    #[test]
    fn i8mm_packed_q8_rows_equal_scalar_to_the_bit() {
        // More than four input pairs: rows packed per strip and reused (`rows_q8_pairs`).
        if !runs_here() {
            return;
        }
        let mut next = rng(17);
        for blocks in [1, 2, 3, 5, 8, 13] {
            for nrows in (1..=9).chain([12, 15, 16, 17, 20, 31, 33, 40]) {
                let rows = odd_rows(nrows, blocks, &mut next);
                let rb = blocks * Q8_BLOCK_BYTES;
                let row = |r: usize| &rows[r * rb..(r + 1) * rb];
                for n in (1..=17).chain([18, 33, 64]) {
                    let xs = inputs(n, blocks, &mut next);
                    let mut pairs = Q8Pairs::default();
                    pairs.fill(&xs);
                    let mut got = vec![f32::NAN; n * nrows];
                    rows_q8(&rows, rb, &pairs, |r, t, v| got[t * nrows + r] = v);
                    for (t, x) in xs.iter().enumerate() {
                        for r in 0..nrows {
                            let want = dot_scalar(row(r), &x.qs, &x.d);
                            let g = got[t * nrows + r];
                            assert_eq!(g.to_bits(), want.to_bits(), "{blocks} blocks, {nrows} rows, {n} inputs: row {r} input {t}: {g} vs {want}");
                        }
                    }
                    // Any range of rows, as threads take them, gives the same bits.
                    for (first, end) in [(0, nrows / 2), (nrows / 3, nrows), (1.min(nrows - 1), nrows), (nrows / 2, nrows / 2 + 1)] {
                        if first >= end {
                            continue;
                        }
                        let mut part = vec![f32::NAN; n * (end - first)];
                        rows_q8(&rows[first * rb..end * rb], rb, &pairs, |r, t, v| part[t * (end - first) + r] = v);
                        for t in 0..n {
                            for r in first..end {
                                assert_eq!(part[t * (end - first) + r - first].to_bits(), got[t * nrows + r].to_bits(), "rows {first}..{end} of {nrows}, {n} inputs");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn i8mm_rows_of_a_sub_range_match_the_whole() {
        if !runs_here() {
            return;
        }
        // A matrix split in chunks (as threads do) gives the same numbers.
        let mut next = rng(5);
        let (nrows, blocks) = (37, 6);
        let rows = random_rows(nrows, blocks, &mut next);
        let rb = blocks * Q8_BLOCK_BYTES;
        for n in [9, 64] {
            let xs = inputs(n, blocks, &mut next);
            let mut pairs = Q8Pairs::default();
            pairs.fill(&xs);
            let mut whole = vec![0f32; n * nrows];
            rows_q8(&rows, rb, &pairs, |r, t, v| whole[t * nrows + r] = v);
            for chunk in [1, 3, 8, 16, 24] {
                let mut parts = vec![f32::NAN; n * nrows];
                for first in (0..nrows).step_by(chunk) {
                    let end = (first + chunk).min(nrows);
                    rows_q8(&rows[first * rb..end * rb], rb, &pairs, |r, t, v| parts[t * nrows + first + r] = v);
                }
                assert!(parts.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()), "{n} inputs, chunks of {chunk}");
            }
        }
    }

    #[test]
    fn the_probe_self_test_passes_where_i8mm_runs() {
        // Runs SMMLA in this process only where detection said yes (on a Mac
        // with i8mm the OS reports it; test binaries never start a probe).
        if !runs_here() {
            return;
        }
        assert!(self_test());
        assert!(!probed() || cfg!(target_os = "linux"));
    }

    #[test]
    fn pairs_lay_out_inputs_and_scales() {
        let mut next = rng(3);
        let xs = inputs(3, 2, &mut next);
        let mut p = Q8Pairs::default();
        p.fill(&xs);
        assert_eq!((p.len(), p.blocks()), (3, 2));
        let bytes: Vec<i8> = p.qs.iter().flat_map(|w| w.to_ne_bytes()).map(|b| b as i8).collect();
        // Pair 1 is input 2 with itself.
        for (pair, (a, b)) in [(0, (0, 1)), (1, (2, 2))] {
            for blk in 0..2 {
                for c in 0..4 {
                    let o = (pair * 2 + blk) * 64 + c * 16;
                    assert_eq!(&bytes[o..o + 8], &xs[a].qs[blk * 32 + c * 8..blk * 32 + c * 8 + 8]);
                    assert_eq!(&bytes[o + 8..o + 16], &xs[b].qs[blk * 32 + c * 8..blk * 32 + c * 8 + 8]);
                }
                let d = &p.d[(pair * 2 + blk) * 4..(pair * 2 + blk) * 4 + 4];
                assert_eq!(d, &[xs[a].d[blk], xs[b].d[blk], xs[a].d[blk], xs[b].d[blk]]);
            }
        }
    }
}
