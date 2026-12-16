//! e^x for f32 in integer arithmetic only, meant to give the correctly
//! rounded result (and so the engine's `expf::exp_f32`, bit for bit) on a
//! GPU without f64. The shader shaders/exp_int.wgsl is the same algorithm
//! step for step; this is its CPU twin, to check the algorithm apart from
//! the GPU.
//!
//! - NaN: made quiet; |x| < 2^-26: 1; x > 89: inf; x < -104: 0.
//! - X = x * 2^70 modulo 2^64 (exact, since |x| >= 2^-26).
//! - k = round(x * 128/ln2) in f32 (k only has to be near: |r| stays below
//!   ln2/256 plus a little), r = x - k ln2/128 in Q70 with ln2/128 to 102
//!   bits (error under 2^-70.9).
//! - e^r - 1 by its Taylor polynomial of degree 6 (remainder under 2^-72),
//!   Horner in Q62, the last product in Q70.
//! - e^x = 2^(k >> 7) * T[k & 127] * (1 + p) with T = 2^(j/128) in Q63
//!   (|error| <= 1/2 unit), the product to Q63: relative error a few 2^-63.
//! - Rounded to 24 bits (or to the subnormal grid) by the dropped bits.
//!
//! The constants come from exact integer arithmetic here (ln 2 from its
//! series, 2^(j/128) from e^(j ln2/128) in Q124), not from floats.

pub struct Consts {
    /// The words the shader reads (see exp_int.wgsl).
    pub words: Vec<u32>,
    t: [u64; 128],
    c_hi: u64,
    c_lo: u64,
    /// 1/n! in Q62, n = 2..=6.
    a: [u64; 5],
}

/// (a * b) >> 124 for Q124 numbers below 2^125 (error under 2 units).
fn mul124(a: u128, b: u128) -> u128 {
    let (a1, a0) = (a >> 64, a & u64::MAX as u128);
    let (b1, b0) = (b >> 64, b & u64::MAX as u128);
    ((a1 * b1) << 4) + ((a1 * b0 + a0 * b1) >> 60) + ((a0 * b0) >> 124)
}

pub fn consts() -> Consts {
    // ln 2 = sum over k >= 1 of 1 / (k 2^k), in Q127 (error under 2^-119).
    let ln2_127: u128 = (1..127u32).map(|k| (1u128 << (127 - k)) / k as u128).sum();
    // ln2/128 * 2^102 = ln2 * 2^95.
    let c = ln2_127 >> 32;
    let (c_hi, c_lo) = ((c >> 32) as u64, (c & 0xffff_ffff) as u64);
    let ln2_124 = ln2_127 >> 3;
    let mut t = [0u64; 128];
    for (j, tj) in t.iter_mut().enumerate() {
        // e^y, y = j ln2 / 128 < 0.7, by its Taylor series in Q124.
        let y = ln2_124 / 128 * j as u128;
        let (mut sum, mut term) = (1u128 << 124, 1u128 << 124);
        for n in 1..60u128 {
            term = mul124(term, y) / n;
            sum += term;
        }
        *tj = ((sum + (1 << 60)) >> 61) as u64; // to Q63, rounded
    }
    let fact = [2u64, 6, 24, 120, 720];
    let a = fact.map(|f| ((1u64 << 62) + f / 2) / f);
    let mut words = Vec::new();
    for tj in t {
        words.extend_from_slice(&[tj as u32, (tj >> 32) as u32]);
    }
    words.extend_from_slice(&[c_hi as u32, (c_hi >> 32) as u32, c_lo as u32, 0]);
    for v in a {
        words.extend_from_slice(&[v as u32, (v >> 32) as u32]);
    }
    Consts { words, t, c_hi, c_lo, a }
}

fn mulshr(a: u64, b: u64, sh: u32) -> u64 {
    ((a as u128 * b as u128) >> sh) as u64
}

fn smulshr(a: i64, b: u64, sh: u32) -> i64 {
    let p = mulshr(a.unsigned_abs(), b, sh) as i64;
    if a < 0 {
        -p
    } else {
        p
    }
}

/// The bits of e^x for the f32 with bits `xb`.
pub fn exp_bits(xb: u32, c: &Consts) -> u32 {
    let ax = xb & 0x7fff_ffff;
    if ax > 0x7f80_0000 {
        return xb | 0x40_0000;
    }
    if ax < 0x3280_0000 {
        return 0x3f80_0000;
    }
    let neg = xb >> 31 != 0;
    if !neg && ax > 0x42b2_0000 {
        return 0x7f80_0000;
    }
    if neg && ax > 0x42d0_0000 {
        return 0;
    }
    let mut xf = (((ax & 0x7f_ffff) | 0x80_0000) as u64) << ((ax >> 23) - 80);
    if neg {
        xf = xf.wrapping_neg();
    }
    let k = (f32::from_bits(xb) * 184.664_965_233_787_3_f32).round_ties_even() as i32;
    let kk = k as i64;
    let t = kk * c.c_lo as i64;
    let mut r = xf.wrapping_sub((kk as u64).wrapping_mul(c.c_hi)).wrapping_sub((t >> 32) as u64) as i64;
    if (t as u64 & 0xffff_ffff) >= 0x8000_0000 {
        r -= 1;
    }
    let mut acc = c.a[4];
    for &an in [c.a[3], c.a[2], c.a[1], c.a[0], 1u64 << 62].iter() {
        acc = an.wrapping_add(smulshr(r, acc, 70) as u64);
    }
    let p = smulshr(r, acc, 62);
    let tj = c.t[(k & 127) as usize];
    let mut big = tj.wrapping_add(smulshr(p, tj, 70) as u64);
    let mut eo = (k >> 7) + 127;
    if big >> 63 == 0 {
        big <<= 1;
        eo -= 1;
    }
    if eo >= 1 {
        let mut q = (big >> 40) as u32;
        if big & 0xff_ffff_ffff >= 0x80_0000_0000 {
            q += 1;
        }
        if q == 0x100_0000 {
            q = 0x80_0000;
            eo += 1;
        }
        if eo >= 255 {
            return 0x7f80_0000;
        }
        return ((eo as u32) << 23) | (q & 0x7f_ffff);
    }
    let sh = (41 - eo) as u32;
    if sh > 64 {
        return 0;
    }
    if sh == 64 {
        return (big > 1 << 63) as u32;
    }
    let mut q = (big >> sh) as u32;
    if big & ((1u64 << sh) - 1) >= 1u64 << (sh - 1) {
        q += 1;
    }
    q
}
