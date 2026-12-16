// e^x for every f32 x, correctly rounded, in integer arithmetic only (no
// float operation can be fused, flushed or reordered): the same algorithm as
// src/iexp.rs, which documents it. out[i] = bits of e^x for the input bits
// base + i. cst: 2^(j/128) in Q63 (j < 128, words 0..256), ln2/128 in Q70 and
// its next 32 bits (256..259), 1/n! in Q62 for n = 2..6 (260..270).
struct P { base: u32, n: u32, pad0: u32, pad1: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> cst: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

fn c64(i: u32) -> u64 { return u64(cst[i]) | (u64(cst[i + 1u]) << 32u); }

// (a * b) >> sh, sh in 62..=70, of the 128-bit product (from 32-bit halves).
fn mulshr(a: u64, b: u64, sh: u32) -> u64 {
    let m = 0xfffffffflu;
    let a0 = a & m; let a1 = a >> 32u; let b0 = b & m; let b1 = b >> 32u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 32u) + (p01 & m) + (p10 & m);
    let lo = (p00 & m) | (mid << 32u);
    let hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
    if sh >= 64u { return hi >> (sh - 64u); }
    return (hi << (64u - sh)) | (lo >> sh);
}

// sign(a) * ((|a| * b) >> sh)
fn smulshr(a: i64, b: u64, sh: u32) -> i64 {
    let neg = a < 0li;
    let p = i64(mulshr(u64(select(a, -a, neg)), b, sh));
    return select(p, -p, neg);
}

fn exp_bits(xb: u32) -> u32 {
    let ax = xb & 0x7fffffffu;
    if ax > 0x7f800000u { return xb | 0x400000u; }       // NaN: made quiet
    if ax < 0x32800000u { return 0x3f800000u; }          // |x| < 2^-26: 1
    let neg = (xb >> 31u) != 0u;
    if !neg && ax > 0x42b20000u { return 0x7f800000u; }  // x > 89: inf
    if neg && ax > 0x42d00000u { return 0u; }            // x < -104: 0
    // x * 2^70 modulo 2^64 (exact: |x| >= 2^-26 has no bits below 2^-49).
    var xf = u64((ax & 0x7fffffu) | 0x800000u) << ((ax >> 23u) - 80u);
    if neg { xf = 0lu - xf; }
    // k near x * 128 / ln2; r = x - k ln2/128 in Q70, |r| < 2^-8.4.
    let k = i32(round(bitcast<f32>(xb) * 184.6649652337873));
    let kk = i64(k);
    let t = kk * i64(cst[258u]);
    var r = i64(xf - u64(kk) * c64(256u) - u64(t >> 32u));
    if (u64(t) & 0xfffffffflu) >= 0x80000000lu { r = r - 1li; }
    // e^r - 1 = r * (1 + r * (1/2 + r * (1/6 + r * (1/24 + r * (1/120 + r / 720))))), Q62 inside, Q70 out.
    var acc = c64(268u);
    acc = c64(266u) + u64(smulshr(r, acc, 70u));
    acc = c64(264u) + u64(smulshr(r, acc, 70u));
    acc = c64(262u) + u64(smulshr(r, acc, 70u));
    acc = c64(260u) + u64(smulshr(r, acc, 70u));
    acc = (1lu << 62u) + u64(smulshr(r, acc, 70u));
    let p = smulshr(r, acc, 62u);
    // 2^(k/128) e^r = 2^(k >> 7) * T[k & 127] * (1 + p), T in Q63.
    let tj = c64(2u * u32(k & 127));
    var big = tj + u64(smulshr(p, tj, 70u));
    var eo = (k >> 7u) + 127;
    if (big >> 63u) == 0lu { big = big << 1u; eo = eo - 1; }
    if eo >= 1 {
        var q = u32(big >> 40u);
        if (big & 0xfffffffffflu) >= 0x8000000000lu { q = q + 1u; }
        if q == 0x1000000u { q = 0x800000u; eo = eo + 1; }
        if eo >= 255 { return 0x7f800000u; }
        return (u32(eo) << 23u) | (q & 0x7fffffu);
    }
    // Subnormal: in units of 2^-149, big * 2^(eo - 41).
    let sh = u32(41 - eo);
    if sh > 64u { return 0u; }
    if sh == 64u { return select(0u, 1u, big > 0x8000000000000000lu); }
    var q = u32(big >> sh);
    if (big & ((1lu << sh) - 1lu)) >= (1lu << (sh - 1u)) { q = q + 1u; }
    return q;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= pc.n { return; }
    out[g.x] = exp_bits(pc.base + g.x);
}
