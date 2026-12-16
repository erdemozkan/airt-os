// Q8_0 matrix times a batch of inputs (a prompt), tiled: a workgroup of 256
// computes 64 rows x 64 inputs, each thread 4 x 4 outputs. Per block of 32
// values the weights and inputs are unpacked into shared memory as floats;
// each block's integer sums are then computed with float multiply-adds
// (exact in any order: every partial sum is an integer below 2^24), and
// added into each output, in block order:
//   FAST false: s = s + (dw * dx) * isum, as the CPU (the product through opq)
//   FAST true:  s = fma(dw * dx, isum, s)
// Layout as mv_exact; rows and inputs multiples of 64.
struct P { rows: u32, nb: u32, ntok: u32, zero: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
fn opq4(x: vec4<f32>) -> vec4<f32> { return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(pc.zero)); }
@group(0) @binding(0) var<storage, read> wq: array<u32>;
@group(0) @binding(1) var<storage, read> wd: array<u32>;
@group(0) @binding(2) var<storage, read> xq: array<u32>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> ws: array<vec4<f32>, 512>; // [k 0..32][row quad 0..16]
var<workgroup> xs: array<vec4<f32>, 512>; // [k][input quad]
var<workgroup> wsc: array<vec4<f32>, 16>;
var<workgroup> xsc: array<vec4<f32>, 16>;

fn f16s(h: u32) -> f32 {
    let a = h & 0x7fffu;
    var m = 0u;
    if a >= 0x400u { m = (a << 13u) + (112u << 23u); } else if a != 0u { m = bitcast<u32>(f32(a)) - (24u << 23u); }
    return bitcast<f32>(m | ((h & 0x8000u) << 16u));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r0 = wg.x * 64u;
    let t0 = wg.y * 64u;
    let nb = pc.nb;
    let tr = li & 15u;
    let tt = li >> 4u;
    // Loading: thread li unpacks 8 bytes of row (or input) li / 4, at value li % 4 * 8.
    let lr = li >> 2u;
    let lk = (li & 3u) * 8u;
    var s0 = vec4<f32>(0.0); var s1 = vec4<f32>(0.0); var s2 = vec4<f32>(0.0); var s3 = vec4<f32>(0.0);
    for (var b = 0u; b < nb; b++) {
        let wo = ((r0 + lr) * nb + b) * 8u + lk / 4u;
        let xo = ((t0 + lr) * nb + b) * 8u + lk / 4u;
        let wa = bitcast<vec2<i32>>(vec2<u32>(wq[wo], wq[wo + 1u]));
        let xa = bitcast<vec2<i32>>(vec2<u32>(xq[xo], xq[xo + 1u]));
        for (var q = 0u; q < 4u; q++) {
            ws[(lk + q) * 16u + (lr >> 2u)][lr & 3u] = f32(extractBits(wa.x, q * 8u, 8u));
            ws[(lk + 4u + q) * 16u + (lr >> 2u)][lr & 3u] = f32(extractBits(wa.y, q * 8u, 8u));
            xs[(lk + q) * 16u + (lr >> 2u)][lr & 3u] = f32(extractBits(xa.x, q * 8u, 8u));
            xs[(lk + 4u + q) * 16u + (lr >> 2u)][lr & 3u] = f32(extractBits(xa.y, q * 8u, 8u));
        }
        if li < 64u {
            let i = (r0 + li) * nb + b;
            wsc[li >> 2u][li & 3u] = f16s((wd[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
        } else if li < 128u {
            let j = li - 64u;
            xsc[j >> 2u][j & 3u] = xd[(t0 + j) * nb + b];
        }
        workgroupBarrier();
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        for (var k = 0u; k < 32u; k++) {
            let w = ws[k * 16u + tr];
            let x = xs[k * 16u + tt];
            a0 = fma(vec4<f32>(w.x), x, a0);
            a1 = fma(vec4<f32>(w.y), x, a1);
            a2 = fma(vec4<f32>(w.z), x, a2);
            a3 = fma(vec4<f32>(w.w), x, a3);
        }
        let dw = wsc[tr];
        let dx = xsc[tt];
        if FAST {
            s0 = fma(vec4<f32>(dw.x) * dx, a0, s0);
            s1 = fma(vec4<f32>(dw.y) * dx, a1, s1);
            s2 = fma(vec4<f32>(dw.z) * dx, a2, s2);
            s3 = fma(vec4<f32>(dw.w) * dx, a3, s3);
        } else {
            s0 = s0 + opq4((vec4<f32>(dw.x) * dx) * a0);
            s1 = s1 + opq4((vec4<f32>(dw.y) * dx) * a1);
            s2 = s2 + opq4((vec4<f32>(dw.z) * dx) * a2);
            s3 = s3 + opq4((vec4<f32>(dw.w) * dx) * a3);
        }
        workgroupBarrier();
    }
    let r = r0 + tr * 4u;
    for (var j = 0u; j < 4u; j++) {
        let o = (t0 + tt * 4u + j) * pc.rows + r;
        y[o] = s0[j]; y[o + 1u] = s1[j]; y[o + 2u] = s2[j]; y[o + 3u] = s3[j];
    }
}
