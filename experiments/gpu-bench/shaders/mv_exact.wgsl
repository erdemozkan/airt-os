// Q8_0 matrix times one input (decode), exactly as the CPU's dot_scalar:
// per output, s = s + (dw * dx) * isum over the blocks in order, from 0.
// Weights repacked: wq the 32 bytes of each block ([row][block], 8 words),
// wd the f16 scales two to a word; inputs xq ([token][block], 8 words) and
// xd (f32 scales). y[token * rows + row].
// A workgroup takes RW rows of one token: first every (row, block) product
// (dw * dx) * isum in parallel (each is one rounding of exact values, so in
// any order), then one thread per row adds its products in block order.
struct P { rows: u32, nb: u32, ntok: u32, zero: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> wd: array<u32>;
@group(0) @binding(2) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const RW: u32 = 32u;
var<workgroup> part: array<f32, 3072>; // RW * 96 blocks at most

// The engine's f16_scale: integer operations and one exact conversion.
fn f16s(h: u32) -> f32 {
    let a = h & 0x7fffu;
    var m = 0u;
    if a >= 0x400u { m = (a << 13u) + (112u << 23u); } else if a != 0u { m = bitcast<u32>(f32(a)) - (24u << 23u); }
    return bitcast<f32>(m | ((h & 0x8000u) << 16u));
}
fn wscale(i: u32) -> f32 { return f16s((wd[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu); }
fn dot4(a: u32, b: u32) -> i32 {
    let x = bitcast<i32>(a);
    let w = bitcast<i32>(b);
    return extractBits(x, 0u, 8u) * extractBits(w, 0u, 8u) + extractBits(x, 8u, 8u) * extractBits(w, 8u, 8u)
         + extractBits(x, 16u, 8u) * extractBits(w, 16u, 8u) + (x >> 24u) * (w >> 24u);
}
fn isum(wi: u32, xi: u32) -> i32 {
    let w0 = wq[2u * wi]; let w1 = wq[2u * wi + 1u];
    let x0 = xq[2u * xi]; let x1 = xq[2u * xi + 1u];
    return dot4(w0.x, x0.x) + dot4(w0.y, x0.y) + dot4(w0.z, x0.z) + dot4(w0.w, x0.w)
         + dot4(w1.x, x1.x) + dot4(w1.y, x1.y) + dot4(w1.z, x1.z) + dot4(w1.w, x1.w);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r0 = wg.x * RW;
    let t = wg.y;
    let nb = pc.nb;
    for (var i = li; i < RW * nb; i += 256u) {
        let wi = (r0 + i / nb) * nb + i % nb;
        let xi = t * nb + i % nb;
        let c = wscale(wi) * xd[xi];
        part[i] = opq(c * f32(isum(wi, xi)));
    }
    workgroupBarrier();
    if li < RW {
        var s = 0.0;
        for (var b = 0u; b < nb; b++) {
            s = s + part[li * nb + b];
        }
        y[t * pc.rows + r0 + li] = s;
    }
}
