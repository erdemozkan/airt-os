// Q8_0 matrix times one input, fast and not exact: one 32-lane subgroup per
// row, each lane a strided share of the blocks with fused multiply-adds,
// then a subgroup sum (the order the hardware picks). Layout as mv_exact.
struct P { rows: u32, nb: u32, ntok: u32, pad: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> wd: array<u32>;
@group(0) @binding(2) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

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
    let row = wg.x * 8u + (li >> 5u);
    let lane = li & 31u;
    let t = wg.y;
    let nb = pc.nb;
    var acc = 0.0;
    for (var b = lane; b < nb; b += 32u) {
        let wi = row * nb + b;
        let xi = t * nb + b;
        acc = fma(wscale(wi) * xd[xi], f32(isum(wi, xi)), acc);
    }
    let s = subgroupAdd(acc);
    if lane == 0u {
        y[t * pc.rows + row] = s;
    }
}
