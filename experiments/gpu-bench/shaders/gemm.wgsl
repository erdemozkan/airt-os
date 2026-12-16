// A batch of float matrix products C = A B (z = 0..Z: attention heads),
// tiled like mm.wgsl: 64 x 64 outputs a workgroup, 4 x 4 a thread, k in
// chunks of 16 through shared memory, and each output's sum over k in order
// from 0. Strides in floats: A(i, k) = a[z * asz + i * asi + k * ask],
// B(k, j) = b[(z / grp) * bsz + k * bsk + j * bsj], C(i, j) = c[z * csz + i * csi + j * csj].
// M, N multiples of 64, K of 16. Attention: scores = Q K^T (k = head dim),
// out = W V (k = positions).
// causal (i = a query's position in a prompt from 0): 1 skips the tiles with
// every j > i (scores of later positions, which the engine does not compute);
// 2 ends the sum at k = i0 + 64 for the tile's rows i0 .. i0 + 63 (the later
// positions' weights are 0 there).
// FAST false: s = s + opq(a * b); FAST true: s = fma(a, b, s).
struct P { m: u32, n: u32, k: u32, zero: u32, asz: u32, asi: u32, ask: u32, grp: u32,
           bsz: u32, bsk: u32, bsj: u32, csz: u32, csi: u32, csj: u32, causal: u32, pad1: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;

fn opq4(x: vec4<f32>) -> vec4<f32> { return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(pc.zero)); }

var<workgroup> as_: array<vec4<f32>, 256>; // [k 0..16][i quad 0..16]
var<workgroup> bs: array<vec4<f32>, 256>;  // [k][j quad]

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i0 = wg.x * 64u;
    let j0 = wg.y * 64u;
    let z = wg.z;
    let ti = li & 15u;
    let tj = li >> 4u;
    if pc.causal == 1u && j0 > i0 + 63u { return; }
    var kend = pc.k;
    if pc.causal == 2u { kend = min(pc.k, i0 + 64u); }
    let ab = z * pc.asz;
    let bb = (z / pc.grp) * pc.bsz;
    var s0 = vec4<f32>(0.0); var s1 = vec4<f32>(0.0); var s2 = vec4<f32>(0.0); var s3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < kend; k0 += 16u) {
        // 1024 values of each tile, 4 per thread: A by (row li / 4, k (li % 4) * 4 ..), B by (k li / 16, col (li % 16) * 4 ..).
        let r = li >> 2u;
        let kk = (li & 3u) * 4u;
        for (var q = 0u; q < 4u; q++) {
            as_[(kk + q) * 16u + (r >> 2u)][r & 3u] = a[ab + (i0 + r) * pc.asi + (k0 + kk + q) * pc.ask];
        }
        let bk = li >> 4u;
        let bj = (li & 15u) * 4u;
        bs[bk * 16u + (li & 15u)] = vec4<f32>(b[bb + (k0 + bk) * pc.bsk + (j0 + bj) * pc.bsj], b[bb + (k0 + bk) * pc.bsk + (j0 + bj + 1u) * pc.bsj],
                                              b[bb + (k0 + bk) * pc.bsk + (j0 + bj + 2u) * pc.bsj], b[bb + (k0 + bk) * pc.bsk + (j0 + bj + 3u) * pc.bsj]);
        workgroupBarrier();
        for (var k = 0u; k < 16u; k++) {
            let x = as_[k * 16u + ti];
            let y = bs[k * 16u + tj];
            if FAST {
                s0 = fma(vec4<f32>(x.x), y, s0); s1 = fma(vec4<f32>(x.y), y, s1);
                s2 = fma(vec4<f32>(x.z), y, s2); s3 = fma(vec4<f32>(x.w), y, s3);
            } else {
                s0 = s0 + opq4(vec4<f32>(x.x) * y); s1 = s1 + opq4(vec4<f32>(x.y) * y);
                s2 = s2 + opq4(vec4<f32>(x.z) * y); s3 = s3 + opq4(vec4<f32>(x.w) * y);
            }
        }
        workgroupBarrier();
    }
    let i = i0 + ti * 4u;
    for (var j = 0u; j < 4u; j++) {
        let o = z * pc.csz + (j0 + tj * 4u + j) * pc.csj;
        c[o + i * pc.csi] = s0[j]; c[o + (i + 1u) * pc.csi] = s1[j];
        c[o + (i + 2u) * pc.csi] = s2[j]; c[o + (i + 3u) * pc.csi] = s3[j];
    }
}
