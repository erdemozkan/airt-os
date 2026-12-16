// Attention's weighted sum of values, one thread per (query, head, dim),
// positions in order (each query sees positions up to its own):
// out[q][h][d] = sum over p of w[q][h][p] * v[p][h / group][d].
// Loads go 16 positions at a time into registers, then the 16 steps.
// FAST false: s = s + opq(w * v); FAST true: s = fma(w, v, s).
struct P { nq: u32, h: u32, kvh: u32, d: u32, l: u32, zero: u32, pad1: u32, pad2: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let id = g.x;
    let d = id % pc.d;
    let h = (id / pc.d) % pc.h;
    let q = id / (pc.d * pc.h);
    if q >= pc.nq { return; }
    let len = pc.l - pc.nq + q + 1u;
    let kv = h / (pc.h / pc.kvh);
    let wo = (q * pc.h + h) * pc.l;
    let stride = pc.kvh * pc.d;
    let vo = kv * pc.d + d;
    var s = 0.0;
    var p = 0u;
    var wv: array<f32, 16>;
    var vv: array<f32, 16>;
    for (; p + 16u <= len; p += 16u) {
        for (var j = 0u; j < 16u; j++) { wv[j] = w[wo + p + j]; vv[j] = v[(p + j) * stride + vo]; }
        for (var j = 0u; j < 16u; j++) {
            if FAST { s = fma(wv[j], vv[j], s); } else { s = s + opq(wv[j] * vv[j]); }
        }
    }
    for (; p < len; p++) {
        if FAST { s = fma(w[wo + p], v[p * stride + vo], s); } else { s = s + opq(w[wo + p] * v[p * stride + vo]); }
    }
    out[id] = s;
}
