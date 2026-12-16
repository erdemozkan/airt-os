// Attention scores, one thread per (query, head, position), the head's
// dimensions in order: out[q][h][p] = (sum over d of q * k) * scale; loads
// 16 dimensions at a time into registers. FAST false: s = s + opq(q * k);
// FAST true: s = fma(q, k, s). Head dimension a multiple of 16.
struct P { nq: u32, h: u32, kvh: u32, d: u32, l: u32, zero: u32, pad1: u32, pad2: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> qv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let id = g.x;
    let p = id % pc.l;
    let h = (id / pc.l) % pc.h;
    let q = id / (pc.l * pc.h);
    if q >= pc.nq { return; }
    if p > pc.l - pc.nq + q { out[id] = 0.0; return; }
    let kv = h / (pc.h / pc.kvh);
    let qo = (q * pc.h + h) * pc.d / 4u;
    let ko = (p * pc.kvh + kv) * pc.d / 4u;
    var s = 0.0;
    for (var i = 0u; i < pc.d / 4u; i += 4u) {
        let a0 = qv[qo + i]; let a1 = qv[qo + i + 1u]; let a2 = qv[qo + i + 2u]; let a3 = qv[qo + i + 3u];
        let b0 = k[ko + i]; let b1 = k[ko + i + 1u]; let b2 = k[ko + i + 2u]; let b3 = k[ko + i + 3u];
        for (var j = 0u; j < 4u; j++) {
            if FAST {
                s = fma(a0[j], b0[j], s);
            } else {
                s = s + opq(a0[j] * b0[j]);
            }
        }
        for (var j = 0u; j < 4u; j++) {
            if FAST { s = fma(a1[j], b1[j], s); } else { s = s + opq(a1[j] * b1[j]); }
        }
        for (var j = 0u; j < 4u; j++) {
            if FAST { s = fma(a2[j], b2[j], s); } else { s = s + opq(a2[j] * b2[j]); }
        }
        for (var j = 0u; j < 4u; j++) {
            if FAST { s = fma(a3[j], b3[j], s); } else { s = s + opq(a3[j] * b3[j]); }
        }
    }
    out[id] = s * 0.08838834764831845;
}
