// RMS norm as rms.wgsl (the engine's recipe: mean = (sum of v * v in order,
// from 0) / n, scale = 1 / sqrt(mean + eps), y = (x * scale) * w), one
// thread a row: for many short rows (the q/k norms: 24 rows of 128 a token).
struct P { n: u32, rows: u32, zero: u32, pad1: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= pc.rows { return; }
    let o = g.x * pc.n;
    var s = 0.0;
    for (var i = 0u; i < pc.n; i += 4u) {
        let v = vec4<f32>(x[o + i], x[o + i + 1u], x[o + i + 2u], x[o + i + 3u]);
        let q = vec4<f32>(opq(v.x * v.x), opq(v.y * v.y), opq(v.z * v.z), opq(v.w * v.w));
        s = s + q.x; s = s + q.y; s = s + q.z; s = s + q.w;
    }
    let sc = 1.0 / sqrt(s / f32(pc.n) + 1e-6);
    for (var i = 0u; i < pc.n; i++) { y[o + i] = (x[o + i] * sc) * w[i]; }
}
