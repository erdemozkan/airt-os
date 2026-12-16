// The per-block float step of the CPU recipe on raw floats, for the
// compiler-chain test: out[r] = fold over k of s = s + (a * b) * c, from 0.
// RAW: as written; FAST false: the product through opq; FAST true:
// s = fma(a * b, c, s).
struct P { rows: u32, n: u32, zero: u32, pad1: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> c: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let r = g.x;
    if r >= pc.rows { return; }
    var s = 0.0;
    for (var k = 0u; k < pc.n; k++) {
        let i = r * pc.n + k;
        if RAW { s = s + (a[i] * b[i]) * c[i]; } else if FAST { s = fma(a[i] * b[i], c[i], s); } else { s = s + opq((a[i] * b[i]) * c[i]); }
    }
    out[r] = s;
}
