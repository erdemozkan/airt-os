// Single operations the exact engine needs, for comparison with the CPU:
// out[4i..4i+4] = a / b, sqrt(a), 1 / sqrt(a), (a + b) - b.
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if i >= pc.n { return; }
    let x = a[i];
    let y = b[i];
    out[4u * i] = x / y;
    out[4u * i + 1u] = sqrt(x);
    out[4u * i + 2u] = 1.0 / sqrt(x);
    out[4u * i + 3u] = (x + y) - y;
}
