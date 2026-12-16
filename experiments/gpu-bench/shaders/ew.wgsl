// A stand-in for the small elementwise steps (rope, residual add, input
// quantization): y[i] = x[i] * 1.0001 + 0.5.
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= pc.n { return; }
    y[g.x] = x[g.x] * 1.0001 + 0.5;
}
