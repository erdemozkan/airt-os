// The platform's exp() on the inputs base .. base + n (as f32 bits).
struct P { base: u32, n: u32, pad0: u32, pad1: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> cst: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= pc.n { return; }
    out[g.x] = bitcast<u32>(exp(bitcast<f32>(pc.base + g.x)));
}
