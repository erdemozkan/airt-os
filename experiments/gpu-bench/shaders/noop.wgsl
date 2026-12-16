// The smallest useful dispatch (call cost): one workgroup of 32 lanes, each
// adding one to its counter.
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    buf[g.x] = buf[g.x] + 1u;
}
