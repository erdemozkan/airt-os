// From-scratch WGSL numerically-stable Softmax: exp(x[i] - max) / sum(exp(x - max))

struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    var max_v: f32 = x[0];
    for (var i: u32 = 1u; i < params.len; i = i + 1u) {
        max_v = max(max_v, x[i]);
    }
    var sum_exp: f32 = 0.0;
    for (var i: u32 = 0u; i < params.len; i = i + 1u) {
        sum_exp = sum_exp + exp(x[i] - max_v);
    }
    out_buf[idx] = exp(x[idx] - max_v) / sum_exp;
}
