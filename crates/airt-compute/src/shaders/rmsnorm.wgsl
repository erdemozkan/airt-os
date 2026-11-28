// From-scratch WGSL RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]

struct Params {
    len: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    var sum_sq: f32 = 0.0;
    for (var i: u32 = 0u; i < params.len; i = i + 1u) {
        let v = x[i];
        sum_sq = sum_sq + v * v;
    }
    let inv_rms = inverseSqrt(sum_sq / f32(params.len) + params.eps);
    out_buf[idx] = x[idx] * inv_rms * weight[idx];
}
