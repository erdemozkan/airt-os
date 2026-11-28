// From-scratch WGSL Rotary Positional Embeddings (RoPE).
// Rotates adjacent pairs (x[2i], x[2i+1]) within each head of size `head_dim`.

struct RopeParams {
    total_pairs: u32,
    head_dim: u32,
    pos: u32,
    theta_base: f32,
}

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> x_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    if (pair_idx >= params.total_pairs) {
        return;
    }
    let half_head = params.head_dim / 2u;
    let dim_pair = pair_idx % half_head;
    let exponent = -2.0 * f32(dim_pair) / f32(params.head_dim);
    let freq = pow(params.theta_base, exponent);
    let angle = f32(params.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);

    let i0 = pair_idx * 2u;
    let i1 = i0 + 1u;
    let v0 = x_in[i0];
    let v1 = x_in[i1];

    x_out[i0] = v0 * c - v1 * s;
    x_out[i1] = v0 * s + v1 * c;
}
