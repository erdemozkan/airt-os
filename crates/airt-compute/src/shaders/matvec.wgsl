// From-scratch WGSL matrix-vector multiplication: y = A * x
// A is [rows, cols] row-major, x is [cols], y is [rows].

struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> vec_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> vec_y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= dims.rows) {
        return;
    }
    var acc: f32 = 0.0;
    let base = row * dims.cols;
    for (var col: u32 = 0u; col < dims.cols; col = col + 1u) {
        acc = acc + mat_a[base + col] * vec_x[col];
    }
    vec_y[row] = acc;
}
