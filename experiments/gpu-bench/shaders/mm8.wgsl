// mm.wgsl with bigger tiles: a workgroup of 128 computes 128 rows x 64
// inputs, each thread 8 x 8 outputs (16 floats from shared memory per 64
// multiply-adds instead of 8 per 16). Same arithmetic, same order:
//   FAST false: s = s + opq((dw * dx) * isum); FAST true: s = fma(dw * dx, isum, s).
// Rows a multiple of 128, inputs of 64.
struct P { rows: u32, nb: u32, ntok: u32, zero: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> wq: array<u32>;
@group(0) @binding(1) var<storage, read> wd: array<u32>;
@group(0) @binding(2) var<storage, read> xq: array<u32>;
@group(0) @binding(3) var<storage, read> xd: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> ws: array<vec4<f32>, 1024>; // [k 0..32][row quad 0..32]
var<workgroup> xs: array<vec4<f32>, 512>;  // [k][input quad 0..16]
var<workgroup> wsc: array<vec4<f32>, 32>;
var<workgroup> xsc: array<vec4<f32>, 16>;

fn opq4(x: vec4<f32>) -> vec4<f32> { return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(pc.zero)); }
fn f16s(h: u32) -> f32 {
    let a = h & 0x7fffu;
    var m = 0u;
    if a >= 0x400u { m = (a << 13u) + (112u << 23u); } else if a != 0u { m = bitcast<u32>(f32(a)) - (24u << 23u); }
    return bitcast<f32>(m | ((h & 0x8000u) << 16u));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r0 = wg.x * 128u;
    let t0 = wg.y * 64u;
    let nb = pc.nb;
    let tr = li & 15u;  // rows 8 tr .. 8 tr + 8 (quads 2 tr, 2 tr + 1)
    let tt = li >> 4u;  // inputs 8 tt .. (quads 2 tt, 2 tt + 1)
    var s: array<vec4<f32>, 16>;
    for (var i = 0u; i < 16u; i++) { s[i] = vec4<f32>(0.0); }
    for (var b = 0u; b < nb; b++) {
        // Weights: 128 rows x 8 words, 8 words a thread (one row); inputs: 64 x 8 words, 4 a thread.
        let wo = ((r0 + li) * nb + b) * 8u;
        for (var w = 0u; w < 8u; w++) {
            let v = bitcast<i32>(wq[wo + w]);
            for (var q = 0u; q < 4u; q++) { ws[(w * 4u + q) * 32u + (li >> 2u)][li & 3u] = f32(extractBits(v, q * 8u, 8u)); }
        }
        let xr = li >> 1u;
        let xo = ((t0 + xr) * nb + b) * 8u + (li & 1u) * 4u;
        for (var w = 0u; w < 4u; w++) {
            let v = bitcast<i32>(xq[xo + w]);
            for (var q = 0u; q < 4u; q++) { xs[((li & 1u) * 16u + w * 4u + q) * 16u + (xr >> 2u)][xr & 3u] = f32(extractBits(v, q * 8u, 8u)); }
        }
        let i = (r0 + li) * nb + b;
        wsc[li >> 2u][li & 3u] = f16s((wd[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
        if li < 64u { xsc[li >> 2u][li & 3u] = xd[(t0 + li) * nb + b]; }
        workgroupBarrier();
        var a: array<vec4<f32>, 16>;
        for (var j = 0u; j < 16u; j++) { a[j] = vec4<f32>(0.0); }
        for (var k = 0u; k < 32u; k++) {
            let w0 = ws[k * 32u + 2u * tr];
            let w1 = ws[k * 32u + 2u * tr + 1u];
            let x0 = xs[k * 16u + 2u * tt];
            let x1 = xs[k * 16u + 2u * tt + 1u];
            // a[2 * row + half]: row 0..8 of this thread, inputs 4 half .. 4 half + 4.
            a[0] = fma(vec4<f32>(w0.x), x0, a[0]); a[1] = fma(vec4<f32>(w0.x), x1, a[1]);
            a[2] = fma(vec4<f32>(w0.y), x0, a[2]); a[3] = fma(vec4<f32>(w0.y), x1, a[3]);
            a[4] = fma(vec4<f32>(w0.z), x0, a[4]); a[5] = fma(vec4<f32>(w0.z), x1, a[5]);
            a[6] = fma(vec4<f32>(w0.w), x0, a[6]); a[7] = fma(vec4<f32>(w0.w), x1, a[7]);
            a[8] = fma(vec4<f32>(w1.x), x0, a[8]); a[9] = fma(vec4<f32>(w1.x), x1, a[9]);
            a[10] = fma(vec4<f32>(w1.y), x0, a[10]); a[11] = fma(vec4<f32>(w1.y), x1, a[11]);
            a[12] = fma(vec4<f32>(w1.z), x0, a[12]); a[13] = fma(vec4<f32>(w1.z), x1, a[13]);
            a[14] = fma(vec4<f32>(w1.w), x0, a[14]); a[15] = fma(vec4<f32>(w1.w), x1, a[15]);
        }
        let d0 = wsc[2u * tr];
        let d1 = wsc[2u * tr + 1u];
        let e0 = xsc[2u * tt];
        let e1 = xsc[2u * tt + 1u];
        for (var r = 0u; r < 8u; r++) {
            var dw = d0[r & 3u];
            if r >= 4u { dw = d1[r & 3u]; }
            for (var h = 0u; h < 2u; h++) {
                var dx = e0;
                if h == 1u { dx = e1; }
                let c = vec4<f32>(dw) * dx;
                if FAST { s[2u * r + h] = fma(c, a[2u * r + h], s[2u * r + h]); } else { s[2u * r + h] = s[2u * r + h] + opq4(c * a[2u * r + h]); }
            }
        }
        workgroupBarrier();
    }
    for (var r = 0u; r < 8u; r++) {
        for (var h = 0u; h < 2u; h++) {
            for (var j = 0u; j < 4u; j++) {
                y[(t0 + 8u * tt + 4u * h + j) * pc.rows + r0 + 8u * tr + r] = s[2u * r + h][j];
            }
        }
    }
}
