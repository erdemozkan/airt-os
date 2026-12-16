// RMS norm of `rows` rows of n (n <= 4096), one workgroup a row, as the
// engine: mean = (sum of v * v in order, from 0) / n,
// scale = 1 / sqrt(mean + eps), y = (x * scale) * w.
// FAST false: the squares in parallel (each one rounding, so in any order)
// into shared memory, then one thread adds them in order.
// FAST true: a strided share per thread with fma, subgroup sums, then a tree.
struct P { n: u32, rows: u32, zero: u32, pad1: u32 }
var<push_constant> pc: P;
// A product rounded on its own, whatever the compiler would fuse: its bits
// xor a push constant that is always 0 (unknown to the compiler).
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pc.zero); }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

var<workgroup> sc: f32;
var<workgroup> part: array<f32, 8>;
var<workgroup> sq: array<f32, 4096>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let o = wg.x * pc.n;
    if FAST {
        var acc = 0.0;
        for (var i = li; i < pc.n; i += 256u) { acc = fma(x[o + i], x[o + i], acc); }
        let s = subgroupAdd(acc);
        if (li & 31u) == 0u { part[li >> 5u] = s; }
        workgroupBarrier();
        if li == 0u {
            let t = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
            sc = inverseSqrt(t / f32(pc.n) + 1e-6);
        }
    } else {
        for (var i = li; i < pc.n; i += 256u) { sq[i] = opq(x[o + i] * x[o + i]); }
        workgroupBarrier();
        if li == 0u {
            var s = 0.0;
            var i = 0u;
            for (; i + 8u <= pc.n; i += 8u) {
                let a = vec4<f32>(sq[i], sq[i + 1u], sq[i + 2u], sq[i + 3u]);
                let b = vec4<f32>(sq[i + 4u], sq[i + 5u], sq[i + 6u], sq[i + 7u]);
                s = s + a.x; s = s + a.y; s = s + a.z; s = s + a.w;
                s = s + b.x; s = s + b.y; s = s + b.z; s = s + b.w;
            }
            for (; i < pc.n; i++) { s = s + sq[i]; }
            sc = 1.0 / sqrt(s / f32(pc.n) + 1e-6);
        }
    }
    workgroupBarrier();
    for (var i = li; i < pc.n; i += 256u) { y[o + i] = (x[o + i] * sc) * w[i]; }
}
