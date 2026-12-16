// Throughput ceilings of the device, one per MODE (built once per mode as
// ceil_mN, so that each has only its own registers; a workgroup of 256):
//   0: f32 fma, 8 independent vec4 chains a thread, pc.n steps
//   1: workgroup-memory reads, a vec4 a step (summed), pc.n steps
//   2: buffer reads, vec4 a step, a grid-strided sweep of pc.n vec4 per thread
//   3: i32 multiply-add, 8 independent vec4<i32> chains
//   4: unpacking: unpack4xI8 and conversion to vec4<f32>, a word a step
//      (plus an i32 multiply-add making the next word)
//   5: a matmul's inner step from workgroup memory: 2 vec4 reads, 16 fma (4 x 4 a thread)
//   6: the same with 8 x 8 a thread (4 vec4 reads, 64 fma a step), the next
//      step's operands read before this step's fma
//   7: 6, plus what an exact Q8_0 product also keeps: a running sum per
//      output, to which each block's (every 32 steps) integer sums are added
// The result goes to y only if it equals a value it never has (pc.pad is 0),
// so nothing is
// optimised away.
struct P { pad: u32, n: u32, seed: u32, total: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
var<workgroup> sh: array<vec4<f32>, 2048>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var r = 0.0;
    let f = f32(pc.seed + li);
    if MODE == 0u {
        var a0 = vec4<f32>(f); var a1 = a0 + 1.0; var a2 = a0 + 2.0; var a3 = a0 + 3.0;
        var a4 = a0 + 4.0; var a5 = a0 + 5.0; var a6 = a0 + 6.0; var a7 = a0 + 7.0;
        let m = vec4<f32>(0.999);
        let c = vec4<f32>(0.001);
        for (var i = 0u; i < pc.n; i++) {
            a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
            a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
        }
        r = dot(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7, vec4<f32>(1.0));
    } else if MODE == 1u {
        for (var i = li; i < 2048u; i += 256u) { sh[i] = vec4<f32>(f32(i)); }
        workgroupBarrier();
        var a = vec4<f32>(0.0); var b = vec4<f32>(0.0);
        for (var i = 0u; i < pc.n; i += 2u) {
            a += sh[(li + i * 17u) & 2047u];
            b += sh[(li + i * 17u + 1024u) & 2047u];
        }
        r = dot(a + b, vec4<f32>(1.0));
    } else if MODE == 2u {
        var a = vec4<f32>(0.0);
        for (var i = 0u; i < pc.n; i++) { a += x[g.x + i * pc.total]; }
        r = dot(a, vec4<f32>(1.0));
    } else if MODE == 3u {
        var a0 = vec4<i32>(i32(li)); var a1 = a0 + 1; var a2 = a0 + 2; var a3 = a0 + 3;
        var a4 = a0 + 4; var a5 = a0 + 5; var a6 = a0 + 6; var a7 = a0 + 7;
        let m = vec4<i32>(i32(pc.seed) | 3);
        let c = vec4<i32>(7);
        for (var i = 0u; i < pc.n; i++) {
            a0 = a0 * m + c; a1 = a1 * m + c; a2 = a2 * m + c; a3 = a3 * m + c;
            a4 = a4 * m + c; a5 = a5 * m + c; a6 = a6 * m + c; a7 = a7 * m + c;
        }
        let t = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
        r = f32(t.x + t.y + t.z + t.w);
    } else if MODE == 4u {
        var a = vec4<f32>(0.0);
        var w = pc.seed * (li + 1u);
        for (var i = 0u; i < pc.n; i++) {
            a += vec4<f32>(unpack4xI8(w));
            w = w * 1664525u + 1013904223u;
        }
        r = dot(a, vec4<f32>(1.0));
    } else if MODE == 5u {
        for (var i = li; i < 2048u; i += 256u) { sh[i] = vec4<f32>(f32(i & 7u)); }
        workgroupBarrier();
        let tr = li & 15u;
        let tt = li >> 4u;
        var a0 = vec4<f32>(0.0); var a1 = a0; var a2 = a0; var a3 = a0;
        for (var k = 0u; k < pc.n; k++) {
            let w = sh[(k & 31u) * 32u + tr];
            let x = sh[1024u + (k & 31u) * 32u + tt];
            a0 = fma(vec4<f32>(w.x), x, a0); a1 = fma(vec4<f32>(w.y), x, a1);
            a2 = fma(vec4<f32>(w.z), x, a2); a3 = fma(vec4<f32>(w.w), x, a3);
        }
        r = dot(a0 + a1 + a2 + a3, vec4<f32>(1.0));
    } else if MODE == 6u {
        for (var i = li; i < 2048u; i += 256u) { sh[i] = vec4<f32>(f32(i & 7u)); }
        workgroupBarrier();
        let tr = li & 15u;
        let tt = li >> 4u;
        var a0 = vec4<f32>(0.0); var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
        var b0 = a0; var b1 = a0; var b2 = a0; var b3 = a0; var b4 = a0; var b5 = a0; var b6 = a0; var b7 = a0;
        var w0 = sh[tr]; var w1 = sh[tr + 16u]; var x0 = sh[1024u + tt]; var x1 = sh[1024u + tt + 16u];
        for (var k = 0u; k < pc.n; k += 4u) {
            let kn = ((k + 4u) & 31u) * 32u;
            let nw0 = sh[kn + tr]; let nw1 = sh[kn + tr + 16u]; let nx0 = sh[1024u + kn + tt]; let nx1 = sh[1024u + kn + tt + 16u];
            a0 = fma(vec4<f32>(w0.x), x0, a0); a1 = fma(vec4<f32>(w0.y), x0, a1);
            a2 = fma(vec4<f32>(w0.z), x0, a2); a3 = fma(vec4<f32>(w0.w), x0, a3);
            a4 = fma(vec4<f32>(w1.x), x0, a4); a5 = fma(vec4<f32>(w1.y), x0, a5);
            a6 = fma(vec4<f32>(w1.z), x0, a6); a7 = fma(vec4<f32>(w1.w), x0, a7);
            b0 = fma(vec4<f32>(w0.x), x1, b0); b1 = fma(vec4<f32>(w0.y), x1, b1);
            b2 = fma(vec4<f32>(w0.z), x1, b2); b3 = fma(vec4<f32>(w0.w), x1, b3);
            b4 = fma(vec4<f32>(w1.x), x1, b4); b5 = fma(vec4<f32>(w1.y), x1, b5);
            b6 = fma(vec4<f32>(w1.z), x1, b6); b7 = fma(vec4<f32>(w1.w), x1, b7);
            w0 = nw0; w1 = nw1; x0 = nx0; x1 = nx1;
        }
        r = dot(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7, vec4<f32>(1.0));
    } else {
        for (var i = li; i < 2048u; i += 256u) { sh[i] = vec4<f32>(f32(i & 7u)); }
        workgroupBarrier();
        let tr = li & 15u;
        let tt = li >> 4u;
        var a0 = vec4<f32>(0.0); var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
        var b0 = a0; var b1 = a0; var b2 = a0; var b3 = a0; var b4 = a0; var b5 = a0; var b6 = a0; var b7 = a0;
        var s0 = a0; var s1 = a0; var s2 = a0; var s3 = a0; var s4 = a0; var s5 = a0; var s6 = a0; var s7 = a0;
        var t0 = a0; var t1 = a0; var t2 = a0; var t3 = a0; var t4 = a0; var t5 = a0; var t6 = a0; var t7 = a0;
        var w0 = sh[tr]; var w1 = sh[tr + 16u]; var x0 = sh[1024u + tt]; var x1 = sh[1024u + tt + 16u];
        for (var k = 0u; k < pc.n; k += 4u) {
            let kn = ((k + 4u) & 31u) * 32u;
            let nw0 = sh[kn + tr]; let nw1 = sh[kn + tr + 16u]; let nx0 = sh[1024u + kn + tt]; let nx1 = sh[1024u + kn + tt + 16u];
            a0 = fma(vec4<f32>(w0.x), x0, a0); a1 = fma(vec4<f32>(w0.y), x0, a1);
            a2 = fma(vec4<f32>(w0.z), x0, a2); a3 = fma(vec4<f32>(w0.w), x0, a3);
            a4 = fma(vec4<f32>(w1.x), x0, a4); a5 = fma(vec4<f32>(w1.y), x0, a5);
            a6 = fma(vec4<f32>(w1.z), x0, a6); a7 = fma(vec4<f32>(w1.w), x0, a7);
            b0 = fma(vec4<f32>(w0.x), x1, b0); b1 = fma(vec4<f32>(w0.y), x1, b1);
            b2 = fma(vec4<f32>(w0.z), x1, b2); b3 = fma(vec4<f32>(w0.w), x1, b3);
            b4 = fma(vec4<f32>(w1.x), x1, b4); b5 = fma(vec4<f32>(w1.y), x1, b5);
            b6 = fma(vec4<f32>(w1.z), x1, b6); b7 = fma(vec4<f32>(w1.w), x1, b7);
            w0 = nw0; w1 = nw1; x0 = nx0; x1 = nx1;
            if (k & 31u) == 28u {
                s0 += a0; s1 += a1; s2 += a2; s3 += a3; s4 += a4; s5 += a5; s6 += a6; s7 += a7;
                t0 += b0; t1 += b1; t2 += b2; t3 += b3; t4 += b4; t5 += b5; t6 += b6; t7 += b7;
                a0 = vec4<f32>(0.0); a1 = a0; a2 = a0; a3 = a0; a4 = a0; a5 = a0; a6 = a0; a7 = a0;
                b0 = a0; b1 = a0; b2 = a0; b3 = a0; b4 = a0; b5 = a0; b6 = a0; b7 = a0;
            }
        }
        a0 += s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7;
        r = dot(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7, vec4<f32>(1.0));
    }
    if r == bitcast<f32>(pc.pad | 0x33000000u) { y[g.x] = r; }
}
