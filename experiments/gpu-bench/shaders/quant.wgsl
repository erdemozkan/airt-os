// Quantizing an activation vector to Q8_0 as the engine's Q8Vec::quantize:
// per block of 32, amax, scale = amax / 127, inv = 1 / scale (0 for 0),
// q = round-to-even(x * inv), d = the scale rounded to f16 and back
// (integer operations as f32_to_f16_bits and f16_scale). One thread a block.
struct P { nblocks: u32, pad0: u32, pad1: u32, pad2: u32 }
var<push_constant> pc: P;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> qs: array<u32>;
@group(0) @binding(2) var<storage, read_write> d: array<f32>;

fn f16s(h: u32) -> f32 {
    let a = h & 0x7fffu;
    var m = 0u;
    if a >= 0x400u { m = (a << 13u) + (112u << 23u); } else if a != 0u { m = bitcast<u32>(f32(a)) - (24u << 23u); }
    return bitcast<f32>(m | ((h & 0x8000u) << 16u));
}
fn to_f16(f: f32) -> u32 {
    let x = bitcast<u32>(f);
    let sign = (x >> 16u) & 0x8000u;
    let a = x & 0x7fffffffu;
    if a >= 0x47800000u { return sign | select(0x7c00u, 0x7e00u, a > 0x7f800000u); }
    if a < 0x38800000u { return sign | u32(round(bitcast<f32>(a) * 16777216.0)); }
    let e = a - 0x38000000u;
    return sign | ((e + 0x0fffu + ((e >> 13u) & 1u)) >> 13u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let blk = g.x;
    if blk >= pc.nblocks { return; }
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) { amax = max(amax, abs(x[blk * 32u + i])); }
    let scale = amax / 127.0;
    var inv = 0.0;
    if scale != 0.0 { inv = 1.0 / scale; }
    for (var w = 0u; w < 8u; w++) {
        var word = 0u;
        for (var j = 0u; j < 4u; j++) {
            let q = i32(round(x[blk * 32u + w * 4u + j] * inv));
            word = word | ((bitcast<u32>(q) & 0xffu) << (8u * j));
        }
        qs[blk * 8u + w] = word;
    }
    d[blk] = f16s(to_f16(scale));
}
