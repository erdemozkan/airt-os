//! gpu-bench: GPU phase 1 measurements. Vulkan compute (raw FFI, src/vk.rs)
//! against the CPU engine (airt-engine, unchanged), the same binary in the
//! libkrun guest (Venus) and on the Mac (MoltenVK, GPU_BENCH_VULKAN=path).
//!
//!   gpu-bench info | ceil | calls | exact | exp [full] | attn
//!             | matmul MODEL | skeleton [prompt] MODEL | cpu MODEL | iexp-cpu
//!
//! - info: the device, and its extension names.
//! - ceil: throughput ceilings (f32 fma, i32, unpacking, workgroup memory,
//!   buffer reads, a matmul's inner step), shaders/ceil.wgsl.
//! - calls: submit + wait of a tiny dispatch (fence wait, polling), and many
//!   dispatches in one command buffer.
//! - exact: the CPU recipe's float step on adversarial inputs (with and without
//!   NoContraction, float controls, explicit fma), single operations (/, sqrt),
//!   and activation quantization, each against the CPU.
//! - exp: an integer-only e^x (shaders/exp_int.wgsl) against the engine's
//!   correctly rounded exp_f32, on a sample or all 2^32 inputs, and the
//!   platform exp(); speeds.
//! - attn: RMS norm and attention steps with sums in order, against fast forms.
//! - matmul: Qwen3-0.6B's real Q8_0 matrices, one input (decode) and batches,
//!   exact and fast shaders, bit-for-bit check against the engine, timings,
//!   and the engine's own time on 4 threads. GPU_BENCH_MM=NAME:ROWS:TOKENS,...
//!   picks the batched shaders (the tile each workgroup computes),
//!   GPU_BENCH_N one batch size.
//! - skeleton: one decode step and one 512-token prompt pass of the whole
//!   model's dispatches (real weights, stand-in small steps) in one command
//!   buffer: the GPU time an engine would need; the prompt pass also with
//!   causal attention and the q/k norms one thread a row (rms_rows.wgsl).
//!   `skeleton prompt MODEL`: the prompt pass only; GPU_BENCH_ONLY=CAT,...:
//!   only those steps, for a breakdown (see skeleton()).
//! - cpu: the engine's own prompt and decode speed (4 threads).
//! - iexp-cpu: the integer exp's CPU twin against exp_f32 on all 2^32 inputs.
//!
//! GPU_BENCH_SPV_DIR=DIR: take NAME.spv from DIR when it is there, in place
//! of the built-in shader of that name (for trying a variant).

mod iexp;
mod vk;

use airt_engine::gguf::GgufHeader;
use airt_engine::infer::{Engine, Logits, VecKv};
use airt_engine::model::{Mat, Model};
use airt_engine::pool::Pool;
use airt_engine::quant::{self, Q8Vec};
use std::time::Instant;
use vk::{fail, Buf, Cmd, Gpu, Pipe};

macro_rules! spv_table {
    ($($n:literal)*) => {
        &[$(
            ($n, include_bytes!(concat!("../spv/", $n, ".spv")) as &[u8]),
            (concat!($n, ".plain"), include_bytes!(concat!("../spv/", $n, ".plain.spv")) as &[u8]),
            (concat!($n, ".fc"), include_bytes!(concat!("../spv/", $n, ".fc.spv")) as &[u8]),
            (concat!($n, ".fconly"), include_bytes!(concat!("../spv/", $n, ".fconly.spv")) as &[u8]),
        )*]
    };
}

const SHADERS: &[(&str, &[u8])] = spv_table!(
    "noop" "ceil_m0" "ceil_m1" "ceil_m2" "ceil_m3" "ceil_m4" "ceil_m5" "ceil_m6" "ceil_m7" "rms_rows" "mv_exact" "mv_fast" "ops" "quant" "exp_int" "exp_plain" "ew" "mm_exact" "mm_fast"
    "recipe_raw" "recipe_exact" "recipe_fast" "rms_exact" "rms_fast" "attn_pv_exact" "attn_pv_fast"
    "attn_scores_exact" "attn_scores_fast" "gemm_exact" "gemm_fast"
);

/// A built-in shader, or NAME.spv from GPU_BENCH_SPV_DIR if that has one (for trying variants).
fn shader(name: &str) -> &'static [u8] {
    if let Ok(dir) = std::env::var("GPU_BENCH_SPV_DIR") {
        if let Ok(b) = std::fs::read(format!("{dir}/{name}.spv")) {
            return Box::leak(b.into_boxed_slice());
        }
    }
    SHADERS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b).unwrap_or_else(|| fail(&format!("no shader {name}")))
}

// ---------------------------------------------------------------------------
// Small helpers.

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Roughly normal, mean 0, deviation 1.
    fn normal(&mut self) -> f32 {
        (0..4).map(|_| self.unit()).sum::<f32>() * 1.732 - 3.464
    }
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}
/// Median of the values that are not NaN (NaN if none).
fn median(v: &[f64]) -> f64 {
    let s = sorted(&v.iter().copied().filter(|x| !x.is_nan()).collect::<Vec<_>>());
    if s.is_empty() { f64::NAN } else { s[s.len() / 2] }
}
fn pct(v: &[f64], p: f64) -> f64 {
    let s = sorted(v);
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn load() -> String {
    extern "C" {
        fn getloadavg(l: *mut f64, n: i32) -> i32;
    }
    let mut l = [0f64; 3];
    unsafe { getloadavg(l.as_mut_ptr(), 3) };
    format!("{:.2} {:.2} {:.2}", l[0], l[1], l[2])
}

fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

/// Wall time (µs) of `reps` runs of `c` after `warm`: median, p90, min.
fn wall(gpu: &Gpu, c: &Cmd, warm: usize, reps: usize, poll: bool) -> (f64, f64, f64) {
    for _ in 0..warm {
        gpu.run(c, poll);
    }
    let v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            gpu.run(c, poll);
            us(t)
        })
        .collect();
    (median(&v), pct(&v, 0.9), sorted(&v)[0])
}

/// `r` copies of what `rec` records, each followed by a barrier (as in a
/// chain of dependent steps), between two timestamps: median over `reps`
/// runs of (GPU µs, wall µs), per copy.
fn timed(gpu: &Gpu, r: usize, reps: usize, rec: impl Fn(&Cmd)) -> (f64, f64) {
    timed_b(gpu, r, reps, true, rec)
}

/// `timed`, with or without the barriers (without: independent copies that
/// may overlap; only the GPU time is meaningful, the last stamp follows a barrier).
fn timed_b(gpu: &Gpu, r: usize, reps: usize, barriers: bool, rec: impl Fn(&Cmd)) -> (f64, f64) {
    let c = gpu.cmd();
    gpu.begin(&c);
    gpu.stamp(&c, 0, true);
    for _ in 0..r {
        rec(&c);
        if barriers {
            gpu.barrier(&c);
        }
    }
    if !barriers {
        gpu.barrier(&c);
    }
    gpu.stamp(&c, 1, false);
    gpu.end(&c);
    gpu.run(&c, false);
    let mut g = Vec::new();
    let mut w = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        gpu.run(&c, false);
        w.push(us(t) / r as f64);
        g.push(gpu.stamps(2)[1] / 1e3 / r as f64);
    }
    (median(&g), median(&w))
}

/// Record, run once, and wait.
fn once(gpu: &Gpu, rec: impl Fn(&Cmd)) {
    let c = gpu.cmd();
    gpu.begin(&c);
    rec(&c);
    gpu.end(&c);
    gpu.run(&c, false);
}

fn upload<T: Copy>(gpu: &Gpu, v: &[T]) -> Buf {
    let mut b = gpu.buffer(std::mem::size_of_val(v) as u64);
    b.write(v);
    b
}

// ---------------------------------------------------------------------------

fn main() {
    airt_engine::probe_main_hook();
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let arg = |i: usize| args.get(i).cloned().unwrap_or_else(|| fail("missing argument (see the source's header)"));
    println!("gpu-bench {cmd}: load {}", load());
    if cmd == "iexp-cpu" {
        return iexp_cpu();
    }
    if cmd == "cpu" {
        return cpu(&arg(2));
    }
    let gpu = unsafe { Gpu::new() };
    let (dn, rte, nan, ext) = gpu.float_controls;
    println!(
        "device: {} | driver {} | timestamp period {} ns | subgroup {} | float controls ext {ext}: denorm preserve {dn}, RTE {rte}, signed-zero/inf/nan preserve {nan}",
        gpu.name, gpu.driver, gpu.ts_period, gpu.subgroup_size
    );
    match cmd {
        "info" => {
            let mut e: Vec<&str> = gpu.exts.iter().map(String::as_str).collect();
            e.sort();
            println!("info: {} device extensions: {}", e.len(), e.join(" "));
        }
        "calls" => calls(&gpu),
        "ceil" => ceil(&gpu),
        "exact" => exact(&gpu),
        "exp" => exp(&gpu, args.get(2).map(String::as_str) == Some("full")),
        "attn" => attn(&gpu),
        "matmul" => matmul(&gpu, &arg(2)),
        "skeleton" => {
            // skeleton [prompt] MODEL: "prompt" for the prompt pass only.
            let prompt_only = args.len() > 3 && args[2] == "prompt";
            skeleton(&gpu, args.last().unwrap(), prompt_only)
        }
        _ => fail("unknown command (see the source's header)"),
    }
    println!("gpu-bench {cmd}: done, load {}", load());
}

// ---------------------------------------------------------------------------
// 1. Call cost.

/// The device's throughput ceilings (ceil.wgsl): GPU time back to back,
/// median of 5, best of a few sizes.
fn ceil(gpu: &Gpu) {
    let x = gpu.buffer(256 << 20);
    let y = gpu.buffer(1 << 20);
    for (mode, what) in [(0u32, "f32 fma"), (3, "i32 multiply-add"), (4, "i8x4 unpack to f32 (+1 i32 mul-add per word)"), (1, "workgroup-memory read"), (2, "buffer read"), (5, "matmul step from workgroup memory, 4 x 4 a thread"), (6, "matmul step, 8 x 8 a thread, operands read a step ahead"), (7, "the same plus a running sum per output (as an exact Q8_0 product needs)")] {
        let groups = if mode == 2 { 256u32 } else { 1024 };
        let n = match mode { 0 | 3 => 2048u32, 1 | 6 | 7 => 4096, 2 => 256, _ => 2048 };
        let threads = groups as f64 * 256.0;
        let p = gpu.pipeline(shader(&format!("ceil_m{mode}.plain")), 2, 16);
        let set = gpu.set(&p, &[&x, &y]);
        let (g, _) = timed_b(gpu, 4, 5, true, |c| gpu.dispatch(c, &p, set, &[mode, n, 1, groups * 256], (groups, 1, 1)));
        let per_s = |v: f64| v / (g * 1e-6);
        match mode {
            0 | 3 => println!("ceil: {what}: {:.0} G/s ({g:.0} us)", per_s(threads * n as f64 * 32.0) / 1e9),
            5 => println!("ceil: {what}: {:.0} G fma/s ({g:.0} us)", per_s(threads * n as f64 * 16.0) / 1e9),
            6 | 7 => println!("ceil: {what}: {:.0} G fma/s ({g:.0} us)", per_s(threads * n as f64 / 4.0 * 64.0) / 1e9),
            4 => println!("ceil: {what}: {:.0} G values/s ({g:.0} us)", per_s(threads * n as f64 * 4.0) / 1e9),
            _ => println!("ceil: {what}: {:.0} GB/s ({g:.0} us)", per_s(threads * n as f64 * 16.0) / 1e9),
        }
    }
}

fn calls(gpu: &Gpu) {
    let buf = gpu.buffer(16384);
    let p = gpu.pipeline(shader("noop"), 1, 0);
    let set = gpu.set(&p, &[&buf]);
    let c = gpu.cmd();
    gpu.begin(&c);
    gpu.dispatch(&c, &p, set, &[], (1, 1, 1));
    gpu.end(&c);
    for poll in [false, true, false, true] {
        let (m, p90, mn) = wall(gpu, &c, 30, 400, poll);
        println!("calls: 1 tiny dispatch, submit + {}: median {m:.1} us, p90 {p90:.1} us, min {mn:.1} us (400 runs)", if poll { "poll" } else { "fence wait" });
    }
    for n in [1usize, 10, 100, 400, 1000] {
        for barriers in [true, false] {
            let c = gpu.cmd();
            let t = Instant::now();
            gpu.begin(&c);
            gpu.stamp(&c, 0, true);
            for _ in 0..n {
                gpu.dispatch(&c, &p, set, &[], (1, 1, 1));
                if barriers {
                    gpu.barrier(&c);
                }
            }
            gpu.stamp(&c, 1, false);
            gpu.end(&c);
            let rec = us(t);
            let (m, p90, _) = wall(gpu, &c, 5, 40, false);
            let g: Vec<f64> = (0..10)
                .map(|_| {
                    gpu.run(&c, false);
                    gpu.stamps(2)[1] / 1e3
                })
                .filter(|&t| t < 1e9) // the end stamp before the start one: no ordering without barriers
                .collect();
            let g = if g.is_empty() { f64::NAN } else { median(&g) };
            println!(
                "calls: {n} dispatches in one command buffer{}: submit + wait median {m:.0} us (p90 {p90:.0}), {:.2} us per dispatch; GPU {:.0} us; recording {rec:.0} us",
                if barriers { " with barriers" } else { ", no barriers" },
                m / n as f64,
                g
            );
        }
    }
    let v = buf.as_slice::<u32>();
    println!("calls: counter check {} (nonzero means the dispatches ran)", v[0]);
}

// ---------------------------------------------------------------------------
// 3. Does the exact recipe survive the compiler chain?

fn recipe_cpu(a: &[f32], b: &[f32], c: &[f32], n: usize) -> Vec<f32> {
    a.chunks(n)
        .zip(b.chunks(n))
        .zip(c.chunks(n))
        .map(|((a, b), c)| {
            let mut s = 0f32;
            for k in 0..n {
                s += (a[k] * b[k]) * c[k];
            }
            s
        })
        .collect()
}

fn same(x: f32, y: f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

fn exact(gpu: &Gpu) {
    const ROWS: usize = 16384;
    const N: usize = 32;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut classes: Vec<(&str, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    let scaled = |r: &mut Rng, lo: i32, hi: i32| {
        let e = lo + (r.next() % (hi - lo) as u64) as i32;
        (1.0 + r.unit()) * 2f32.powi(e) * if r.next() & 1 == 0 { 1.0 } else { -1.0 }
    };
    // R: random magnitudes; fused and unfused differ often.
    let mut v = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..ROWS * N {
        v.0.push(scaled(&mut rng, -8, 8));
        v.1.push(scaled(&mut rng, -8, 8));
        v.2.push(scaled(&mut rng, -8, 8));
    }
    classes.push(("random", v.0, v.1, v.2));
    // Q: the matmul's own numbers: f16 weight scale, input scale, integer block sum.
    let mut v = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..ROWS * N {
        let h = |r: &mut Rng| quant::f16_scale(quant::f32_to_f16_bits(r.unit() * 0.02 + 1e-4));
        v.0.push(h(&mut rng));
        v.1.push(h(&mut rng));
        v.2.push(((rng.next() % 200_001) as i32 - 100_000) as f32);
    }
    classes.push(("q8 block steps", v.0, v.1, v.2));
    // D: subnormal products and sums (flushing them to zero changes the result).
    let mut v = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..ROWS * N {
        v.0.push(scaled(&mut rng, -75, -60));
        v.1.push(scaled(&mut rng, -75, -60));
        v.2.push(scaled(&mut rng, 0, 4));
    }
    classes.push(("subnormal", v.0, v.1, v.2));
    // O: order: a large first term, many small ones, the large one taken off
    // again; in order the small ones are lost, reassociated they are not.
    let mut v = (vec![1f32; ROWS * N], vec![1f32; ROWS * N], Vec::new());
    for _ in 0..ROWS {
        let big = (1.0 + rng.unit()) * 2f32.powi(22 + (rng.next() % 4) as i32);
        v.2.push(big);
        for _ in 1..N - 1 {
            v.2.push(0.25 + rng.unit());
        }
        v.2.push(-big);
    }
    classes.push(("order", v.0, v.1, v.2));
    // S: signed zeros, infinities, NaN.
    let mut v = (Vec::new(), Vec::new(), Vec::new());
    let sp = [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0, -1.0, f32::MIN_POSITIVE, 3.4e38];
    for _ in 0..ROWS * N {
        let mut pick = || sp[(rng.next() % sp.len() as u64) as usize];
        v.0.push(pick());
        v.1.push(pick());
        v.2.push(pick());
    }
    classes.push(("specials", v.0, v.1, v.2));

    let variants: Vec<(&str, &str)> = vec![
        ("as written, NoContraction", "recipe_raw"),
        ("as written, plain", "recipe_raw.plain"),
        ("as written, float controls only", "recipe_raw.fconly"),
        ("opq, NoContraction + float controls", "recipe_exact.fc"),
        ("opq, float controls only", "recipe_exact.fconly"),
        ("opq, plain", "recipe_exact.plain"),
        ("explicit fma", "recipe_fast.plain"),
    ];

    let outb = gpu.buffer((ROWS * 4) as u64);
    for (cname, a, b, c) in &classes {
        let want = recipe_cpu(a, b, c, N);
        let ba = upload(gpu, a);
        let bb = upload(gpu, b);
        let bc = upload(gpu, c);
        let mut line = format!("exact: recipe s = s + (a*b)*c, class {cname:15}:");
        for (vname, sh) in &variants {
            let p = match gpu.try_pipeline(shader(sh), 4, 16) {
                Ok(p) => p,
                Err(r) => {
                    line += &format!(" | {vname}: pipeline refused ({r})");
                    continue;
                }
            };
            let set = gpu.set(&p, &[&ba, &bb, &bc, &outb]);
            once(gpu, |cm| gpu.dispatch(cm, &p, set, &[ROWS as u32, N as u32, 0, 0], ((ROWS / 64) as u32, 1, 1)));
            let got = outb.as_slice::<f32>();
            let bad = (0..ROWS).filter(|&i| !same(got[i], want[i])).count();
            line += &format!(" | {vname}: {bad} of {ROWS} differ");
        }
        println!("{line}");
        for b in [ba, bb, bc] {
            gpu.free(b);
        }
    }

    // Single operations.
    const M: usize = 1 << 22;
    let mut a = Vec::with_capacity(M);
    let mut b = Vec::with_capacity(M);
    for i in 0..M {
        // Every 8th input a subnormal; else magnitudes 2^-40 .. 2^40.
        let x = if i % 8 == 0 { f32::from_bits((rng.next() % 0x7f_ffff) as u32 + 1) } else { scaled(&mut rng, -40, 40).abs() };
        a.push(x);
        b.push(scaled(&mut rng, -40, 40));
    }
    let ba = upload(gpu, &a);
    let bb = upload(gpu, &b);
    let out = gpu.buffer((M * 16) as u64);
    for sh in ["ops", "ops.fc", "ops.fconly", "ops.plain"] {
        let p = match gpu.try_pipeline(shader(sh), 3, 16) {
            Ok(p) => p,
            Err(r) => {
                println!("exact: ops {sh}: pipeline refused ({r})");
                continue;
            }
        };
        let set = gpu.set(&p, &[&ba, &bb, &out]);
        once(gpu, |c| gpu.dispatch(c, &p, set, &[M as u32, 0, 0, 0], ((M / 256) as u32, 1, 1)));
        let got = out.as_slice::<f32>();
        let mut bad = [[0usize; 2]; 4];
        for i in 0..M {
            let sub = i % 8 == 0;
            let want = [a[i] / b[i], a[i].sqrt(), 1.0 / a[i].sqrt(), (a[i] + b[i]) - b[i]];
            for k in 0..4 {
                if !same(got[4 * i + k], want[k]) {
                    bad[k][sub as usize] += 1;
                }
            }
        }
        let names = ["a/b", "sqrt(a)", "1/sqrt(a)", "(a+b)-b"];
        let s: Vec<String> = (0..4).map(|k| format!("{} {} (+{} with a subnormal a)", names[k], bad[k][0], bad[k][1])).collect();
        println!("exact: ops {sh}, {} normal + {} subnormal inputs: differ: {}", M - M / 8, M / 8, s.join(", "));
    }
    for x in [ba, bb, out] {
        gpu.free(x);
    }

    // Quantizing activations (amax, divisions, round to even, f16 rounding).
    const NB: usize = 1 << 16;
    let mut x = Vec::with_capacity(NB * 32);
    for blk in 0..NB {
        let s = match blk % 4 {
            0 => 1.0,
            1 => 30.0,
            2 => 1e-3,
            _ => 2f32.powi(-((rng.next() % 30) as i32)),
        };
        for _ in 0..32 {
            x.push(rng.normal() * s);
        }
    }
    let mut q = Q8Vec::new();
    q.quantize(&x);
    let bx = upload(gpu, &x);
    let bq = gpu.buffer((NB * 32) as u64);
    let bd = gpu.buffer((NB * 4) as u64);
    for sh in ["quant", "quant.fc", "quant.fconly", "quant.plain"] {
        let Ok(p) = gpu.try_pipeline(shader(sh), 3, 16) else { continue };
        let set = gpu.set(&p, &[&bx, &bq, &bd]);
        once(gpu, |c| gpu.dispatch(c, &p, set, &[NB as u32, 0, 0, 0], ((NB / 64) as u32, 1, 1)));
        let gq = bq.as_slice::<i8>();
        let gd = bd.as_slice::<f32>();
        let bad_q = (0..NB * 32).filter(|&i| gq[i] != q.qs[i]).count();
        let bad_d = (0..NB).filter(|&i| !same(gd[i], q.d[i])).count();
        println!("exact: quantize {sh}: {NB} blocks: {bad_q} of {} bytes and {bad_d} of {NB} scales differ from Q8Vec::quantize", NB * 32);
    }
}

// ---------------------------------------------------------------------------
// 4. exp.

fn exp_ref(xb: u32) -> u32 {
    airt_engine::expf::exp_f32(f32::from_bits(xb)).to_bits()
}

/// Inputs base .. base + got.len(): (mismatches against exp_f32, max ulp
/// distance among finite results), on all CPUs.
fn exp_check(base: u32, got: &[u32]) -> (u64, u32, Vec<u32>) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = got.len().div_ceil(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = got
            .chunks(chunk)
            .enumerate()
            .map(|(t, g)| {
                s.spawn(move || {
                    let mut bad = 0u64;
                    let mut ulp = 0u32;
                    let mut ex = Vec::new();
                    for (i, &v) in g.iter().enumerate() {
                        let xb = base.wrapping_add((t * chunk + i) as u32);
                        let w = exp_ref(xb);
                        if v != w {
                            bad += 1;
                            if ex.len() < 4 {
                                ex.push(xb);
                            }
                            if v < 0x7f80_0000 && w < 0x7f80_0000 {
                                ulp = ulp.max(v.abs_diff(w));
                            }
                        }
                    }
                    (bad, ulp, ex)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).fold((0, 0, Vec::new()), |a, b| (a.0 + b.0, a.1.max(b.1), [a.2, b.2].concat()))
    })
}

fn exp(gpu: &Gpu, full: bool) {
    let c = iexp::consts();
    // The CPU twin first, on a sample (iexp-cpu does all inputs).
    let mut rng = Rng(12345);
    let bad = (0..1_000_000).filter(|_| {
        let xb = rng.next() as u32;
        iexp::exp_bits(xb, &c) != exp_ref(xb)
    });
    println!("exp: CPU twin of the integer exp: {} of 1000000 random inputs differ from exp_f32", bad.count());
    let cst = upload(gpu, &c.words);
    const CH: usize = 1 << 24;
    let out = gpu.buffer((CH * 4) as u64);
    for name in ["exp_int", "exp_int.fconly", "exp_plain"] {
        let Ok(p) = gpu.try_pipeline(shader(name), 2, 16) else {
            println!("exp: {name}: pipeline refused");
            continue;
        };
        let set = gpu.set(&p, &[&cst, &out]);
        // Speed: 2^24 inputs from -2 down to -6 (softmax-like), and an all-range chunk.
        for (what, base) in [("x in [-6,-2]", 0xc000_0000u32), ("x in [2^-7, 2^-5]", 0x3c00_0000)] {
            let (g, w) = timed(gpu, 10, 5, |cm| gpu.dispatch(cm, &p, set, &[base, CH as u32, 0, 0], ((CH / 256) as u32, 1, 1)));
            println!("exp: {name}: 2^24 values, {what}: GPU {:.0} us ({:.2} ns/value), wall {:.0} us", g, g * 1e3 / CH as f64, w);
        }
        let chunks: Vec<u32> = if full {
            (0..256u32).map(|i| i << 24).collect()
        } else {
            (0..16u32).map(|i| (i << 28) | 0x0123_4560).collect()
        };
        let t = Instant::now();
        let (mut bad, mut ulp, mut ex) = (0u64, 0u32, Vec::new());
        for &base in &chunks {
            once(gpu, |cm| gpu.dispatch(cm, &p, set, &[base, CH as u32, 0, 0], ((CH / 256) as u32, 1, 1)));
            let (b, u, e) = exp_check(base, &out.as_slice::<u32>()[..CH]);
            bad += b;
            ulp = ulp.max(u);
            if ex.len() < 6 {
                ex.extend(e);
            }
        }
        let n = chunks.len() as u64 * CH as u64;
        println!(
            "exp: {name}: {} inputs ({}): {bad} differ from exp_f32 (max {ulp} ulp among finite results){} [{:.0} s]",
            n,
            if full { "all 2^32" } else { "16 chunks of 2^24 spread over the range" },
            if ex.is_empty() { String::new() } else { format!(", e.g. {:?}", ex.iter().take(6).map(|x| format!("{x:#010x}")).collect::<Vec<_>>()) },
            t.elapsed().as_secs_f64()
        );
    }
}

fn iexp_cpu() {
    let c = iexp::consts();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let t = Instant::now();
    let per = (1u64 << 32) / threads as u64 + 1;
    let res: Vec<(u64, Vec<u32>)> = std::thread::scope(|s| {
        let c = &c;
        let hs: Vec<_> = (0..threads as u64)
            .map(|k| {
                s.spawn(move || {
                    let mut bad = 0;
                    let mut ex = Vec::new();
                    for x in (k * per)..((k + 1) * per).min(1 << 32) {
                        let xb = x as u32;
                        if iexp::exp_bits(xb, c) != exp_ref(xb) {
                            bad += 1;
                            if ex.len() < 8 {
                                ex.push(xb);
                            }
                        }
                    }
                    (bad, ex)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let bad: u64 = res.iter().map(|r| r.0).sum();
    let ex: Vec<String> = res.iter().flat_map(|r| r.1.iter()).take(8).map(|x| format!("{x:#010x}")).collect();
    println!("iexp-cpu: all 2^32 inputs: {bad} differ from exp_f32 {ex:?} [{:.0} s, {threads} threads]", t.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------
// 5. RMS norm and attention with sums in order.

/// Strided C = A B as gemm.wgsl describes it, sums over k in order (the CPU
/// reference): push is gemm's push constants.
fn gemm_cpu(a: &[f32], b: &[f32], p: &[u32; 16], z: u32) -> Vec<f32> {
    let g = |i: u32| p[i as usize] as usize;
    let (m, n, k) = (g(0), g(1), g(2));
    let (ab, bb) = (z as usize * g(4), (z / p[7]) as usize * g(8));
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f32;
            let kend = if p[14] == 2 { k.min(i / 64 * 64 + 64) } else { k };
            for t in 0..kend {
                s += a[ab + i * g(5) + t * g(6)] * b[bb + t * g(9) + j * g(10)];
            }
            c[i * n + j] = s;
        }
    }
    c
}

fn attn(gpu: &Gpu) {
    let mut rng = Rng(777);
    let big: Vec<f32> = (0..(512 * 16 * 2048).max(4 << 20)).map(|_| rng.normal()).collect();
    let a = upload(gpu, &big);
    let bv = &big[3..(4 << 20) + 3];
    let b = upload(gpu, bv);
    let mut out = gpu.buffer((512 * 16 * 2048 * 4) as u64);
    // Exactness of the in-order kernels (the fconly builds: float controls, products through opq).
    {
        let p = gpu.pipeline(shader("rms_exact.fconly"), 3, 16);
        let set = gpu.set(&p, &[&a, &b, &out]);
        let (n, rows) = (1024usize, 512usize);
        once(gpu, |c| gpu.dispatch(c, &p, set, &[n as u32, rows as u32, 0, 0], (rows as u32, 1, 1)));
        let got = out.as_slice::<f32>();
        let mut bad = 0;
        for r in 0..rows {
            let x = &big[r * n..(r + 1) * n];
            let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let sc = 1.0 / (ms + 1e-6).sqrt();
            bad += (0..n).filter(|&i| !same(got[r * n + i], (x[i] * sc) * bv[i])).count();
        }
        println!("attn: check rms_exact.fconly, 512 rows of 1024: {bad} of {} outputs differ from the CPU", rows * n);
        // One thread a row, the q/k norms' shape (rows of 128).
        let p = gpu.pipeline(shader("rms_rows.fconly"), 3, 16);
        let set = gpu.set(&p, &[&a, &b, &out]);
        let (n, rows) = (128usize, 12288usize);
        once(gpu, |c| gpu.dispatch(c, &p, set, &[n as u32, rows as u32, 0, 0], ((rows as u32).div_ceil(64), 1, 1)));
        let got = out.as_slice::<f32>();
        let mut bad = 0;
        for r in 0..rows {
            let x = &big[r * n..(r + 1) * n];
            let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let sc = 1.0 / (ms + 1e-6).sqrt();
            bad += (0..n).filter(|&i| !same(got[r * n + i], (x[i] * sc) * bv[i])).count();
        }
        println!("attn: check rms_rows.fconly, 12288 rows of 128: {bad} of {} outputs differ from the CPU", rows * n);
        for (what, n, rows) in [("q/k norm prompt: 512 x 24 rows of 128", 128u32, 512 * 24u32), ("prompt: 512 rows of 1024", 1024, 512), ("softmax-sum shape: 512 x 16 rows of 512", 512, 512 * 16)] {
            let (g, _) = timed_b(gpu, 20, 5, false, |c| gpu.dispatch(c, &p, set, &[n, rows, 0, 0], (rows.div_ceil(64), 1, 1)));
            println!("attn: rms_rows.fconly {what}: {g:.1} us (GPU per dispatch, back to back)");
        }
        let (nq, l) = (1u32, 512u32);
        let push = [nq, 16, 8, 128, l, 0, 0, 0];
        let p = gpu.pipeline(shader("attn_scores_exact.fconly"), 3, 32);
        let set = gpu.set(&p, &[&a, &b, &out]);
        once(gpu, |c| gpu.dispatch(c, &p, set, &push, ((16 * l).div_ceil(128), 1, 1)));
        let got = out.as_slice::<f32>();
        let mut bad = 0;
        for h in 0..16usize {
            for pos in 0..l as usize {
                let mut s = 0f32;
                for d in 0..128 {
                    s += big[h * 128 + d] * bv[(pos * 8 + h / 2) * 128 + d];
                }
                bad += !same(got[h * l as usize + pos], s * 0.08838834764831845_f32) as usize;
            }
        }
        println!("attn: check attn_scores_exact.fconly, decode, 512 positions: {bad} of {} differ", 16 * l);
        let p = gpu.pipeline(shader("attn_pv_exact.fconly"), 3, 32);
        let set = gpu.set(&p, &[&a, &b, &out]);
        once(gpu, |c| gpu.dispatch(c, &p, set, &push, ((16 * 128u32).div_ceil(128), 1, 1)));
        let got = out.as_slice::<f32>();
        let mut bad = 0;
        for h in 0..16usize {
            for d in 0..128 {
                let mut s = 0f32;
                for pos in 0..l as usize {
                    s += big[h * l as usize + pos] * bv[(pos * 8 + h / 2) * 128 + d];
                }
                bad += !same(got[h * 128 + d], s) as usize;
            }
        }
        println!("attn: check attn_pv_exact.fconly, decode, 512 positions: {bad} of {} differ", 16 * 128);
    }
    for (name, exact, fast) in [("rms NoContraction", "rms_exact", "rms_fast.plain"), ("rms float controls only", "rms_exact.fconly", "rms_fast.plain")] {
        let pe = gpu.pipeline(shader(exact), 3, 16);
        let pf = gpu.pipeline(shader(fast), 3, 16);
        let se = gpu.set(&pe, &[&a, &b, &out]);
        let sf = gpu.set(&pf, &[&a, &b, &out]);
        for (what, n, rows) in [("decode: 1 row of 1024", 1024u32, 1u32), ("decode q/k norm: 24 rows of 128", 128, 24), ("prompt: 512 rows of 1024", 1024, 512), ("prompt q/k norm: 512 x 24 rows of 128", 128, 512 * 24)] {
            let (gc, _) = timed(gpu, 20, 5, |c| gpu.dispatch(c, &pe, se, &[n, rows, 0, 0], (rows, 1, 1)));
            let (ge, _) = timed_b(gpu, 20, 5, false, |c| gpu.dispatch(c, &pe, se, &[n, rows, 0, 0], (rows, 1, 1)));
            let (gf, _) = timed_b(gpu, 20, 5, false, |c| gpu.dispatch(c, &pf, sf, &[n, rows, 0, 0], (rows, 1, 1)));
            println!("attn: {name} {what}: in order {ge:.1} us, tree {gf:.1} us (GPU per dispatch, back to back; in order with a barrier after each: {gc:.1} us)");
        }
    }
    for (name, exact, fast) in [
        ("scores NoContraction", "attn_scores_exact", "attn_scores_fast.plain"),
        ("scores float controls only", "attn_scores_exact.fconly", "attn_scores_fast.plain"),
        ("weighted values NoContraction", "attn_pv_exact", "attn_pv_fast.plain"),
        ("weighted values float controls only", "attn_pv_exact.fconly", "attn_pv_fast.plain"),
    ] {
        let pe = gpu.pipeline(shader(exact), 3, 32);
        let pf = gpu.pipeline(shader(fast), 3, 32);
        let se = gpu.set(&pe, &[&a, &b, &out]);
        let sf = gpu.set(&pf, &[&a, &b, &out]);
        for (what, nq, l) in [("decode, 512 positions", 1u32, 512u32), ("decode, 2048 positions", 1, 2048), ("prompt, 512 queries x 512 positions", 512, 512)] {
            let threads = if name.starts_with("scores") { nq * 16 * l } else { nq * 16 * 128 };
            let push = [nq, 16, 8, 128, l, 0, 0, 0];
            let (gc, _) = timed(gpu, 10, 5, |c| gpu.dispatch(c, &pe, se, &push, (threads.div_ceil(128), 1, 1)));
            let (ge, _) = timed_b(gpu, 10, 5, false, |c| gpu.dispatch(c, &pe, se, &push, (threads.div_ceil(128), 1, 1)));
            let (gf, _) = timed_b(gpu, 10, 5, false, |c| gpu.dispatch(c, &pf, sf, &push, (threads.div_ceil(128), 1, 1)));
            println!("attn: {name}, {what}: in order (no fma) {ge:.1} us, fma {gf:.1} us (GPU per dispatch, back to back; 16 heads, 8 kv heads, dim 128; in order with a barrier after each: {gc:.1} us)");
        }
    }
    // Prompt attention as tiled matrix products (one thread per output, sums still in order).
    let (q, l) = (512u32, 512u32);
    let scores: [u32; 16] = [q, l, 128, 0, 128, 16 * 128, 1, 2, 128, 1, 8 * 128, l, 16 * l, 1, 0, 0];
    let pv: [u32; 16] = [q, 128, l, 0, l, 16 * l, 1, 2, 128, 8 * 128, 1, 128, 16 * 128, 1, 0, 0];
    let mut cs = scores;
    cs[14] = 1;
    let mut cpv = pv;
    cpv[14] = 2;
    for (what, push) in [("scores Q K^T", scores), ("weighted values W V", pv), ("scores Q K^T, causal", cs), ("weighted values W V, causal", cpv)] {
        for sh in ["gemm_exact.fconly", "gemm_fast.plain"] {
            let p = gpu.pipeline(shader(sh), 3, 64);
            let set = gpu.set(&p, &[&a, &b, &out]);
            let groups = (push[0] / 64, push[1] / 64, 16);
            let (g, _) = timed_b(gpu, 10, 5, false, |c| gpu.dispatch(c, &p, set, &push, groups));
            unsafe { std::ptr::write_bytes(out.ptr, 0xff, (16 * q * l * 4) as usize) };
            once(gpu, |c| gpu.dispatch(c, &p, set, &push, groups));
            let got = out.as_mut::<f32>();
            let mut bad = 0;
            for z in [0u32, 5, 15] {
                let want = gemm_cpu(&big, bv, &push, z);
                let (m, n) = (push[0] as usize, push[1] as usize);
                for i in 0..m {
                    for j in (0..n).filter(|&j| !(push[14] == 1 && j / 64 * 64 > i / 64 * 64 + 63)) {
                        bad += !same(got[z as usize * push[11] as usize + i * push[12] as usize + j * push[13] as usize], want[i * n + j]) as usize;
                    }
                }
            }
            println!("attn: prompt {what}, 512 x 512, 16 heads, as tiled products, {sh}: GPU {g:.1} us per dispatch (back to back); heads 0, 5, 15 against the CPU in order: {bad} differ");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 matrices.

struct QMat {
    name: String,
    rows: usize,
    cols: usize,
    raw: Vec<u8>,
}

struct Gguf {
    file: std::fs::File,
    hdr: GgufHeader,
}

impl Gguf {
    fn open(path: &str) -> Gguf {
        use std::io::Read;
        let mut file = std::fs::File::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        let mut head = Vec::new();
        for mb in [8u64, 32, 128] {
            head.clear();
            (&mut file).take(mb << 20).read_to_end(&mut head).unwrap();
            use std::io::Seek;
            file.seek(std::io::SeekFrom::Start(0)).unwrap();
            if let Ok(hdr) = GgufHeader::parse(&head) {
                return Gguf { file, hdr };
            }
        }
        fail("cannot parse the GGUF header")
    }

    fn mat(&self, name: &str) -> QMat {
        use std::os::unix::fs::FileExt;
        let t = self.hdr.tensors.get(name).unwrap_or_else(|| fail(&format!("no tensor {name}")));
        if t.ggml_type != 8 {
            fail(&format!("{name} is not Q8_0 (type {})", t.ggml_type));
        }
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let mut raw = vec![0u8; rows * cols / 32 * 34];
        self.file.read_exact_at(&mut raw, self.hdr.data_offset as u64 + t.offset).unwrap();
        QMat { name: name.into(), rows, cols, raw }
    }
}

/// The weights as the shaders read them: (quant bytes, f16 scales).
fn upload_w(gpu: &Gpu, m: &QMat) -> (Buf, Buf) {
    let nblk = m.rows * m.cols / 32;
    let mut q = gpu.buffer((nblk * 32) as u64);
    let mut d = gpu.buffer((nblk * 2) as u64);
    {
        let (qs, ds) = (q.as_mut::<u8>(), d.as_mut::<u8>());
        for (i, blk) in m.raw.chunks_exact(34).enumerate() {
            ds[2 * i..2 * i + 2].copy_from_slice(&blk[..2]);
            qs[32 * i..32 * i + 32].copy_from_slice(&blk[2..]);
        }
    }
    (q, d)
}

fn upload_x(gpu: &Gpu, qxs: &[Q8Vec]) -> (Buf, Buf) {
    let qs: Vec<u8> = qxs.iter().flat_map(|q| q.qs.iter().map(|&v| v as u8)).collect();
    let ds: Vec<f32> = qxs.iter().flat_map(|q| q.d.iter().copied()).collect();
    (upload(gpu, &qs), upload(gpu, &ds))
}

/// `n` activation vectors of `cols` (roughly normal, a few large values, as
/// real ones), and each quantized.
fn acts(n: usize, cols: usize, seed: u64) -> (Vec<f32>, Vec<Q8Vec>) {
    let mut rng = Rng(seed | 1);
    let xs: Vec<f32> = (0..n * cols).map(|i| rng.normal() * if i % 97 == 5 { 12.0 } else { 1.0 }).collect();
    let qxs = xs
        .chunks(cols)
        .map(|x| {
            let mut q = Q8Vec::new();
            q.quantize(x);
            q
        })
        .collect();
    (xs, qxs)
}

/// (mismatching outputs, max and mean relative error).
fn compare(got: &[f32], want: &[f32]) -> (usize, f64, f64) {
    let rms = (want.iter().map(|&w| (w as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    let mut bad = 0;
    let (mut mx, mut sum) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        if !same(g, w) {
            bad += 1;
        }
        let r = (g as f64 - w as f64).abs() / (w as f64).abs().max(1e-3 * rms);
        mx = mx.max(r);
        sum += r;
    }
    (bad, mx, sum / want.len() as f64)
}

fn engine_mat<'a>(model: &'a Model, name: &str) -> &'a Mat {
    let l = &model.layers[0];
    match name {
        "blk.0.attn_q.weight" => &l.wq,
        "blk.0.attn_k.weight" => &l.wk,
        "blk.0.attn_v.weight" => &l.wv,
        "blk.0.attn_output.weight" => &l.wo,
        "blk.0.ffn_gate.weight" => &l.w_gate,
        "blk.0.ffn_up.weight" => &l.w_up,
        "blk.0.ffn_down.weight" => &l.w_down,
        "output.weight" | "token_embd.weight" => &model.out,
        _ => fail(&format!("no engine matrix for {name}")),
    }
}

fn out_name(g: &Gguf) -> &'static str {
    if g.hdr.tensors.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    }
}

/// The batched Q8_0 kernels `matmul` compares, NAME:ROWS:TOKENS.
const MM_KERNELS: &str = "mm_exact.fconly:64:64,mm_fast.plain:64:64";

fn matmul(gpu: &Gpu, path: &str) {
    let g = Gguf::open(path);
    let model = Model::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e:?}")));
    let pool = Pool::new(4);
    println!("matmul: engine kernel {}, 4 threads", model.kernel());
    let mv: Vec<(&str, Pipe)> = ["mv_exact", "mv_exact.fconly", "mv_fast.plain"]
        .iter()
        .filter_map(|n| gpu.try_pipeline(shader(n), 5, 16).ok().map(|p| (*n, p)))
        .collect();
    // Batched kernels as NAME:ROWS:TOKENS (the tile a workgroup computes); GPU_BENCH_MM overrides.
    let spec = std::env::var("GPU_BENCH_MM").unwrap_or_else(|_| MM_KERNELS.into());
    let mm: Vec<(String, Pipe, usize, usize)> = spec
        .split(',')
        .filter_map(|k| {
            let f: Vec<&str> = k.split(':').collect();
            let p = gpu.try_pipeline(shader(f[0]), 5, 16).ok()?;
            Some((f[0].to_string(), p, f[1].parse().unwrap(), f[2].parse().unwrap()))
        })
        .collect();
    let mv: Vec<(String, Pipe, usize, usize)> = mv.into_iter().map(|(n, p)| (n.to_string(), p, if n.starts_with("mv_fast") { 8 } else { 32 }, 1)).collect();
    let only_n: Option<usize> = std::env::var("GPU_BENCH_N").ok().and_then(|v| v.parse().ok());
    // Each entry one matrix, or several sharing an input stacked into one (rows independent).
    let names: Vec<Vec<&str>> = vec![
        vec!["blk.0.attn_q.weight"],
        vec!["blk.0.attn_k.weight"],
        vec!["blk.0.attn_output.weight"],
        vec!["blk.0.ffn_up.weight"],
        vec!["blk.0.ffn_down.weight"],
        vec!["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"],
        vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
        vec![out_name(&g)],
    ];
    for parts in names {
        let ms: Vec<QMat> = parts.iter().map(|n| g.mat(n)).collect();
        let ems: Vec<&Mat> = parts.iter().map(|n| engine_mat(&model, n)).collect();
        let m = QMat { name: parts.join(" + "), rows: ms.iter().map(|m| m.rows).sum(), cols: ms[0].cols, raw: ms.iter().flat_map(|m| m.raw.iter().copied()).collect() };
        drop(ms);
        let (wq, wd) = upload_w(gpu, &m);
        let nb = m.cols / 32;
        let ns: &[usize] = if m.rows > 100_000 { &[1, 64] } else { &[1, 64, 128, 512] };
        for &n in ns.iter().filter(|&&n| only_n.is_none_or(|o| o == n)) {
            let (xs, qxs) = acts(n, m.cols, (m.rows * 31 + n) as u64);
            let mut outs: Vec<Vec<f32>> = ems.iter().map(|e| vec![0f32; n * e.rows]).collect();
            let reps = if n == 1 { 50 } else { 7 };
            let ct: Vec<f64> = (0..reps)
                .map(|_| {
                    let mut jobs: Vec<(&Mat, &mut [f32])> = ems.iter().copied().zip(outs.iter_mut().map(|o| &mut o[..])).collect();
                    let t = Instant::now();
                    model.matmuls(&pool, &mut jobs, &xs, &qxs, n);
                    us(t)
                })
                .collect();
            // The parts' outputs side by side, as the stacked matrix gives them.
            let mut want = vec![0f32; n * m.rows];
            let mut off = 0;
            for (e, o) in ems.iter().zip(&outs) {
                for t in 0..n {
                    want[t * m.rows + off..t * m.rows + off + e.rows].copy_from_slice(&o[t * e.rows..(t + 1) * e.rows]);
                }
                off += e.rows;
            }
            // The engine's numbers are dot_scalar's (checked on a sample).
            let mut rng = Rng(99);
            let rb = nb * 34;
            let off = (0..200)
                .filter(|_| {
                    let (t, r) = ((rng.next() % n as u64) as usize, (rng.next() % m.rows as u64) as usize);
                    !same(quant::dot_scalar(&m.raw[r * rb..(r + 1) * rb], &qxs[t].qs, &qxs[t].d), want[t * m.rows + r])
                })
                .count();
            let (xq, xd) = upload_x(gpu, &qxs);
            let y = gpu.buffer((n * m.rows * 4) as u64);
            println!(
                "matmul: {} ({} x {}), {n} input(s): CPU engine {:.0} us (median of {reps}){}",
                m.name,
                m.rows,
                m.cols,
                median(&ct),
                if off > 0 { format!(", WARNING {off} of 200 engine outputs differ from dot_scalar") } else { String::new() }
            );
            let kernels = if n == 1 { &mv } else { &mm };
            for (kname, p, tr, tt) in kernels {
                let set = gpu.set(p, &[&wq, &wd, &xq, &xd, &y]);
                let push = [m.rows as u32, nb as u32, n as u32, 0];
                let groups = ((m.rows / tr) as u32, n.div_ceil(*tt) as u32, 1);
                unsafe { std::ptr::write_bytes(y.ptr, 0xff, y.size as usize) };
                let c = gpu.cmd();
                gpu.begin(&c);
                gpu.dispatch(&c, p, set, &push, groups);
                gpu.end(&c);
                gpu.run(&c, false);
                let (bad, mx, mean) = compare(&y.as_slice::<f32>()[..n * m.rows], &want);
                let (wm, _, _) = wall(gpu, &c, 3, if n == 1 { 50 } else { 10 }, false);
                let r = if n == 1 { 50 } else { 10 };
                let (gt, _) = timed(gpu, r, 5, |cm| gpu.dispatch(cm, p, set, &push, groups));
                let (gn, _) = timed_b(gpu, r, 5, false, |cm| gpu.dispatch(cm, p, set, &push, groups));
                let bytes = (m.rows * nb * 34) as f64;
                println!(
                    "matmul:   {kname:14} GPU {gt:8.1} us chained, {gn:8.1} us back to back ({:5.1} GB/s, {:6.0} GMAC/s) | one submit+wait {wm:8.1} us | vs engine: {bad} of {} differ, max rel err {mx:.2e}, mean {mean:.2e}",
                    bytes / gn / 1e3,
                    (n * m.rows * m.cols) as f64 / gn / 1e3,
                    n * m.rows
                );
            }
            for b in [xq, xd, y] {
                gpu.free(b);
            }
        }
        gpu.free(wq);
        gpu.free(wd);
    }
}

// ---------------------------------------------------------------------------
// 6. The whole model's dispatches, real weights.

struct Kern {
    mv: Pipe,
    mm: Pipe,
    gemm: Pipe,
    rms: Pipe,
    rows: Pipe,
    quant: Pipe,
    ew: Pipe,
    exp: Pipe,
    scores: Pipe,
    pv: Pipe,
}

fn skeleton(gpu: &Gpu, path: &str, prompt_only: bool) {
    let g = Gguf::open(path);
    let n_layer = (0..).take_while(|i| g.hdr.tensors.contains_key(&format!("blk.{i}.attn_q.weight"))).count();
    let t = Instant::now();
    let mut layers = Vec::new();
    let mut fused = Vec::new();
    let mut wbytes = 0;
    for i in 0..n_layer {
        let mut l = Vec::new();
        for t in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            let m = g.mat(&format!("blk.{i}.{t}.weight"));
            wbytes += m.raw.len();
            let (q, d) = upload_w(gpu, &m);
            l.push((m.rows, m.cols, q, d));
        }
        layers.push(l);
        // The same weights with the matrices that share an input stacked (rows
        // independent): q, k, v as one, gate and up as one.
        let cat = |names: &[&str]| {
            let ms: Vec<QMat> = names.iter().map(|t| g.mat(&format!("blk.{i}.{t}.weight"))).collect();
            let m = QMat { name: names.join("+"), rows: ms.iter().map(|m| m.rows).sum(), cols: ms[0].cols, raw: ms.iter().flat_map(|m| m.raw.iter().copied()).collect() };
            let (q, d) = upload_w(gpu, &m);
            (m.rows, m.cols, q, d)
        };
        fused.push(vec![cat(&["attn_q", "attn_k", "attn_v"]), cat(&["attn_output"]), cat(&["ffn_gate", "ffn_up"]), cat(&["ffn_down"])]);
    }
    let om = g.mat(out_name(&g));
    wbytes += om.raw.len();
    let (oq, od) = upload_w(gpu, &om);
    let out = (om.rows, om.cols, oq, od);
    drop(om);
    println!("skeleton: {n_layer} layers + output, {:.0} MB of Q8_0 weights uploaded in {:.1} s", wbytes as f64 / 1e6, t.elapsed().as_secs_f64());

    // A: the exact kernels built with float controls (no fast math), products through opq.
    let kern = |exact: bool| {
        let p = |e: &str, f: &str, nb: u32, push: u32| gpu.pipeline(shader(&if exact { format!("{e}.fconly") } else { format!("{f}.plain") }), nb, push);
        Kern {
            mv: p("mv_exact", "mv_fast", 5, 16),
            mm: p("mm_exact", "mm_fast", 5, 16),
            gemm: p("gemm_exact", "gemm_fast", 3, 64),
            rms: p("rms_exact", "rms_fast", 3, 16),
            rows: p("rms_rows", "rms_fast", 3, 16),
            quant: p("quant", "quant", 3, 16),
            ew: p("ew", "ew", 2, 16),
            exp: p("exp_int", "exp_plain", 2, 16),
            scores: p("attn_scores_exact", "attn_scores_fast", 3, 32),
            pv: p("attn_pv_exact", "attn_pv_fast", 3, 32),
        }
    };
    let cst = upload(gpu, &iexp::consts().words);
    const CTX: usize = 512;
    let fbuf = |n: usize| gpu.buffer((n * 4) as u64);
    // GPU_BENCH_ONLY=CAT[,CAT]: record only
    // those steps (each still followed by its barrier), for a breakdown by step:
    // mat (weight matrices), head (output), norm, qknorm, quant, ew (rope, residuals,
    // SiLU's product), att (scores and weighted values), exp, smsum (softmax sums).
    let only = std::env::var("GPU_BENCH_ONLY").ok();
    let on = |cat: &str| only.as_ref().is_none_or(|o| o.split(',').any(|c| c == cat));
    // (label, tokens, exact, improved: q/k norms and softmax sums one thread a row,
    // causal attention, q/k/v and gate/up each one matrix)
    let mut runs = vec![];
    if !prompt_only {
        runs.extend([("decode step (1 token, 512 positions in the cache)", 1usize, true, false), ("decode step (1 token, 512 positions in the cache)", 1, false, false)]);
    }
    for exact in [true, false] {
        for improved in [false, true] {
            runs.push(("prompt pass (512 tokens)", 512, exact, improved));
        }
    }
    for (label, n, exact, improved) in runs {
        let fx = fbuf(n * 3072); // activations (floats)
        let fy = fbuf(n * 3072);
        let w = fbuf(3072);
        let xq = gpu.buffer((n * 3072) as u64);
        let xd = fbuf(n * 96);
        let y = fbuf((n * 3072).max(out.0));
        let q = fbuf(n * 2048);
        let kc = fbuf(CTX * 1024);
        let sc = fbuf(n * 16 * CTX);
        let k = kern(exact);
        let s_rms = gpu.set(&k.rms, &[&fx, &w, &fy]);
        let s_rows = gpu.set(&k.rows, &[&fx, &w, &fy]);
        let s_quant = gpu.set(&k.quant, &[&fx, &xq, &xd]);
        let s_ew = gpu.set(&k.ew, &[&fx, &fy]);
        let s_exp = gpu.set(&k.exp, &[&cst, &sc]);
        let s_scores = gpu.set(&k.scores, &[&q, &kc, &sc]);
        let s_pv = gpu.set(&k.pv, &[&sc, &kc, &fy]);
        let s_sm = gpu.set(&k.rms, &[&sc, &w, &sc]);
        let s_sm_rows = gpu.set(&k.rows, &[&sc, &w, &sc]);
        let s_gemm_s = gpu.set(&k.gemm, &[&q, &kc, &sc]);
        let s_gemm_pv = gpu.set(&k.gemm, &[&sc, &kc, &fy]);
        // Improved: the stacked matrices (fewer, larger dispatches).
        let lw = if improved { &fused } else { &layers };
        let mat_sets: Vec<Vec<u64>> = lw
            .iter()
            .map(|l| l.iter().map(|(_, _, wq, wd)| gpu.set(if n == 1 { &k.mv } else { &k.mm }, &[wq, wd, &xq, &xd, &y])).collect())
            .collect();
        let out_set = gpu.set(&k.mv, &[&out.2, &out.3, &xq, &xd, &y]);
        let ndisp = std::cell::Cell::new(0usize);
        let mat = |c: &Cmd, set: u64, rows: usize, cols: usize, tokens: usize| {
            let push = [rows as u32, (cols / 32) as u32, tokens as u32, 0];
            let groups = if tokens == 1 {
                if exact { ((rows / 32) as u32, 1, 1) } else { ((rows / 8) as u32, 1, 1) }
            } else {
                ((rows / 64) as u32, (tokens / 64) as u32, 1)
            };
            gpu.dispatch(c, if tokens == 1 { &k.mv } else { &k.mm }, set, &push, groups);
            ndisp.set(ndisp.get() + 1);
        };
        let small = |c: &Cmd, p: &Pipe, set: u64, push: [u32; 8], groups: u32| {
            gpu.dispatch(c, p, set, &push, (groups, 1, 1));
            ndisp.set(ndisp.get() + 1);
        };
        let ew = |c: &Cmd, len: usize| small(c, &k.ew, s_ew, [len as u32, 0, 0, 0, 0, 0, 0, 0], len.div_ceil(256) as u32);
        let quantize = |c: &Cmd, len: usize| small(c, &k.quant, s_quant, [(len / 32) as u32, 0, 0, 0, 0, 0, 0, 0], (len / 32).div_ceil(64) as u32);
        let rms = |c: &Cmd, set: u64, len: usize, rows: usize| small(c, &k.rms, set, [len as u32, rows as u32, 0, 0, 0, 0, 0, 0], rows as u32);
        let rms_rows = |c: &Cmd, set: u64, len: usize, rows: usize| small(c, &k.rows, set, [len as u32, rows as u32, 0, 0, 0, 0, 0, 0], rows.div_ceil(64) as u32);
        let exp = |c: &Cmd, len: usize| small(c, &k.exp, s_exp, [0xc000_0000, len as u32, 0, 0, 0, 0, 0, 0], len.div_ceil(256) as u32);
        // With causal attention about half the scores exist (positions up to the query's).
        let nscores = if improved { n * 16 * (CTX + 64) / 2 } else { n * 16 * CTX };
        let record = |c: &Cmd, bar: bool| {
            let barrier = |c: &Cmd| if bar { gpu.barrier(c) };
            let step = |cat: &str, c: &Cmd, f: &dyn Fn(&Cmd)| {
                if on(cat) {
                    f(c);
                    barrier(c);
                }
            };
            gpu.begin(c);
            gpu.stamp(c, 0, true);
            for (li, l) in lw.iter().enumerate() {
                let ms = &mat_sets[li];
                // Matrix j of the plain list, or the stacked ones (qkv, o, gate+up, down).
                let fm = |c: &Cmd, plain: &[usize]| {
                    if improved {
                        let j = match plain[0] { 0 => 0, 3 => 1, 4 => 2, _ => 3 };
                        mat(c, ms[j], l[j].0, l[j].1, n);
                    } else {
                        plain.iter().for_each(|&j| mat(c, ms[j], l[j].0, l[j].1, n));
                    }
                };
                step("norm", c, &|c| rms(c, s_rms, 1024, n));
                step("quant", c, &|c| quantize(c, n * 1024));
                step("mat", c, &|c| fm(c, &[0, 1, 2]));
                step("qknorm", c, &|c| if improved && exact { rms_rows(c, s_rows, 128, n * 24) } else { rms(c, s_rms, 128, n * 24) });
                step("ew", c, &|c| ew(c, n * 3072)); // rope
                let att = [n as u32, 16, 8, 128, CTX as u32, 0, 0, 0];
                let (nn, ctx, causal) = (n as u32, CTX as u32, improved as u32);
                step("att", c, &|c| {
                    if n == 1 {
                        small(c, &k.scores, s_scores, att, ((n * 16 * CTX) as u32).div_ceil(128));
                    } else {
                        // Q K^T for the 16 heads as tiled products (see attn).
                        let push = [nn, ctx, 128, 0, 128, 16 * 128, 1, 2, 128, 1, 8 * 128, ctx, 16 * ctx, 1, causal, 0];
                        gpu.dispatch(c, &k.gemm, s_gemm_s, &push, (nn / 64, ctx / 64, 16));
                        ndisp.set(ndisp.get() + 1);
                    }
                });
                step("exp", c, &|c| exp(c, nscores));
                // Softmax sums in order (stand-in: an RMS norm of each query's scores).
                step("smsum", c, &|c| if improved && exact { rms_rows(c, s_sm_rows, CTX, n * 16) } else { rms(c, s_sm, CTX, n * 16) });
                step("att", c, &|c| {
                    if n == 1 {
                        small(c, &k.pv, s_pv, att, ((n * 16 * 128) as u32).div_ceil(128));
                    } else {
                        let push = [nn, 128, ctx, 0, ctx, 16 * ctx, 1, 2, 128, 8 * 128, 1, 128, 16 * 128, 1, 2 * causal, 0];
                        gpu.dispatch(c, &k.gemm, s_gemm_pv, &push, (nn / 64, 2, 16));
                        ndisp.set(ndisp.get() + 1);
                    }
                });
                step("quant", c, &|c| quantize(c, n * 2048));
                step("mat", c, &|c| fm(c, &[3]));
                step("ew", c, &|c| ew(c, n * 1024)); // residual
                step("norm", c, &|c| rms(c, s_rms, 1024, n));
                step("quant", c, &|c| quantize(c, n * 1024));
                step("mat", c, &|c| fm(c, &[4, 5]));
                step("exp", c, &|c| exp(c, n * 3072)); // SiLU's exponentials
                step("ew", c, &|c| ew(c, n * 3072)); // times up
                step("quant", c, &|c| quantize(c, n * 3072));
                step("mat", c, &|c| fm(c, &[6]));
                step("ew", c, &|c| ew(c, n * 1024)); // residual
            }
            step("head", c, &|c| {
                rms(c, s_rms, 1024, 1);
                barrier(c);
                quantize(c, 1024);
                barrier(c);
                mat(c, out_set, out.0, out.1, 1); // logits of the last token only
            });
            gpu.stamp(c, 1, false);
            gpu.end(c);
        };
        for bar in [true, false] {
            if !bar && (n > 1 || only.is_some()) {
                continue; // without barriers: for the decode step only
            }
            let c = gpu.cmd();
            ndisp.set(0);
            let t = Instant::now();
            record(&c, bar);
            let rec = us(t);
            let nd = ndisp.get();
            let reps = if n == 1 { 30 } else { 7 };
            gpu.run(&c, false);
            gpu.run(&c, false);
            let mut wv = Vec::new();
            let mut gv = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                gpu.run(&c, false);
                wv.push(us(t));
                gv.push(gpu.stamps(2)[1] / 1e3);
            }
            let (wm, gm) = (median(&wv), median(&gv));
            println!(
                "skeleton: {label}, {}{}{}{}: {nd} dispatches; GPU {:.2} ms, submit+wait {:.2} ms (p90 {:.2}, min {:.2}), recording {:.2} ms => {:.0} tok/s by wall time, {:.0} by GPU time",
                if exact { "A exact" } else { "B fast" },
                if improved { ", causal attention + q/k norms a thread a row + stacked matrices" } else { "" },
                if bar { "" } else { ", NO barriers (wrong results; the GPU work alone)" },
                only.as_ref().map(|o| format!(", ONLY {o}")).unwrap_or_default(),
                gm / 1e3,
                wm / 1e3,
                pct(&wv, 0.9) / 1e3,
                pct(&wv, 0.0) / 1e3,
                rec / 1e3,
                n as f64 / (wm / 1e6),
                n as f64 / (gm / 1e6)
            );
        }
        for b in [fx, fy, w, xq, xd, y, q, kc, sc] {
            gpu.free(b);
        }
    }
}

// ---------------------------------------------------------------------------
// The CPU engine's own speed.

fn cpu(path: &str) {
    let model = Model::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e:?}")));
    let mut eng = Engine::with_threads(&model, 4);
    println!("cpu: {} kernel {}, {} threads", model.cfg.name, model.kernel(), eng.threads());
    let toks: Vec<u32> = (0..507u32).map(|i| 1000 + (i * 7919) % 30000).collect();
    let mut pv = Vec::new();
    for _ in 0..3 {
        let mut kv = VecKv::new(&model);
        let t = Instant::now();
        eng.forward_batch(&model, &mut kv, &toks, 0, Logits::Last).unwrap();
        pv.push(toks.len() as f64 / t.elapsed().as_secs_f64());
    }
    println!("cpu: prompt of {} tokens: {:.0} tok/s (median of 3: {:?})", toks.len(), median(&pv), pv.iter().map(|v| v.round()).collect::<Vec<_>>());
    let mut dv = Vec::new();
    for _ in 0..3 {
        let mut kv = VecKv::new(&model);
        eng.forward_batch(&model, &mut kv, &toks[..16], 0, Logits::Last).unwrap();
        let t = Instant::now();
        for i in 0..128 {
            eng.forward(&model, &mut kv, toks[16 + i], 16 + i, true).unwrap();
        }
        dv.push(128.0 / t.elapsed().as_secs_f64());
    }
    println!("cpu: decode, 128 tokens after 16: {:.1} tok/s (median of 3: {:?})", median(&dv), dv.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>());
    let mut dv = Vec::new();
    for _ in 0..3 {
        let mut kv = VecKv::new(&model);
        eng.forward_batch(&model, &mut kv, &toks, 0, Logits::Last).unwrap();
        let t = Instant::now();
        for i in 0..64 {
            eng.forward(&model, &mut kv, toks[i], 507 + i, true).unwrap();
        }
        dv.push(64.0 / t.elapsed().as_secs_f64());
    }
    println!("cpu: decode, 64 tokens after 507: {:.1} tok/s (median of 3)", median(&dv));
}
