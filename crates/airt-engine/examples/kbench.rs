//! How fast one thread runs each weight format's matrix kernel, with the
//! weights in cache and streamed from memory, next to plain memory reading:
//! whether a format is limited by computing or by memory on this machine.
//!
//!   cargo run --release --no-default-features -p airt-engine --example kbench [-- --cols=2048 --mib=256]
//!
//! `AIRT_KERNEL` picks the kernel (default: the best this CPU runs). Rows have
//! `--cols` values (default 2048, like Llama 3.2 1B's output projection); the
//! "memory" matrix is `--mib` MiB (default 256), the "cache" one 256 KiB, read
//! over and over. Random weights with small block scales; the inputs are
//! quantized once. `--formats=Q6_K,Q8_0` runs only those; `--tiny-scales` uses
//! block scales that are subnormal in f16, as in many real Q6_K tensors.
//! `--batch=N` multiplies every row with N inputs at once, as a prompt does
//! (the four-input tiles, or the i8mm kernel's pairs); GMAC/s then counts all
//! N. With the `i8mm` kernel, rows run four at a time as the engine does
//! (`i8mm::rows_q8_one` for one Q8_0 input, `i8mm::rows` for a batch); with
//! `avx2` and `simd128`, Q8_0 runs a few rows at a time (`quant::rows_q8`).
//! `--formats=` also takes Q4_0, Q4_1, Q5_0, Q5_1 and Q5_K.

use airt_engine::blocks::DType;
use airt_engine::i8mm::{self, Q8Pairs};
use airt_engine::quant::{dot_row, f32_to_f16_bits, rows_q8, tiles_rows, Kernel, Q8Batch, Q8Vec};
use std::time::Instant;

/// A row-major matrix of random blocks, `bytes` long at least, whole rows.
fn matrix(dtype: DType, cols: usize, bytes: usize, seed: u64, scale: f32) -> (Vec<u8>, usize) {
    let row_bytes = cols / dtype.block_values() * dtype.block_bytes();
    let rows = (bytes / row_bytes).max(1);
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut m: Vec<u8> = (0..rows * row_bytes).map(|_| next() as u8).collect();
    // Block scales: finite f16 values (random bytes could be NaN).
    let d = f32_to_f16_bits(scale).to_le_bytes();
    for blk in m.chunks_exact_mut(dtype.block_bytes()) {
        let at: &[usize] = match dtype {
            DType::Q8_0 | DType::Q4_0 | DType::Q5_0 => &[0],
            DType::Q4K | DType::Q5K | DType::Q4_1 | DType::Q5_1 => &[0, 2],
            DType::Q6K => &[208],
            _ => &[],
        };
        for &o in at {
            blk[o..o + 2].copy_from_slice(&d);
        }
    }
    (m, rows)
}

/// Seconds for `reps` passes over every row of `m` with every input of `xs`,
/// and the sum (kept so the work is not optimized away).
fn run(kernel: Kernel, dtype: DType, m: &[u8], rows: usize, xs: &[Q8Vec], reps: usize) -> (f64, f32) {
    let row_bytes = m.len() / rows;
    let mut sum = 0f32;
    let i8mm = kernel == Kernel::I8mm;
    let mut pairs = Q8Pairs::default();
    let batch = Q8Batch::new(xs);
    let t = Instant::now();
    for _ in 0..reps {
        if i8mm && xs.len() == 1 && dtype == DType::Q8_0 {
            i8mm::rows_q8_one(m, row_bytes, &xs[0], |_, v| sum += v);
        } else if i8mm && xs.len() > 1 {
            // Laid out per pass over the matrix, as the engine does per matrix call.
            pairs.fill(xs);
            i8mm::rows(dtype, m, row_bytes, &pairs, |_, _, v| sum += v);
        } else if dtype == DType::Q8_0 && tiles_rows(kernel) {
            // A few rows at a time, as the engine does on avx2 and simd128.
            rows_q8(kernel, m, row_bytes, xs, Some(&batch), |_, _, v| sum += v);
        } else if xs.len() == 1 {
            for r in 0..rows {
                sum += dot_row(kernel, dtype, &m[r * row_bytes..(r + 1) * row_bytes], &xs[0]);
            }
        } else {
            for r in 0..rows {
                batch.dot_row(kernel, dtype, &m[r * row_bytes..(r + 1) * row_bytes], |_, v| sum += v);
            }
        }
    }
    (t.elapsed().as_secs_f64(), sum)
}

/// GB/s of one thread reading `buf` (8 bytes at a time, four sums), `reps` times.
fn read_gbs(buf: &[u8], reps: usize) -> (f64, u64) {
    let words: &[u64] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u64, buf.len() / 8) };
    let mut acc = [0u64; 4];
    let t = Instant::now();
    for _ in 0..reps {
        for c in words.chunks_exact(4) {
            for k in 0..4 {
                acc[k] = acc[k].wrapping_add(c[k]);
            }
        }
    }
    let secs = t.elapsed().as_secs_f64();
    (buf.len() as f64 * reps as f64 / secs / 1e9, acc.iter().fold(0, |a, b| a ^ b))
}

fn main() {
    airt_engine::probe_main_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |name: &str, default: usize| args.iter().find_map(|a| a.strip_prefix(name)).map_or(default, |v| v.parse().expect("a number"));
    let cols = num("--cols=", 2048);
    let mib = num("--mib=", 256);
    // --formats=Q6_K,Q8_0: only these.
    // --tiny-scales: block scales that are subnormal in f16 (2e-5), as in many
    // real Q6_K tensors, instead of 0.01.
    let scale = if args.iter().any(|a| a == "--tiny-scales") { 2e-5 } else { 0.01 };
    let only: Option<Vec<String>> = args.iter().find_map(|a| a.strip_prefix("--formats=")).map(|v| v.split(',').map(str::to_string).collect());
    let kernel = Kernel::from_env();
    let inputs = num("--batch=", 1).max(1);
    let q: Vec<Q8Vec> = (0..inputs)
        .map(|t| {
            let x: Vec<f32> = (0..cols).map(|i| (((i + 31 * t) * 7919) % 2001) as f32 / 500.0 - 2.0).collect();
            let mut q = Q8Vec::new();
            q.quantize(&x);
            q
        })
        .collect();

    let big = vec![1u8; mib << 20];
    let (gbs, chk) = read_gbs(&big, 3);
    drop(big);
    println!("kernel {}, rows of {cols} values, {inputs} input(s), block scales {scale}, one thread; plain reading of {mib} MiB: {gbs:.2} GB/s ({chk})", kernel.describe());
    println!("{:<6} {:<7} {:>10} {:>9} {:>10} {:>9}", "format", "weights", "GMAC/s", "GB/s", "ns/row", "bytes/MAC");
    let mut keep = 0f32;
    let all = [DType::Q8_0, DType::Q4K, DType::Q6K, DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q5K];
    for (i, dtype) in all.into_iter().enumerate() {
        let wanted = match &only {
            Some(o) => o.contains(&dtype.to_string()),
            None => i < 3,
        };
        if cols % dtype.block_values() != 0 || !wanted {
            continue;
        }
        for (label, bytes) in [("cache", 256 << 10), ("memory", mib << 20)] {
            let (m, rows) = matrix(dtype, cols, bytes, 7 + dtype.block_bytes() as u64, scale);
            // About 0.5 s of work, at least 3 passes over the memory matrix.
            let (warm, _) = run(kernel, dtype, &m, rows, &q, 1);
            let reps = ((0.5 / warm.max(1e-6)) as usize).clamp(3, 100_000);
            let (secs, s) = run(kernel, dtype, &m, rows, &q, reps);
            keep += s;
            let macs = (rows * cols * reps * inputs) as f64;
            println!(
                "{:<6} {:<7} {:>10.2} {:>9.2} {:>10.1} {:>9.3}",
                dtype.to_string(), label, macs / secs / 1e9, m.len() as f64 * reps as f64 / secs / 1e9,
                secs * 1e9 / (rows * reps) as f64, m.len() as f64 / (rows * cols * inputs) as f64
            );
        }
    }
    eprintln!("(checksum {keep})");
}
