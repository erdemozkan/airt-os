//! How one parallel matrix region scales over threads (cost model, milestone 4):
//! `Model::matmuls` on one Q8_0 matrix of R rows x C columns for n inputs, split
//! into chunks of rows as the engine splits it, on 1, 2, 3 and 4 threads.
//!
//!   cargo run --release --no-default-features -p airt-engine --example regionbench [-- --ms=250]
//!
//! Two cases per shape: (a) the calling thread quantizes the inputs right before
//! every call, as the forward pass does (the other threads then read freshly
//! written activations), and (b) the same quantized inputs are reused. Their
//! difference is the cost of moving the inputs between the cores; the trend over
//! R at a fixed C shows costs per chunk or per row. Random weights with small block
//! scales. `AIRT_KERNEL` picks the kernel. `--ms=N`: time per measurement (default
//! 250). Output, one line per measurement (times per call in microseconds):
//!   region ROWS COLS N THREADS CASE CALLS MIN_US MEDIAN_US

use airt_engine::blocks::DType;
use airt_engine::pool::Pool;
use airt_engine::quant::{dot_row, f32_to_f16_bits, Kernel, Q8Batch, Q8Vec};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

/// A random generator (xorshift).
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// `rows` rows of `cols` Q8_0 values: random quants, block scales 0.01.
fn matrix(rows: usize, cols: usize) -> Vec<u8> {
    let bb = DType::Q8_0.block_bytes();
    let mut next = rng(rows as u64 * 31 + cols as u64);
    let mut m: Vec<u8> = (0..rows * cols / DType::Q8_0.block_values() * bb).map(|_| next() as u8).collect();
    let d = f32_to_f16_bits(0.01).to_le_bytes();
    for blk in m.chunks_exact_mut(bb) {
        blk[..2].copy_from_slice(&d);
    }
    m
}

/// One region: rows in chunks handed out to the pool's threads as `Model::matmuls` does.
fn region(pool: &Pool, kernel: Kernel, m: &[u8], rows: usize, qx: &[Q8Vec], out: &[AtomicU32]) {
    let row_bytes = m.len() / rows;
    let n = qx.len();
    let batch = (n > 1).then(|| Q8Batch::new(qx));
    let do_rows = |first: usize, count: usize| {
        for r in first..first + count {
            let row = &m[r * row_bytes..(r + 1) * row_bytes];
            match &batch {
                Some(b) => b.dot_row(kernel, DType::Q8_0, row, |t, v| out[t * rows + r].store(v.to_bits(), Ordering::Relaxed)),
                None => {
                    for (t, x) in qx.iter().enumerate() {
                        out[t * rows + r].store(dot_row(kernel, DType::Q8_0, row, x).to_bits(), Ordering::Relaxed);
                    }
                }
            }
        }
    };
    let threads = pool.threads();
    if threads == 1 {
        do_rows(0, rows);
        return;
    }
    // The engine's chunk size (`Model::matmuls`).
    let chunk = rows.div_ceil(threads * 4).next_multiple_of(8).max(16);
    let total = rows.div_ceil(chunk);
    let next = AtomicUsize::new(0);
    pool.run(&|_| loop {
        let c = next.fetch_add(1, Ordering::Relaxed);
        if c >= total {
            break;
        }
        let start = c * chunk;
        do_rows(start, chunk.min(rows - start));
    });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let budget = args.iter().find_map(|a| a.strip_prefix("--ms=")).map_or(250.0, |v| v.parse::<f64>().expect("--ms takes a number")) / 1e3;
    let kernel = Kernel::from_env();
    eprintln!("kernel {kernel}, {budget} s per measurement");
    let max_threads = 4;
    let pools: Vec<Pool> = (1..=max_threads).map(Pool::new).collect();
    // Correctness first: every thread count gives the one-thread loop's results, which match dot_row.
    {
        let (rows, cols) = (1000usize, 1024usize);
        let m = matrix(rows, cols);
        for n in [1usize, 16] {
            let mut next = rng(3);
            let qx: Vec<Q8Vec> = (0..n)
                .map(|_| {
                    let mut q = Q8Vec::new();
                    q.quantize(&(0..cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>());
                    q
                })
                .collect();
            let want: Vec<u32> = (0..n * rows).map(|i| dot_row(kernel, DType::Q8_0, &m[(i % rows) * (m.len() / rows)..(i % rows + 1) * (m.len() / rows)], &qx[i / rows]).to_bits()).collect();
            for pool in &pools {
                let out: Vec<AtomicU32> = (0..n * rows).map(|_| AtomicU32::new(0)).collect();
                region(pool, kernel, &m, rows, &qx, &out);
                let got: Vec<u32> = out.iter().map(|v| v.load(Ordering::Relaxed)).collect();
                let one = if n == 1 { got == want } else { got.iter().zip(&want).all(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs() <= 1e-3 * f32::from_bits(*b).abs().max(1.0)) };
                assert!(one, "{} threads, n {n}: the region's results differ from dot_row", pool.threads());
            }
        }
        eprintln!("check: 1-4 threads give the same results as dot_row (n 1 and 16)");
    }
    for &rows in &[576usize, 1024, 2048, 6144] {
        for &cols in &[576usize, 1024, 2048, 3072] {
            let m = matrix(rows, cols);
            for &n in &[1usize, 16] {
                let mut next = rng(7 + n as u64);
                let xs: Vec<Vec<f32>> = (0..n).map(|_| (0..cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
                let mut qx: Vec<Q8Vec> = (0..n).map(|_| Q8Vec::new()).collect();
                for (q, x) in qx.iter_mut().zip(&xs) {
                    q.quantize(x);
                }
                let out: Vec<AtomicU32> = (0..n * rows).map(|_| AtomicU32::new(0)).collect();
                for pool in &pools {
                    for case in ["a", "b"] {
                        region(pool, kernel, &m, rows, &qx, &out); // warm-up
                        let mut times = Vec::new();
                        let start = Instant::now();
                        while start.elapsed().as_secs_f64() < budget || times.len() < 5 {
                            if case == "a" {
                                // The calling thread writes the inputs anew, as the forward pass does.
                                for (q, x) in qx.iter_mut().zip(&xs) {
                                    q.quantize(x);
                                }
                            }
                            let t = Instant::now();
                            region(pool, kernel, &m, rows, &qx, &out);
                            times.push(t.elapsed().as_secs_f64() * 1e6);
                        }
                        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        println!("region {rows} {cols} {n} {} {case} {} {:.2} {:.2}", pool.threads(), times.len(), times[0], times[times.len() / 2]);
                    }
                }
            }
        }
    }
    eprintln!("done");
}
