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
//!
//! `--shapes=RxC,RxC,...` measures only these shapes (n = 1, case a, no correctness check
//! beyond one-thread against many-thread results), with `--dtype=Q8_0|Q4_K|Q6_K|F16` (default
//! Q8_0), `--threads=1,2,4` and `--stream-mib=M`: enough copies of the matrix to fill M MiB,
//! used in turn, so that each call reads its weights from memory as a forward pass does
//! (a single small matrix would stay in the caches). Output, one line per measurement:
//!   region DTYPE ROWS COLS MIB THREADS CHUNKS CALLS MIN_US MEDIAN_US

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

/// `rows` rows of `cols` values in `dtype`: random bytes, with every scale (and F16 value) set
/// to a small normal number, so that no block has a subnormal or non-finite scale.
fn matrix_of(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let bb = dtype.block_bytes();
    let mut next = rng(seed * 7919 + rows as u64 * 31 + cols as u64);
    let mut m: Vec<u8> = (0..rows * cols / dtype.block_values() * bb).map(|_| next() as u8).collect();
    let h = |v: f32| f32_to_f16_bits(v).to_le_bytes();
    for blk in m.chunks_exact_mut(bb) {
        match dtype {
            DType::Q8_0 => blk[..2].copy_from_slice(&h(0.01)),
            DType::Q4K => {
                blk[..2].copy_from_slice(&h(0.01));
                blk[2..4].copy_from_slice(&h(0.001));
            }
            DType::Q6K => blk[208..210].copy_from_slice(&h(0.01)),
            DType::F16 => blk.copy_from_slice(&h((next() % 2001) as f32 / 1000.0 - 1.0)),
            other => panic!("regionbench has no matrix for {other:?}"),
        }
    }
    m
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
    region_of(pool, kernel, DType::Q8_0, m, rows, qx, out)
}

/// `region` for a matrix in any format.
fn region_of(pool: &Pool, kernel: Kernel, dtype: DType, m: &[u8], rows: usize, qx: &[Q8Vec], out: &[AtomicU32]) {
    let row_bytes = m.len() / rows;
    let n = qx.len();
    let batch = (n > 1).then(|| Q8Batch::new(qx));
    let do_rows = |first: usize, count: usize| {
        for r in first..first + count {
            let row = &m[r * row_bytes..(r + 1) * row_bytes];
            match &batch {
                Some(b) => b.dot_row(kernel, dtype, row, |t, v| out[t * rows + r].store(v.to_bits(), Ordering::Relaxed)),
                None => {
                    for (t, x) in qx.iter().enumerate() {
                        out[t * rows + r].store(dot_row(kernel, dtype, row, x).to_bits(), Ordering::Relaxed);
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
    if let Some(shapes) = args.iter().find_map(|a| a.strip_prefix("--shapes=")) {
        shapes_mode(&args, shapes, kernel, budget);
        return;
    }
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

/// `--shapes=...`: each shape in one format, n = 1, case a, over the given thread counts, with
/// the weights streamed from memory (`--stream-mib`).
fn shapes_mode(args: &[String], shapes: &str, kernel: Kernel, budget: f64) {
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name));
    let dtype = match flag("--dtype=").unwrap_or("Q8_0") {
        "Q8_0" => DType::Q8_0,
        "Q4_K" => DType::Q4K,
        "Q6_K" => DType::Q6K,
        "F16" => DType::F16,
        other => panic!("--dtype takes Q8_0, Q4_K, Q6_K or F16, not {other}"),
    };
    let threads: Vec<usize> = flag("--threads=").unwrap_or("1,2,4").split(',').map(|t| t.parse().expect("--threads takes numbers")).collect();
    let stream_mib: f64 = flag("--stream-mib=").map_or(0.0, |v| v.parse().expect("--stream-mib takes a number"));
    let pools: Vec<Pool> = threads.iter().map(|&t| Pool::new(t)).collect();
    for shape in shapes.split(',') {
        let (rows, cols) = shape.split_once('x').map(|(r, c)| (r.parse::<usize>().unwrap(), c.parse::<usize>().unwrap())).expect("--shapes takes RxC,RxC");
        assert!(cols % dtype.block_values() == 0, "{cols} columns are not whole {dtype:?} blocks");
        let one = matrix_of(dtype, rows, cols, 0);
        let mib = one.len() as f64 / 1048576.0;
        let copies = ((stream_mib / mib).ceil() as usize).max(1);
        let mut ms = vec![one];
        for k in 1..copies {
            ms.push(matrix_of(dtype, rows, cols, k as u64));
        }
        let mut next = rng(11);
        let x: Vec<f32> = (0..cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut qx = vec![Q8Vec::new()];
        qx[0].quantize(&x);
        let out: Vec<AtomicU32> = (0..rows).map(|_| AtomicU32::new(0)).collect();
        // Every thread count gives the one-thread results.
        let mut want: Option<Vec<u32>> = None;
        for pool in &pools {
            region_of(pool, kernel, dtype, &ms[0], rows, &qx, &out);
            let got: Vec<u32> = out.iter().map(|v| v.load(Ordering::Relaxed)).collect();
            match &want {
                Some(w) => assert!(w == &got, "{} threads give other results", pool.threads()),
                None => want = Some(got),
            }
        }
        for pool in &pools {
            let t = pool.threads();
            let chunks = if t == 1 { 1 } else { rows.div_ceil(rows.div_ceil(t * 4).next_multiple_of(8).max(16)) };
            for m in &ms {
                region_of(pool, kernel, dtype, m, rows, &qx, &out); // warm-up: every copy once
            }
            let mut times = Vec::new();
            let start = Instant::now();
            let mut k = 0;
            while start.elapsed().as_secs_f64() < budget || times.len() < 5 {
                qx[0].quantize(&x); // the calling thread writes the input anew, as the forward pass does
                let t0 = Instant::now();
                region_of(pool, kernel, dtype, &ms[k % ms.len()], rows, &qx, &out);
                times.push(t0.elapsed().as_secs_f64() * 1e6);
                k += 1;
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("region {dtype:?} {rows} {cols} {mib:.3} {t} {chunks} {} {:.2} {:.2}", times.len(), times[0], times[times.len() / 2]);
        }
    }
}
