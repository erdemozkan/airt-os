//! The attention phase alone on a made-up f32 cache whose addresses are set by options, to
//! tell apart why a cache layout makes attention slower (COST-MODEL.md, the i7's superblocks).
//!
//!   cargo run --release --no-default-features -p airt-engine --example attnbench -- --shape=qwen3 [options]
//!
//! It runs what the engine's attention runs for one generated token, layer after layer: on a
//! pool of `--threads=N` threads (default 2), one (head) job at a time, the scores of the query
//! against every cached key of the head's key/value head, a softmax, then the weighted sum of the
//! cached values into the head's output, which is read and written in memory for every position
//! (the same loops as `KvLayout::key_dot` and `add_value` for f32). Contexts go from `--from=N`
//! to `--to=N` positions (default 48 and 496, as in a 448-token chat) in steps of `--step=N`
//! (default 4); it prints the mean time per token, the best of `--reps=N` passes (default 3).
//!
//! Shapes (heads, key/value heads, head size, layers): smollm2 9 3 64 30, qwen3 16 8 128 28,
//! llama 32 8 64 16. A slot (one position of one layer) is the keys of every key/value head
//! then the values, `2 x kv_heads x head_size x 4` bytes, as in the engine.
//!
//! Where things are (every buffer starts on a 4 KiB boundary):
//!   `--pad=N`      N bytes added to the stride between positions (default 0)
//!   `--offset=N`   position 0 starts N bytes past the boundary
//!   `--gap=N`, `--gap-run=R`  N bytes more after every R positions (default R 16): airtd's
//!                  block colouring inside one buffer when N is 128
//!   `--split`      keys and values in two buffers (each position's keys then the next
//!                  position's: stride `kv_heads x head_size x 4` + pad), values' buffer at
//!                  `--v-offset=N` bytes past its boundary
//!   `--out=engine` (default) the outputs one after another, head h at h x head_size x 4 bytes
//!                  past `--out-offset=N` bytes from a 4 KiB boundary, as the engine's
//!                  `att_out`; `--out=alias` each head's output at the same address modulo 4 KiB
//!                  as its values at position 0 (with `--out-delta=D`: D bytes after that), in
//!                  a buffer of its own
//! Output, one line:
//!   attn SHAPE threads=N LAYOUT ms/token=MEAN best-of-REPS, then the addresses (mod 4 KiB) of
//!   head 0's keys and values at positions 0..3 and of the first outputs.

use airt_engine::pool::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Shape {
    name: &'static str,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_layer: usize,
}

const SHAPES: [Shape; 3] = [
    Shape { name: "smollm2", n_head: 9, n_kv: 3, hd: 64, n_layer: 30 },
    Shape { name: "qwen3", n_head: 16, n_kv: 8, hd: 128, n_layer: 28 },
    Shape { name: "llama", n_head: 32, n_kv: 8, hd: 64, n_layer: 16 },
];

/// A buffer of at least `bytes` bytes, filled with small numbers, whose byte `base` is on a
/// 4 KiB boundary. `ptr` is taken once from the buffer, mutably: every read and write goes
/// through it.
struct Aligned {
    _buf: Vec<f32>,
    ptr: usize,
}

impl Aligned {
    fn new(bytes: usize) -> Aligned {
        let mut buf: Vec<f32> = (0..bytes / 4 + 2048).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
        let p = buf.as_mut_ptr() as usize;
        Aligned { _buf: buf, ptr: p + (4096 - p % 4096) % 4096 }
    }
    /// The address `byte_off` bytes past the boundary.
    fn at(&self, byte_off: usize) -> usize {
        self.ptr + byte_off
    }
}

#[inline]
fn key_dot(k: &[f32], q: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (qc, kc) in q.chunks_exact(8).zip(k.chunks_exact(8)) {
        for j in 0..8 {
            acc[j] += qc[j] * kc[j];
        }
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

#[inline]
fn add_value(v: &[f32], w: f32, out: &mut [f32]) {
    for (o, c) in out.iter_mut().zip(v) {
        *o += w * c;
    }
}

fn main() {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| flags.iter().find_map(|a| a.strip_prefix(name));
    let num = |name: &str, default: usize| {
        flag(name).map_or(default, |v| v.parse().unwrap_or_else(|_| {
            eprintln!("{name} takes a number");
            std::process::exit(2)
        }))
    };
    let shape_name = flag("--shape=").unwrap_or("qwen3");
    let Some(s) = SHAPES.iter().find(|s| s.name == shape_name) else {
        eprintln!("--shape takes smollm2, qwen3 or llama");
        std::process::exit(2)
    };
    let threads = num("--threads=", 2);
    let (from, to, step, reps) = (num("--from=", 48), num("--to=", 496), num("--step=", 4).max(1), num("--reps=", 3).max(1));
    let (pad, offset, gap, gap_run) = (num("--pad=", 0), num("--offset=", 0), num("--gap=", 0), num("--gap-run=", 16).max(1));
    let split = flags.iter().any(|a| a == "--split");
    let v_offset = num("--v-offset=", 0);
    let out_mode = flag("--out=").unwrap_or("engine");
    let (out_offset, out_delta) = (num("--out-offset=", 0), num("--out-delta=", 0));
    if out_mode != "engine" && out_mode != "alias" {
        eprintln!("--out takes engine or alias");
        std::process::exit(2)
    }

    let kvd = s.n_kv * s.hd * 4; // bytes of one position's keys (or values)
    let stride = if split { kvd } else { 2 * kvd } + pad;
    let at = |p: usize| offset + p * stride + p / gap_run * gap;
    let span = at(to) + stride;
    // Per layer: the key buffer (keys and values when not split) and the value buffer.
    let layers: Vec<(Aligned, Option<Aligned>)> = (0..s.n_layer).map(|_| (Aligned::new(span), split.then(|| Aligned::new(span + v_offset)))).collect();
    // Address of head kvh's keys / values at position p of layer l.
    let k_addr = |l: usize, p: usize, kvh: usize| layers[l].0.at(at(p) + kvh * s.hd * 4);
    let v_addr = |l: usize, p: usize, kvh: usize| match &layers[l].1 {
        Some(v) => v.at(v_offset + at(p) + kvh * s.hd * 4),
        None => layers[l].0.at(at(p) + kvd + kvh * s.hd * 4),
    };
    let group = s.n_head / s.n_kv;
    // Outputs: the engine's single buffer, or one per head placed against its values.
    let out_engine = Aligned::new(out_offset + s.n_head * s.hd * 4 + 4096);
    let out_heads: Vec<Aligned> = (0..s.n_head).map(|_| Aligned::new(s.hd * 4 + 8192)).collect();
    let out_addr = |h: usize| -> usize {
        if out_mode == "engine" {
            out_engine.at(out_offset + h * s.hd * 4)
        } else {
            let want = (v_addr(0, 0, h / group) + out_delta) % 4096;
            out_heads[h].at(want)
        }
    };
    let scores = Aligned::new(s.n_head * (to + 1) * 4);
    let scores_ptr = scores.at(0);
    let q: Vec<f32> = (0..s.n_head * s.hd).map(|i| ((i % 13) as f32 - 6.0) / 13.0).collect();
    let scale = 1.0 / (s.hd as f32).sqrt();
    let pool = Pool::new(threads);

    let mut best = f64::INFINITY;
    let mut checksum = 0f64;
    for _ in 0..reps {
        let t0 = Instant::now();
        let mut tokens = 0usize;
        let mut ctx = from;
        while ctx <= to {
            for l in 0..s.n_layer {
                let next = AtomicUsize::new(0);
                pool.run(&|_| loop {
                    let head = next.fetch_add(1, Ordering::Relaxed);
                    if head >= s.n_head {
                        break;
                    }
                    let kvh = head / group;
                    // SAFETY: each head is taken once; its scores and output are its own.
                    let (sc, out) = unsafe {
                        (
                            std::slice::from_raw_parts_mut((scores_ptr as *mut f32).add(head * (to + 1)), ctx),
                            std::slice::from_raw_parts_mut(out_addr(head) as *mut f32, s.hd),
                        )
                    };
                    let qh = &q[head * s.hd..(head + 1) * s.hd];
                    let mut max = f32::NEG_INFINITY;
                    for (p, x) in sc.iter_mut().enumerate() {
                        // SAFETY: the keys of position p, inside the layer's buffer.
                        let k = unsafe { std::slice::from_raw_parts(k_addr(l, p, kvh) as *const f32, s.hd) };
                        *x = key_dot(k, qh) * scale;
                        max = max.max(*x);
                    }
                    let mut sum = 0.0;
                    for x in sc.iter_mut() {
                        *x = (*x - max).exp();
                        sum += *x;
                    }
                    out.fill(0.0);
                    for (p, &e) in sc.iter().enumerate() {
                        // SAFETY: the values of position p, inside the layer's buffers.
                        let v = unsafe { std::slice::from_raw_parts(v_addr(l, p, kvh) as *const f32, s.hd) };
                        add_value(v, e / sum, out);
                    }
                });
            }
            tokens += 1;
            ctx += step;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / tokens as f64;
        best = best.min(ms);
        checksum += (0..s.n_head).map(|h| unsafe { *(out_addr(h) as *const f32) } as f64).sum::<f64>();
    }
    let layout = format!(
        "{}pad={pad} offset={offset} gap={gap}/{gap_run}{} out={out_mode}{}",
        if split { "split " } else { "" },
        if split { format!(" v-offset={v_offset}") } else { String::new() },
        if out_mode == "engine" { format!(" out-offset={out_offset}") } else { format!(" out-delta={out_delta}") }
    );
    let m4 = |a: usize| format!("{:#x}", a % 4096);
    let ks: Vec<String> = (0..4).map(|p| m4(k_addr(0, p, 0))).collect();
    let vs: Vec<String> = (0..4).map(|p| m4(v_addr(0, p, 0))).collect();
    let os: Vec<String> = (0..s.n_head.min(4)).map(|h| m4(out_addr(h))).collect();
    println!(
        "attn {} threads={threads} {layout} ms/token={best:.3} best-of-{reps} ctx={from}..{to}/{step} stride={stride} | head0 keys {} values {} outputs {} | check {checksum:.3}",
        s.name, ks.join(","), vs.join(","), os.join(",")
    );
}
