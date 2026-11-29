//! A device's speed for this engine, predicted from a few numbers about it
//! (step 2 of the device cost model, `COST-MODEL.md`).
//!
//! The work of a pass (`work::pass_work`) becomes time per phase:
//!
//! - **computing**: instructions / (instructions per cycle x clock x cores in use),
//!   where instructions = multiply-adds x the kernel's instructions per
//!   multiply-add (measured under kwemu, `insns_per_mac`), plus the attention
//!   and element-wise instructions;
//! - **memory**: bytes / the bandwidth of the cores in use;
//! - the phase takes the longer of the two (the other overlaps with it), plus
//!   the cost of handing work to the threads once per parallel region.
//!
//! A device is `Device`: clock, cores, instructions per cycle in our matrix
//! kernels and in float code, memory bandwidth. The presets' numbers say where
//! they come from; ones that are estimates are to be calibrated on the device.

use crate::blocks::DType;
use crate::infer::{Logits, PHASES};
use crate::model::{Mat, Model};
use crate::quant::Kernel;
use crate::work::{self, pass_work};

/// What the engine runs on.
#[derive(Debug, Clone)]
pub struct Device {
    /// Short name (`--device=`).
    pub name: &'static str,
    /// The processor and memory, for people.
    pub about: &'static str,
    /// Cores the engine's threads can use (performance cores; one thread each).
    pub cores: usize,
    /// Clock under load, GHz.
    pub ghz: f64,
    /// The matrix kernel the engine picks there.
    pub kernel: Kernel,
    /// Instructions per cycle per core in the matrix kernels.
    pub ipc_matrix: f64,
    /// Instructions per cycle per core in float code (attention, norms, rotary).
    pub ipc_float: f64,
    /// Memory bandwidth the cores reach together (GB/s, 1e9 bytes).
    pub mem_gbs: f64,
    /// Memory bandwidth one core reaches alone (GB/s).
    pub core_gbs: f64,
    /// Handing work to the threads and waiting for the last one, per parallel
    /// region (microseconds; not counted on one thread).
    pub sync_us: f64,
    /// Where the numbers come from.
    pub source: &'static str,
}

/// The devices known so far.
pub fn presets() -> Vec<Device> {
    vec![
        Device {
            name: "m3",
            about: "Apple M3 (MacBook Air): 4 performance cores at 4.05 GHz, LPDDR5-6400 (100 GB/s)",
            cores: 4,
            ghz: 4.05,
            kernel: Kernel::Dotprod,
            ipc_matrix: 6.6,
            ipc_float: 4.0,
            mem_gbs: 60.0,
            core_gbs: 60.0,
            sync_us: 2.0,
            source: "ipc_matrix from SmolLM2 Q8_0 neon on one thread (27 G instructions/s); mem_gbs from four \
                     threads on Q8_0 (55-60 GB/s); ipc_float and sync_us estimated",
        },
        Device {
            name: "i7-7567u",
            about: "Intel Core i7-7567U (2017 MacBook Pro): 2 cores (4 threads) at 3.9 GHz, AVX2, LPDDR3-2133 (34 GB/s)",
            cores: 2,
            ghz: 3.9,
            kernel: Kernel::Avx2,
            ipc_matrix: 3.0,
            ipc_float: 2.5,
            mem_gbs: 25.0,
            core_gbs: 15.0,
            sync_us: 4.0,
            source: "estimated from the specification; to calibrate on the MacBook Pro (27 tok/s measured in UTM)",
        },
        Device {
            name: "pi5",
            about: "Raspberry Pi 5: 4 Cortex-A76 cores at 2.4 GHz, dotprod, LPDDR4X-4267 32-bit (17 GB/s)",
            cores: 4,
            ghz: 2.4,
            kernel: Kernel::Dotprod,
            ipc_matrix: 3.0,
            ipc_float: 2.0,
            mem_gbs: 10.0,
            core_gbs: 6.0,
            sync_us: 5.0,
            source: "estimated from the specification (A76: 4-wide, two 128-bit SIMD pipes); to calibrate on a Pi 5",
        },
        Device {
            name: "orin-nano",
            about: "Jetson Orin Nano 8 GB: 6 Cortex-A78AE cores at 1.5 GHz, dotprod, LPDDR5 128-bit (68 GB/s, shared with the GPU)",
            cores: 6,
            ghz: 1.5,
            kernel: Kernel::Dotprod,
            ipc_matrix: 3.2,
            ipc_float: 2.2,
            mem_gbs: 45.0,
            core_gbs: 12.0,
            sync_us: 6.0,
            source: "estimated from the specification (A78: 4-wide, two 128-bit SIMD pipes); to calibrate on a Jetson",
        },
    ]
}

pub fn preset(name: &str) -> Option<Device> {
    presets().into_iter().find(|d| d.name == name)
}

/// Instructions per multiply-add of a matrix product in `dtype` on `kernel`,
/// one input at a time or `batched` (four inputs per pass over the weights).
/// Measured under kwemu for neon and the compiler-vectorized scalar kernel
/// (`COST-MODEL.md`); the others are estimates until measured.
pub fn insns_per_mac(kernel: Kernel, dtype: DType, batched: bool) -> f64 {
    // neon, measured: Q8_0 1.00 / 0.65, Q4_K 1.00, Q6_K 1.10-1.28.
    let neon = match dtype {
        DType::Q8_0 => 1.0,
        DType::Q4_0 | DType::Q4_1 | DType::Q4K => 1.0,
        DType::Q5_0 | DType::Q5_1 | DType::Q5K => 1.1,
        DType::Q6K => 1.2,
        DType::F32 | DType::F16 => 1.5,
    };
    let neon = if batched { neon * 0.65 } else { neon };
    match kernel {
        Kernel::Neon | Kernel::Simd128 => neon,
        Kernel::Scalar => neon * 1.08,
        // One `sdot` does 16 multiply-adds where neon needs 4 instructions:
        // an estimate until kwemu runs `sdot`.
        Kernel::Dotprod => neon * 0.6,
        // 256-bit vectors, twice neon's width: an estimate.
        Kernel::Avx2 => neon * 0.55,
        Kernel::Float => neon * 2.0,
    }
}

/// Instructions per multiply-add in attention (float), measured: 2.5-3.1.
const ATTENTION_INSNS_PER_MAC: f64 = 3.0;
/// Instructions per "other" operation (`Work::other`), measured: norms and
/// SwiGLU about 6, rotary positions (sine and cosine) about 16.
const NORM_INSNS_PER_OP: f64 = 6.0;
const ROPE_INSNS_PER_OP: f64 = 16.0;

/// One phase's predicted time and what limits it.
#[derive(Debug, Default, Clone, Copy)]
pub struct PhaseCost {
    pub instructions: f64,
    pub bytes: f64,
    /// Seconds computing, moving memory, and handing work to threads.
    pub compute_s: f64,
    pub memory_s: f64,
    pub sync_s: f64,
}

impl PhaseCost {
    pub fn seconds(&self) -> f64 {
        self.compute_s.max(self.memory_s) + self.sync_s
    }

    pub fn memory_bound(&self) -> bool {
        self.memory_s > self.compute_s
    }
}

/// The predicted time of `Engine::forward_batch` with `n` tokens at `pos` on
/// `dev` with `threads` threads, per phase.
pub fn predict(model: &Model, dev: &Device, threads: usize, pos: usize, n: usize, want: Logits) -> [PhaseCost; PHASES] {
    let mut out = [PhaseCost::default(); PHASES];
    if n == 0 {
        return out;
    }
    let w = pass_work(model, pos, n, want);
    let t = threads.clamp(1, dev.cores);
    let batched = n >= 4;

    // Instructions: the matrix products by format, the rest by kind.
    let mut add_mat = |phase: usize, m: &Mat, inputs: usize| {
        out[phase].instructions += (m.rows * m.cols * inputs) as f64 * insns_per_mac(dev.kernel, m.dtype, batched);
    };
    for l in &model.layers {
        for m in [&l.wq, &l.wk, &l.wv] {
            add_mat(work::QKV, m, n);
        }
        add_mat(work::ATTN_OUT, &l.wo, n);
        add_mat(work::FFN_GATE_UP, &l.w_gate, n);
        add_mat(work::FFN_GATE_UP, &l.w_up, n);
        add_mat(work::FFN_DOWN, &l.w_down, n);
    }
    let logit_rows = match want {
        Logits::None => 0,
        Logits::Last => 1,
        Logits::All => n,
    };
    if logit_rows > 0 {
        add_mat(work::LOGITS, &model.out, logit_rows);
    }
    out[work::ATTENTION].instructions += w[work::ATTENTION].macs as f64 * ATTENTION_INSNS_PER_MAC;
    out[work::ROPE_CACHE].instructions += w[work::ROPE_CACHE].other as f64 * ROPE_INSNS_PER_OP;
    for p in [work::NORMS, work::ATTENTION, work::LOGITS] {
        out[p].instructions += w[p].other as f64 * NORM_INSNS_PER_OP;
    }

    // Parallel regions per pass (one per matrix call and per layer's attention).
    let layers = model.layers.len() as f64;
    let regions = |p: usize| -> f64 {
        match p {
            work::QKV | work::ATTENTION | work::ATTN_OUT | work::FFN_GATE_UP | work::FFN_DOWN => layers,
            work::LOGITS if logit_rows > 0 => 1.0,
            _ => 0.0,
        }
    };
    let hz = dev.ghz * 1e9;
    for (p, c) in out.iter_mut().enumerate() {
        // The embedding lookup, norms and rotary positions run on the calling thread.
        let tp = if matches!(p, work::EMBED | work::NORMS | work::ROPE_CACHE) { 1 } else { t };
        let ipc = if matches!(p, work::QKV | work::ATTN_OUT | work::FFN_GATE_UP | work::FFN_DOWN | work::LOGITS) { dev.ipc_matrix } else { dev.ipc_float };
        c.bytes = (w[p].weight_bytes + w[p].kv_read + w[p].kv_write) as f64;
        c.compute_s = c.instructions / (ipc * hz * tp as f64);
        c.memory_s = c.bytes / (dev.mem_gbs.min(dev.core_gbs * tp as f64) * 1e9);
        c.sync_s = if t > 1 { regions(p) * dev.sync_us * 1e-6 } else { 0.0 };
    }
    out
}

/// Predicted tokens/s generating at context positions `pos..pos + tokens`.
pub fn generation_tok_s(model: &Model, dev: &Device, threads: usize, pos: usize, tokens: usize) -> f64 {
    let secs: f64 = (pos..pos + tokens).map(|p| predict(model, dev, threads, p, 1, Logits::Last).iter().map(PhaseCost::seconds).sum::<f64>()).sum();
    tokens as f64 / secs.max(1e-12)
}

/// Predicted tokens/s reading a prompt of `tokens` in batches of `batch`.
pub fn prompt_tok_s(model: &Model, dev: &Device, threads: usize, tokens: usize, batch: usize) -> f64 {
    let batch = batch.max(1);
    let mut secs = 0.0;
    let mut pos = 0;
    while pos < tokens {
        let n = batch.min(tokens - pos);
        let want = if pos + n >= tokens { Logits::Last } else { Logits::None };
        secs += predict(model, dev, threads, pos, n, want).iter().map(PhaseCost::seconds).sum::<f64>();
        pos += n;
    }
    tokens as f64 / secs.max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_complete() {
        for d in presets() {
            assert!(d.cores > 0 && d.ghz > 0.0 && d.ipc_matrix > 0.0 && d.ipc_float > 0.0 && d.mem_gbs > 0.0 && d.core_gbs > 0.0, "{}", d.name);
            assert_eq!(preset(d.name).unwrap().name, d.name);
        }
    }

    #[test]
    fn longer_of_compute_and_memory() {
        let c = PhaseCost { compute_s: 2.0, memory_s: 3.0, sync_s: 0.5, ..Default::default() };
        assert_eq!(c.seconds(), 3.5);
        assert!(c.memory_bound());
    }
}
