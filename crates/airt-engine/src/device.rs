//! A device's speed for this engine, predicted from a few numbers about it
//! (steps 2 and 3 of the device cost model, `COST-MODEL.md`).
//!
//! The work of a pass (`work::pass_work`) becomes time per phase:
//!
//! - **computing**: instructions / (instructions per cycle x clock x cores in use),
//!   where instructions = multiply-adds x the kernel's instructions per
//!   multiply-add for the weight format (`Device::mac_cost`), plus the
//!   attention and element-wise instructions;
//! - **memory**: bytes / the bandwidth of the hardware threads in use;
//! - the phase takes the longer of the two (the other overlaps with it), plus
//!   the cost of handing work to the threads once per parallel region.
//!
//! A device is `Device`: clock, cores, instructions per cycle, its kernel's
//! cost per multiply-add, memory bandwidth. `examples/calibrate` fits the
//! numbers that cannot be read off a specification to measured runs
//! (`calibration/measurements.txt`); each preset says where its numbers come from.

use crate::blocks::DType;
use crate::infer::{Logits, PHASES};
use crate::model::{Mat, Model};
use crate::quant::Kernel;
use crate::work::{self, pass_work};

/// The weight-format groups of `Device::mac_cost`.
pub const FORMATS: [&str; 3] = ["Q8_0", "Q4/Q5", "Q6_K"];

fn format_group(dtype: DType) -> usize {
    match dtype {
        DType::Q8_0 | DType::F32 | DType::F16 => 0,
        DType::Q6K => 2,
        _ => 1,
    }
}

/// What the engine runs on.
#[derive(Debug, Clone)]
pub struct Device {
    /// Short name (`--device=`).
    pub name: &'static str,
    /// The processor and memory, for people.
    pub about: &'static str,
    /// Cores the engine's threads can use (performance cores).
    pub cores: usize,
    /// Hardware threads per core (2 with hyper-threading).
    pub smt: usize,
    /// Clock under load, GHz.
    pub ghz: f64,
    /// The matrix kernel the engine picks there.
    pub kernel: Kernel,
    /// Instructions per cycle per core in the matrix kernels.
    pub ipc_matrix: f64,
    /// Instructions per cycle per core in float code (attention, norms, rotary).
    pub ipc_float: f64,
    /// Instructions per multiply-add of the device's own kernel, one input at
    /// a time, by format group (`FORMATS`). Measured for neon; fitted on the
    /// device for the others, where the instructions are not counted (then they
    /// are "instructions at `ipc_matrix`": only their product with it is known).
    pub mac_cost: [f64; 3],
    /// Factor on `mac_cost` for the four-input kernels (prompts, drafts).
    pub batched: f64,
    /// Extra computing a core's second hardware thread adds (0.2 = 20%).
    pub smt_gain: f64,
    /// Memory bandwidth all threads reach together (GB/s, 1e9 bytes).
    pub mem_gbs: f64,
    /// The memory's specified peak bandwidth (GB/s): an upper bound for `mem_gbs`.
    pub peak_gbs: f64,
    /// Memory bandwidth one hardware thread reaches alone (GB/s).
    pub core_gbs: f64,
    /// Handing work to the threads and waiting for the last one, per parallel
    /// region (microseconds; not counted on one thread).
    pub sync_us: f64,
    /// Where the numbers come from.
    pub source: &'static str,
    /// Fitted to measured runs on the real device (else an estimate from its specification).
    pub calibrated: bool,
}

/// The devices known so far.
pub fn presets() -> Vec<Device> {
    vec![
        Device {
            name: "m3",
            about: "Apple M3 (MacBook Air): 4 performance cores at 4.05 GHz, LPDDR5-6400 (100 GB/s)",
            cores: 4,
            smt: 1,
            ghz: 4.05,
            kernel: Kernel::Dotprod,
            ipc_matrix: 6.6,
            ipc_float: 4.0,
            mac_cost: [0.670, 0.842, 1.084],
            batched: 0.530,
            smt_gain: 0.0,
            mem_gbs: 61.8,
            peak_gbs: 100.0,
            core_gbs: 61.2,
            sync_us: 0.0,
            source: "ipc_matrix from SmolLM2 Q8_0 neon on one thread (27 G instructions/s, 1 per multiply-add counted \
                     by kwemu); mac_cost, batched, memory and sync fitted to the 6 dotprod runs in \
                     calibration/measurements.txt and Llama's 10 phase times (generation within 4.7%; with \
                     a model left out of the fit, 3.0% on average)",
            calibrated: true,
        },
        Device {
            name: "i7-7567u",
            about: "Intel Core i7-7567U (2017 MacBook Pro): 2 cores (4 threads) at 3.9 GHz, AVX2, LPDDR3-2133 (34 GB/s)",
            cores: 2,
            smt: 2,
            ghz: 3.9,
            kernel: Kernel::Avx2,
            ipc_matrix: 3.0,
            ipc_float: 2.5,
            mac_cost: [1.305, 1.111, 1.027],
            batched: 0.464,
            smt_gain: 0.123,
            mem_gbs: 21.0,
            peak_gbs: 34.1,
            core_gbs: 20.5,
            sync_us: 5.8,
            source: "fitted to the 9 avx2 runs and 45 phase times in calibration/measurements.txt, measured after the \
                     subnormal-scale fix (generation within 5.7%, 2.6% on average; a Q8_0 model left out of the \
                     fit within 6%); mac_cost is in instructions at the assumed ipc_matrix 3",
            calibrated: true,
        },
        Device {
            name: "pi5",
            about: "Raspberry Pi 5: 4 Cortex-A76 cores at 2.4 GHz, dotprod, LPDDR4X-4267 32-bit (17 GB/s)",
            cores: 4,
            smt: 1,
            ghz: 2.4,
            kernel: Kernel::Dotprod,
            ipc_matrix: 3.0,
            ipc_float: 2.0,
            mac_cost: [0.670, 0.842, 1.084],
            batched: 0.530,
            smt_gain: 0.0,
            mem_gbs: 10.0,
            peak_gbs: 17.1,
            core_gbs: 6.0,
            sync_us: 5.0,
            source: "the dotprod kernel's costs fitted on the M3; the rest estimated from the specification (A76: 4-wide, \
                     two 128-bit SIMD pipes); to calibrate on a Pi 5",
            calibrated: false,
        },
        Device {
            name: "orin-nano",
            about: "Jetson Orin Nano 8 GB: 6 Cortex-A78AE cores at 1.5 GHz, dotprod, LPDDR5 128-bit (68 GB/s, shared with the GPU)",
            cores: 6,
            smt: 1,
            ghz: 1.5,
            kernel: Kernel::Dotprod,
            ipc_matrix: 3.2,
            ipc_float: 2.2,
            mac_cost: [0.670, 0.842, 1.084],
            batched: 0.530,
            smt_gain: 0.0,
            mem_gbs: 45.0,
            peak_gbs: 68.0,
            core_gbs: 12.0,
            sync_us: 6.0,
            source: "the dotprod kernel's costs fitted on the M3; the rest estimated from the specification (A78: 4-wide, \
                     two 128-bit SIMD pipes); to calibrate on a Jetson",
            calibrated: false,
        },
    ]
}

pub fn preset(name: &str) -> Option<Device> {
    presets().into_iter().find(|d| d.name == name)
}

/// Instructions per multiply-add of a matrix product in `dtype` on `kernel`,
/// one input at a time or `batched` (four inputs per pass over the weights),
/// as counted under kwemu for neon and the compiler-vectorized scalar kernel
/// (`COST-MODEL.md`); dotprod, avx2 and float are rough ratios to neon. Used
/// for a kernel other than the device's own (`Device::with_kernel`).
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
        Kernel::Dotprod => neon * 0.6,
        Kernel::Avx2 => neon * 0.55,
        Kernel::Float => neon * 2.0,
    }
}

impl Device {
    /// The device running `kernel` instead of its own: that kernel's costs
    /// from `insns_per_mac` (the device's fitted ones belong to its own kernel).
    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        if kernel != self.kernel {
            self.kernel = kernel;
            self.mac_cost = [DType::Q8_0, DType::Q4K, DType::Q6K].map(|d| insns_per_mac(kernel, d, false));
            self.batched = insns_per_mac(kernel, DType::Q8_0, true) / insns_per_mac(kernel, DType::Q8_0, false);
        }
        self
    }

    /// Instructions per multiply-add of a `dtype` matrix on the device's kernel.
    pub fn mac_cost_of(&self, dtype: DType, batched: bool) -> f64 {
        let c = self.mac_cost[format_group(dtype)];
        if batched {
            c * self.batched
        } else {
            c
        }
    }

    /// Cores' worth of computing from `threads` threads (hyper-threads add `smt_gain` each).
    fn compute_parallel(&self, threads: usize) -> f64 {
        let t = threads.clamp(1, self.cores * self.smt.max(1));
        let cores = t.min(self.cores);
        cores as f64 + self.smt_gain * (t - cores) as f64
    }

    /// Memory bandwidth of `threads` threads, bytes/s.
    fn bandwidth(&self, threads: usize) -> f64 {
        let t = threads.clamp(1, self.cores * self.smt.max(1));
        self.mem_gbs.min(self.core_gbs * t as f64) * 1e9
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
/// `dev` with `threads` threads (at most `cores x smt`), per phase.
pub fn predict(model: &Model, dev: &Device, threads: usize, pos: usize, n: usize, want: Logits) -> [PhaseCost; PHASES] {
    let mut out = [PhaseCost::default(); PHASES];
    if n == 0 {
        return out;
    }
    let w = pass_work(model, pos, n, want);
    let batched = n >= 4;

    // Instructions: the matrix products by format, the rest by kind.
    let mut add_mat = |phase: usize, m: &Mat, inputs: usize| {
        out[phase].instructions += (m.rows * m.cols * inputs) as f64 * dev.mac_cost_of(m.dtype, batched);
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
        let tp = if matches!(p, work::EMBED | work::NORMS | work::ROPE_CACHE) { 1 } else { threads.max(1) };
        let ipc = if matches!(p, work::QKV | work::ATTN_OUT | work::FFN_GATE_UP | work::FFN_DOWN | work::LOGITS) { dev.ipc_matrix } else { dev.ipc_float };
        c.bytes = (w[p].weight_bytes + w[p].kv_read + w[p].kv_write) as f64;
        c.compute_s = c.instructions / (ipc * hz * dev.compute_parallel(tp));
        c.memory_s = c.bytes / dev.bandwidth(tp);
        c.sync_s = if threads > 1 { regions(p) * dev.sync_us * 1e-6 } else { 0.0 };
    }
    out
}

/// Seconds of one pass (`predict`, summed over phases).
pub fn pass_seconds(model: &Model, dev: &Device, threads: usize, pos: usize, n: usize, want: Logits) -> f64 {
    predict(model, dev, threads, pos, n, want).iter().map(PhaseCost::seconds).sum()
}

/// Predicted tokens/s generating `tokens` one at a time from context position `pos`.
pub fn generation_tok_s(model: &Model, dev: &Device, threads: usize, pos: usize, tokens: usize) -> f64 {
    let secs: f64 = (pos..pos + tokens).map(|p| pass_seconds(model, dev, threads, p, 1, Logits::Last)).sum();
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
        secs += pass_seconds(model, dev, threads, pos, n, want);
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
            assert!(d.cores > 0 && d.smt > 0 && d.ghz > 0.0 && d.ipc_matrix > 0.0 && d.ipc_float > 0.0 && d.mem_gbs > 0.0 && d.core_gbs > 0.0, "{}", d.name);
            assert!(d.mac_cost.iter().all(|&c| c > 0.0) && d.batched > 0.0, "{}", d.name);
            assert!(d.mem_gbs <= d.peak_gbs, "{}", d.name);
            assert_eq!(preset(d.name).unwrap().name, d.name);
        }
    }

    #[test]
    fn calibrated_presets() {
        let calibrated: Vec<_> = presets().into_iter().filter(|d| d.calibrated).map(|d| d.name).collect();
        assert_eq!(calibrated, ["m3", "i7-7567u"]);
    }

    #[test]
    fn longer_of_compute_and_memory() {
        let c = PhaseCost { compute_s: 2.0, memory_s: 3.0, sync_s: 0.5, ..Default::default() };
        assert_eq!(c.seconds(), 3.5);
        assert!(c.memory_bound());
    }

    #[test]
    fn hyper_threads_add_part_of_a_core() {
        let mut d = preset("i7-7567u").unwrap();
        d.smt_gain = 0.25;
        assert_eq!(d.compute_parallel(1), 1.0);
        assert_eq!(d.compute_parallel(2), 2.0);
        assert_eq!(d.compute_parallel(4), 2.5);
        assert_eq!(d.compute_parallel(9), 2.5);
    }
}
