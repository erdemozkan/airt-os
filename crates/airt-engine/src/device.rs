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
    /// Factor on `mac_cost` for the four-input kernels (prompts, drafts), by format
    /// group: they decode each block of weights once for four inputs, which saves
    /// more where decoding costs more.
    pub batched: [f64; 3],
    /// Attention, in instructions at `ipc_float`: per multiply-add of the scores
    /// and the weighted sum, and per (query head, cached position) for what each
    /// position costs besides them (reading its cache slot, the softmax step).
    pub attn_mac_cost: f64,
    pub attn_pos_cost: f64,
    /// More instructions per attention multiply-add of one token for each MB of
    /// key/value cache the pass reads: the longer the context, the less of the cache
    /// stays in the processor's caches, and each read waits longer. The tokens of a
    /// batch read the same positions together, so a batch pays it once, not per token.
    pub attn_cache_cost: f64,
    /// The same per (key/value head, position read) once per pass: a read that misses the caches
    /// waits per access (latency, the page table) whatever the head's width, and the query heads
    /// that share a key/value head find its slot in the cache after the first. The i7 fits this
    /// form (attention per window of 448-token generations, COST-MODEL.md); the M3 keeps the per
    /// multiply-add form, where a per-position form did not fit better.
    pub attn_cache_pos_cost: f64,
    /// `attn_cache_pos_cost` for a cache whose rows spread over the caches' sets: the distance from
    /// one position to the next falls at 16 or more places modulo 4 KiB (a slot with airtd's
    /// 128-byte pad: 32), so a long context costs less per position read. `attn_cache_pos_cost`
    /// holds for fewer places (a stride that is a multiple of 4 KiB, Qwen3's 8192-byte and
    /// Llama's 4096-byte slots in the engine's own layer cache: 1; SmolLM2's 1536 bytes: 8).
    pub attn_cache_pos_cost_unaliased: f64,
    /// `attn_pos_cost` for the same spread-out rows: measured, a padded cache's attention starts
    /// higher at short contexts and grows more slowly (truth10, truth11; COST-MODEL.md).
    pub attn_pos_cost_unaliased: f64,
    /// Instructions at `ipc_float` per cached key or value number read, counted once per
    /// key/value head (the query heads that share it find its rows in the caches): with a
    /// layer-major cache the M3's attention follows this, not the multiply-adds (COST-MODEL.md).
    pub attn_kv_cost: f64,
    /// Instructions at `ipc_float` per attention multiply-add when the keys and values come
    /// from the processor's caches: a pass's attention takes at least this. A prompt batch's
    /// tokens read the same positions one after another, so after the first token of the batch
    /// the rows are in the caches and the pass is bound by its multiply-adds, while one token
    /// at a time is bound by reading the keys and values (`attn_kv_cost`, then counted once per
    /// pass). On the M3 a prompt's attention costs about 0.57 cycles per multiply-add for all
    /// three models (COST-MODEL.md); 0 leaves a device's attention as the terms above give it.
    pub attn_mac_floor: f64,
    /// Attention on several threads: each thread's share takes this much longer for
    /// every other thread working with it (0.2 = 20%): they share the caches and the
    /// memory the keys and values come from.
    pub attn_thread_cost: f64,
    /// Instructions at `ipc_float` per rotary-position operation (sine, cosine, rotation).
    pub rope_cost: f64,
    /// Instructions at `ipc_float` per element-wise operation of the RMS norms and residual
    /// additions (and of a model's query/key norms), which run on one thread.
    pub norm_cost: f64,
    /// Instructions at `ipc_float` per value of SwiGLU (an exponential and three operations).
    pub silu_cost: f64,
    /// Extra computing a core's second hardware thread adds (0.2 = 20%).
    pub smt_gain: f64,
    /// How much longer the one-thread phases (embedding, norms, rotary positions) take when
    /// the threads use the cores' second hardware threads: the pool's waiting workers share
    /// the core with the thread doing that work (0.5 = 50%).
    pub smt_serial_cost: f64,
    /// Each core computes this much slower for every other core in use (0.05 = 5%): the clock
    /// with several cores busy is lower than one core's boost, and they share caches.
    pub core_cost: f64,
    /// `core_cost` for the matrix phases of a batched pass (a prompt's four-input kernels, which
    /// compute without waiting on memory; the cores then lose less to each other than in
    /// one-input passes, whose `core_cost` also holds their sharing of the memory bandwidth).
    pub batched_core_cost: f64,
    /// Instructions at `ipc_float` per matrix input value that a batched pass packs into tiles of
    /// four quantized inputs (`Q8Batch`) on the calling thread before each matrix call, while
    /// the other threads wait.
    pub tile_pack_cost: f64,
    /// Memory bandwidth all threads reach together (GB/s, 1e9 bytes).
    pub mem_gbs: f64,
    /// The memory's specified peak bandwidth (GB/s): an upper bound for `mem_gbs`.
    pub peak_gbs: f64,
    /// Memory bandwidth one hardware thread reaches alone (GB/s).
    pub core_gbs: f64,
    /// Handing work to the threads and waiting for the last one, per parallel
    /// region (microseconds; not counted on one thread).
    pub sync_us: f64,
    /// A parallel region's start, shared by its threads (microseconds of the region's wall time
    /// on one thread's share: `split_us / threads` per region, not counted on one thread). On the
    /// M3 a streamed matrix region of 0.3-2 MiB takes about 2 us more on 2 threads and 1 us on 4
    /// than its bytes at full bandwidth (regionbench, 2026-12-02); large regions do not show it.
    pub split_us: f64,
    /// The cache layout the prediction is for, not a property of the device: bytes after each
    /// position's slot (airtd's pad, `PagedKvPool::set_row_pad`); 0 for the engine's own layer
    /// cache. Every preset has 0; airtd sets it from its pool, calibrate from a line's `pad=N`.
    pub kv_row_pad: usize,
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
            batched: [0.505, 0.445, 0.585],
            attn_mac_cost: 0.0,
            attn_pos_cost: 0.0,
            attn_cache_cost: 0.0,
            attn_cache_pos_cost: 0.0,
            attn_cache_pos_cost_unaliased: 0.0,
            attn_pos_cost_unaliased: 0.0,
            attn_kv_cost: 10.286,
            attn_mac_floor: 2.28,
            attn_thread_cost: 0.035,
            rope_cost: 7.37,
            norm_cost: 2.20,
            silu_cost: 26.33,
            smt_gain: 0.0,
            smt_serial_cost: 0.0,
            core_cost: 0.073,
            batched_core_cost: 0.035,
            tile_pack_cost: 24.0,
            mem_gbs: 65.0,
            peak_gbs: 100.0,
            core_gbs: 61.2,
            sync_us: 0.0,
            split_us: 4.0,
            kv_row_pad: 0,
            source: "ipc_matrix from SmolLM2 Q8_0 neon on one thread (27 G instructions/s, 1 per multiply-add counted \
                     by kwemu); mac_cost, memory and sync fitted to the 6 dotprod runs of 2026-11-29 and Llama's \
                     phase times; batched, attention and rotary fitted, the rest held, to 54 runs at 16-601 \
                     positions on 1, 2 and 4 threads and their phase times (calibration/sweep.py, 2026-12-01, \
                     quiet); norms, SwiGLU, rotary and core_cost fitted to the prompt and generation phase times \
                     (2026-12-01 evening); attention refitted for the layer-major cache as one cost per key or value \
                     number read (attn_kv_cost) and the thread term, to the attention per 32-token window of \
                     448-token generations on 4 threads and two 509-position runs (2026-12-02, loud: the best of 2-4 \
                     rounds), then both refitted to the quiet-gated longrun.py runs of 2026-12-02 (layer-major, 4 \
                     threads for all three models, 2 threads for Llama; 21 of them): attention per window within \
                     about 6% (Qwen3's 493-position runs +11-15%), those runs' generation within 5.6%; mem_gbs (61.8 -> 64.0) and a start cost per parallel \
                     region shared by its threads (split_us 4, from regionbench on 1, 2 and 4 threads with \
                     the weights streamed, 2026-12-02) for SmolLM2's small matrices on 2 threads: generation \
                     within 5% for 39 of 41 runs, 9.9% at worst (one thread, 2026-12-01); mem_gbs 65.0 \
                     chosen against rested airtd chats of all three models on 2 and 4 threads (2026-12-03): \
                     within 2.1% of the best rested chat each; prompts (2026-12-05, warm prompt passes of 42-509 \
                     tokens on 1, 2 and 4 threads, quiet): attention bound by its multiply-adds in a batch \
                     (attn_mac_floor, from the attention phase), batched_core_cost, tile_pack_cost and the Q8_0 and Q4/Q5 \
                     batched factors fitted to the prompt totals, generation unchanged",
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
            batched: [0.352, 0.496, 0.570],
            attn_mac_cost: 1.797,
            attn_pos_cost: 230.5,
            attn_cache_cost: 0.0,
            attn_cache_pos_cost: 21.04,
            attn_cache_pos_cost_unaliased: 14.09,
            attn_pos_cost_unaliased: 288.7,
            attn_kv_cost: 0.0,
            attn_mac_floor: 0.0,
            attn_thread_cost: 0.0,
            rope_cost: 13.53,
            norm_cost: 2.01,
            silu_cost: 50.33,
            smt_gain: 0.123,
            smt_serial_cost: 0.335,
            core_cost: 0.0,
            batched_core_cost: 0.043,
            tile_pack_cost: 19.9,
            mem_gbs: 21.0,
            peak_gbs: 34.1,
            core_gbs: 20.5,
            sync_us: 5.8,
            split_us: 0.0,
            kv_row_pad: 0,
            source: "mac_cost, memory, sync and smt_gain fitted to the 9 avx2 runs and 45 phase times of 2026-11-29 \
                     (after the subnormal-scale fix; mac_cost in instructions at the assumed ipc_matrix 3); batched, \
                     attention and rotary fitted, the rest held, to 54 runs at 16-601 positions on 1, 2 and 4 threads \
                     and their phase times (truth.sh on the MacBook Pro, 2026-12-01): generation within 5% for 56 of \
                     63 runs, 8.9% at worst; airtd chats of 96 tokens within 3.8%; norms, SwiGLU, rotary and \
                     smt_serial_cost fitted to the phase times; batched (and core_cost, which fits to 0) fitted to \
                     36 prompts without the first-pass page faults (truth2.sh, 2026-12-01): within 5% for 24, 11% at \
                     worst; airtd prompts of 19-232 tokens on 1, 2 and 4 threads within 5% for 25 of 36; attention \
                     refitted with its cache term per position read, adding 3 warm 448-token generations and \
                     their phase times (truth4, 2026-12-01); attention refitted with its cache term per key/value head \
                     and position read, adding its time per 32-token window of 448-token generations (truth5, \
                     2026-12-01); attention refitted (same form) to the layer-major cache's windows of 448-token \
                     generations on 1, 2 and 4 threads (truth7, 2026-12-02): generation within 5% for 38 of 41 runs, \
                     7.2% at worst; airtd chats of 96 and 448 tokens within 3.2%; prompts with airtd's padded cache \
                     (truth11, 2026-12-05, warm prompts of 41-508 tokens on 1, 2 and 4 threads): batched, \
                     batched_core_cost and tile_pack_cost fitted, within 5% for 16 of 18 (was 13), generation unchanged; \
                     attention per position and its cache cost for rows spread over the cache sets (the padded \
                     cache) fitted apart to truth11's and truth10's padded windows, the rest held",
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
            batched: [0.576, 0.458, 0.585],
            attn_mac_cost: 0.0,
            attn_pos_cost: 0.0,
            attn_cache_cost: 0.0,
            attn_cache_pos_cost: 0.0,
            attn_cache_pos_cost_unaliased: 0.0,
            attn_pos_cost_unaliased: 0.0,
            attn_kv_cost: 10.286,
            attn_mac_floor: 0.0,
            attn_thread_cost: 0.0,
            rope_cost: 7.37,
            norm_cost: 2.1,
            silu_cost: 26.33,
            smt_gain: 0.0,
            smt_serial_cost: 0.0,
            core_cost: 0.0,
            batched_core_cost: 0.0,
            tile_pack_cost: 0.0,
            mem_gbs: 10.0,
            peak_gbs: 17.1,
            core_gbs: 6.0,
            sync_us: 5.0,
            split_us: 0.0,
            kv_row_pad: 0,
            source: "the dotprod kernel's costs, rotary and SwiGLU fitted on the M3, attention as on the M3 with the layer-major \
                     cache (one cost per key or value number read, no growth per MB of cache; a small last-level \
                     cache may still need one, as the i7 does), norms between the M3 and the i7 (2.2 and 2.0); no \
                     core_cost (unknown); no thread term (private L2 per core, as on the i7), all guesses; the rest estimated from the specification (A76: 4-wide, \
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
            batched: [0.576, 0.458, 0.585],
            attn_mac_cost: 0.0,
            attn_pos_cost: 0.0,
            attn_cache_cost: 0.0,
            attn_cache_pos_cost: 0.0,
            attn_cache_pos_cost_unaliased: 0.0,
            attn_pos_cost_unaliased: 0.0,
            attn_kv_cost: 10.286,
            attn_mac_floor: 0.0,
            attn_thread_cost: 0.0,
            rope_cost: 7.37,
            norm_cost: 2.1,
            silu_cost: 26.33,
            smt_gain: 0.0,
            smt_serial_cost: 0.0,
            core_cost: 0.0,
            batched_core_cost: 0.0,
            tile_pack_cost: 0.0,
            mem_gbs: 45.0,
            peak_gbs: 68.0,
            core_gbs: 12.0,
            sync_us: 6.0,
            split_us: 0.0,
            kv_row_pad: 0,
            source: "the dotprod kernel's costs, rotary and SwiGLU fitted on the M3, attention as on the M3 with the layer-major \
                     cache (one cost per key or value number read, no growth per MB of cache; a small last-level \
                     cache may still need one, as the i7 does), norms between the M3 and the i7 (2.2 and 2.0); no \
                     core_cost (unknown); no thread term (private L2 per core, as on the i7), all guesses; the rest estimated from the specification (A78: 4-wide, \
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
/// (`COST-MODEL.md`); dotprod, i8mm, avx2 and float are rough ratios to neon. Used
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
        // SMMLA for batches, every format. Estimates: dotprod's cost divided by the
        // ratio of one-thread kbench GMAC/s with 16 inputs, i8mm against dotprod, on
        // the M3 (Q8_0 2026-12-14: 115-119 against 73-77; the others 2026-12-15,
        // not on a quiet machine). One input runs SDOT code as dotprod does.
        Kernel::I8mm if batched => {
            neon * 0.6
                / match dtype {
                    DType::Q8_0 => 1.55,
                    DType::Q4K => 1.19,
                    DType::Q5K => 1.33,
                    DType::Q6K => 1.47,
                    DType::Q4_0 | DType::Q4_1 => 1.39,
                    DType::Q5_0 | DType::Q5_1 => 1.5,
                    DType::F32 | DType::F16 => 1.0,
                }
        }
        Kernel::I8mm => neon * 0.6,
        // Q8_0 now adds up each block's lanes to one integer (exact, as scalar)
        // a few rows at a time; an estimate, not measured on the i7 since.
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
            self.batched = [DType::Q8_0, DType::Q4K, DType::Q6K].map(|d| insns_per_mac(kernel, d, true) / insns_per_mac(kernel, d, false));
        }
        self
    }

    /// Instructions per multiply-add of a `dtype` matrix on the device's kernel.
    pub fn mac_cost_of(&self, dtype: DType, batched: bool) -> f64 {
        let g = format_group(dtype);
        let c = self.mac_cost[g];
        if batched {
            c * self.batched[g]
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
    // The engine's batched kernels (`Q8Batch`) take the inputs in tiles of four, a last tile of
    // two or three costing as much as a full one, and leave a last single input to the
    // one-input kernel.
    let batched = n > 1;

    // Instructions: the matrix products by format, the rest by kind.
    let mut add_mat = |phase: usize, m: &Mat, inputs: usize| {
        let (lanes, singles) = if inputs > 1 {
            let tiled = if inputs % 4 == 1 { inputs - 1 } else { inputs };
            (4 * tiled.div_ceil(4), inputs - tiled)
        } else {
            (0, inputs)
        };
        out[phase].instructions += (m.rows * m.cols) as f64 * (lanes as f64 * dev.mac_cost_of(m.dtype, true) + singles as f64 * dev.mac_cost_of(m.dtype, false));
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
    // Attention: its multiply-adds, and each query head's cached positions.
    let attended = (n * pos + n * (n + 1) / 2) as f64;
    let head_positions = (model.layers.len() * model.cfg.n_head) as f64 * attended;
    let cache_mb = (model.kv_bytes_per_token() * (pos + n)) as f64 / 1e6;
    let macs = w[work::ATTENTION].macs as f64;
    let pass_kv_positions = (model.layers.len() * model.cfg.n_kv_head * (pos + n)) as f64;
    // The positions' rows fall at 4096 / gcd(stride, 4096) different places modulo 4 KiB (the span of the L1's sets): one for
    // a stride that is a multiple of 4 KiB, 8 for SmolLM2's 1536 bytes, 32 for a slot padded by 128. Fewer than 16 leaves a
    // head's rows on a few sets (aliased).
    let stride = model.kv.slot_bytes() + dev.kv_row_pad;
    let mut g = (stride, 4096usize);
    while g.1 != 0 {
        g = (g.1, g.0 % g.1);
    }
    let aliased = stride > 0 && 4096 / g.0 < 16;
    let (cache_pos_cost, pos_cost) = if aliased { (dev.attn_cache_pos_cost, dev.attn_pos_cost) } else { (dev.attn_cache_pos_cost_unaliased, dev.attn_pos_cost_unaliased) };
    // Keys and values read, once per key/value head: 2 x head_dim numbers per head and position attended,
    // and with `attn_mac_floor` once per pass (the batch's later tokens find them in the caches).
    let kv_per_position = (model.layers.len() * model.cfg.n_kv_head * 2 * model.cfg.head_dim) as f64;
    let kv_values = kv_per_position * if dev.attn_mac_floor > 0.0 { (pos + n) as f64 } else { attended };
    let attn = macs * dev.attn_mac_cost
        + (macs / n as f64 * dev.attn_cache_cost + pass_kv_positions * cache_pos_cost) * cache_mb
        + head_positions * pos_cost
        + kv_values * dev.attn_kv_cost;
    // Bound by its multiply-adds, attention does not share out reads among the threads (`attn_thread_cost`).
    let attn_mac_bound = macs * dev.attn_mac_floor > attn;
    out[work::ATTENTION].instructions += attn.max(macs * dev.attn_mac_floor);
    // The rotary phase also holds a model's query/key norms (3 operations per value, `work::pass_work`): norms' cost.
    let qk_norm_ops: f64 = model.layers.iter().filter(|l| l.q_norm.is_some()).map(|_| (3 * n * (model.cfg.n_head + model.cfg.n_kv_head) * model.cfg.head_dim) as f64).sum();
    let rope_ops = w[work::ROPE_CACHE].other as f64 - qk_norm_ops;
    out[work::ROPE_CACHE].instructions += rope_ops * dev.rope_cost + qk_norm_ops * dev.norm_cost;
    // Norms and residuals at the norms' cost; SwiGLU's values (4 operations each in `Work::other`) at its own.
    let silu_values = (model.layers.len() * n * model.cfg.n_ff) as f64;
    out[work::NORMS].instructions += (w[work::NORMS].other as f64 - 4.0 * silu_values) * dev.norm_cost + silu_values * dev.silu_cost;
    out[work::LOGITS].instructions += w[work::LOGITS].other as f64 * dev.norm_cost;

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
        let matrix = matches!(p, work::QKV | work::ATTN_OUT | work::FFN_GATE_UP | work::FFN_DOWN | work::LOGITS);
        let core_cost = if matrix && batched { dev.batched_core_cost } else { dev.core_cost };
        c.compute_s = c.instructions / (ipc * hz * dev.compute_parallel(tp)) * (1.0 + core_cost * (tp.min(dev.cores) - 1) as f64);
        if tp == 1 && threads > dev.cores {
            c.compute_s *= 1.0 + dev.smt_serial_cost;
        }
        // Attention is shared out as one job per (token, query head), all about
        // the same size: the threads finish with the busiest one.
        if p == work::ATTENTION && tp > 1 {
            let jobs = n * model.cfg.n_head;
            let thread_cost = if attn_mac_bound { 0.0 } else { dev.attn_thread_cost };
            c.compute_s *= (jobs.div_ceil(tp) * tp) as f64 / jobs as f64 * (1.0 + thread_cost * (tp - 1) as f64);
        }
        c.memory_s = c.bytes / dev.bandwidth(tp);
        c.sync_s = if threads > 1 { regions(p) * (dev.sync_us + dev.split_us / tp as f64) * 1e-6 } else { 0.0 };
        // A batched pass packs each matrix call's inputs on the calling thread first.
        if batched {
            let cols = match p {
                work::QKV | work::FFN_GATE_UP => model.cfg.n_embd,
                work::ATTN_OUT => model.cfg.n_head * model.cfg.head_dim,
                work::FFN_DOWN => model.cfg.n_ff,
                _ => 0,
            };
            c.sync_s += layers * (n * cols) as f64 * dev.tile_pack_cost / (dev.ipc_float * hz);
        }
    }
    out
}

/// Seconds of one pass (`predict`, summed over phases).
pub fn pass_seconds(model: &Model, dev: &Device, threads: usize, pos: usize, n: usize, want: Logits) -> f64 {
    predict(model, dev, threads, pos, n, want).iter().map(PhaseCost::seconds).sum()
}

/// The predicted seconds of `Engine::forward_multi` with steps of `(pos, tokens, want)`: one
/// step is `pass_seconds`. With several, every phase but attention and the scores is that of one
/// pass of all their tokens (the weights are read once for them all; a phase's cost does not
/// depend on the positions), attention is each step's own (as alone: over its own cache), and
/// the scores are those of a pass of as many tokens as rows wanted.
pub fn multi_pass_seconds(model: &Model, dev: &Device, threads: usize, steps: &[(usize, usize, Logits)]) -> f64 {
    let steps: Vec<(usize, usize, Logits)> = steps.iter().copied().filter(|s| s.1 > 0).collect();
    match steps[..] {
        [] => 0.0,
        [(pos, n, want)] => pass_seconds(model, dev, threads, pos, n, want),
        _ => {
            let n: usize = steps.iter().map(|s| s.1).sum();
            let rows: usize = steps.iter().map(|&(_, n, want)| want.rows(n)).sum();
            let shared = predict(model, dev, threads, 0, n, Logits::None);
            let mut secs: f64 = shared.iter().enumerate().filter(|&(p, _)| p != work::ATTENTION).map(|(_, c)| c.seconds()).sum();
            secs += steps.iter().map(|&(pos, n, _)| predict(model, dev, threads, pos, n, Logits::None)[work::ATTENTION].seconds()).sum::<f64>();
            if rows > 0 {
                secs += predict(model, dev, threads, 0, rows, Logits::All)[work::LOGITS].seconds();
            }
            secs
        }
    }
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
            assert!(d.mac_cost.iter().all(|&c| c > 0.0) && d.batched.iter().all(|&b| b > 0.0), "{}", d.name);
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
