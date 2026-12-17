//! Run a GGUF model on the CPU engine without the daemon; for checking it
//! against a reference such as llama.cpp.
//!
//!   cargo run --release --no-default-features -p airt-engine --example infer -- MODEL.gguf "prompt" [max_tokens]
//!
//! The prompt is used as written (markers such as `<|im_start|>` are parsed),
//! generation is greedy, and the token ids are printed so that they can be
//! compared one by one. `--tokenize` prints only the prompt's ids.
//! `--batch=N` reads the prompt N tokens at a time (default 16).
//! `--draft=N` drafts up to N tokens from the context per step and checks them
//! in one batched pass (the text is the same as without).
//! `--threads=N` sets the engine's threads (default `AIRT_THREADS`, or every
//! CPU), `--write-threads=N` those of passes of one token (default the same
//! as `--threads`, or without either the performance cores). `--profile` times
//! each phase of the forward pass and prints where the time went, for the
//! prompt and for generation apart. `--warm` runs one pass of
//! the whole prompt before the timed one, on a cache of its own, so the timed
//! prompt does not include the first touch of the mapped weights (page faults).
//! `--window=N` (with `--profile`): every N generated tokens, one line
//! `window FIRST_POS LAST_POS SECONDS_SINCE_START MS_PER_TOKEN PHASE=MS_PER_TOKEN...`
//! for those tokens alone. `--fixed-pos`: run every generated token at the
//! position right after the prompt, overwriting that one cache slot, so the
//! context stays the same however long it runs (the text is meaningless; for
//! timing elapsed time apart from position).
//! `--kv-layout=layer|token` (for timing the cache layout): `layer` (the default) is the
//! library's `VecKv`, each layer's positions together; `token` is the order before it, each
//! position's slots of every layer together (one layer's positions `n_layer x slot` apart);
//! `blocks` is airtd's store: blocks of `--kv-block=N` positions (default 16), each its own
//! buffer, layer-major inside a block, the block's bytes starting at (block number mod 32) x
//! 128 bytes into its buffer (`--kv-colour=0` turns that off; `--kv-arena` puts every block in
//! one buffer, one after another, instead of a buffer each; `--kv-arena=layer` gives each layer
//! its own buffer and puts block b's run of that layer at b x block x slot in it, so a layer's
//! positions are contiguous across blocks as in `layer`; `--kv-arena=layer-shuffled` does the
//! same with the blocks in a fixed scrambled order, at most 64 blocks; `--kv-arena=superN` is
//! airtd's pool: a buffer per superblock of N blocks (16 if N is left out), layer-major inside it).
//! `padded` is a buffer per layer starting on a 4 KiB boundary, with `--kv-pad=N` bytes added to
//! the stride between positions, `--kv-offset=N` bytes before position 0, `--kv-gap=N` bytes more
//! after every `--kv-gap-run=R` positions (default 16), room for `--kv-max=N` positions (1024).
//! With `--profile`, the addresses of a few slots (mod 4 KiB and 64 KiB) are printed.

use airt_engine::infer::{Engine, KvStore, Logits, PhaseTimes, Sampler, Slots, VecKv, PHASE_NAMES};
use airt_engine::work::{counter_freq, Work};
use airt_engine::model::Model;
use airt_engine::tokenizer::Tokenizer;
use std::time::Instant;

/// One line per phase: time, the work counted from the model's shape, and the
/// arm64 counter's ticks where the counter does not keep time at its stated
/// frequency (kwemu and unkernel make it count retired instructions), as
/// instructions, with instructions per multiply-add.
fn print_profile(label: &str, t: &PhaseTimes, wall: f64) {
    let n = t.tokens.max(1) as f64;
    let timed = t.total().as_secs_f64();
    eprintln!("\n{label}: {} tokens, {:.1} ms/token ({:.2} tok/s), phases cover {:.1}% of the wall time", t.tokens, wall * 1e3 / n, n / wall.max(1e-12), 100.0 * timed / wall.max(1e-12));
    let ticks = t.total_ticks();
    let freq = counter_freq().unwrap_or(0) as f64;
    let rate = ticks as f64 / timed.max(1e-12);
    let insns = ticks > 0 && freq > 0.0 && (rate / freq - 1.0).abs() > 0.2;
    let tick_head = if insns { "M insns" } else { "" };
    eprintln!("  {:<28} {:>9} {:>6} {:>9} {:>11} {:>11} {:>9} {:>9} {:>9}", "phase", "ms/token", "%", "MMAC", "weights MiB", "cache KiB", "M other", tick_head, if insns { "insn/MAC" } else { "" });
    let row = |name: &str, d: f64, w: &Work, k: u64| {
        let per = |x: u64| x as f64 / n;
        let k_col = if insns { format!("{:>9.2}", per(k) / 1e6) } else { String::new() };
        let ipm = if insns && w.macs > 0 { format!("{:>9.2}", k as f64 / w.macs as f64) } else { String::new() };
        eprintln!(
            "  {name:<28} {:>9.3} {:>5.1}% {:>9.2} {:>11.2} {:>11.1} {:>9.3} {k_col} {ipm}",
            d * 1e3 / n, 100.0 * d / timed.max(1e-12), per(w.macs) / 1e6, per(w.weight_bytes) / 1048576.0, per(w.kv_read + w.kv_write) / 1024.0, per(w.other) / 1e6
        );
    };
    for (i, name) in PHASE_NAMES.iter().enumerate() {
        let d = t.time[i].as_secs_f64();
        if d > 0.0 || t.work[i] != Work::default() {
            row(name, d, &t.work[i], t.ticks[i]);
        }
    }
    let w = t.total_work();
    row("total", timed, &w, ticks);
    let bytes = (w.weight_bytes + w.kv_read + w.kv_write) as f64;
    eprintln!(
        "  per token: {:.1} M multiply-adds, {:.2} MiB read or written, {:.2} multiply-adds per byte; {:.2} GB/s and {:.2} GMAC/s achieved",
        w.macs as f64 / n / 1e6, bytes / n / 1048576.0, w.macs as f64 / bytes.max(1.0), bytes / timed.max(1e-12) / 1e9, w.macs as f64 / timed.max(1e-12) / 1e9
    );
    if insns {
        eprintln!("  counter: retired instructions (stated {:.0} MHz, ran {:.0} M/s): {:.1} M instructions/token", freq / 1e6, rate / 1e6, ticks as f64 / n / 1e6);
    }
}

/// The cache in position-major order (`--kv-layout=token`, the library's order before it went
/// layer-major), for timing only.
struct TokenKv {
    n_layer: usize,
    slot_bytes: usize,
    data: Vec<u8>,
}

impl TokenKv {
    fn range(&self, layer: usize, pos: usize) -> std::ops::Range<usize> {
        let start = (pos * self.n_layer + layer) * self.slot_bytes;
        start..start + self.slot_bytes
    }
}

impl KvStore for TokenKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        &self.data[self.range(layer, pos)]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let r = self.range(layer, pos);
        if self.data.len() < r.end {
            self.data.resize(r.end, 0);
        }
        &mut self.data[r]
    }
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let (start, stride) = (self.range(layer, pos).start, self.n_layer * self.slot_bytes);
        let count = max.max(1);
        Slots { bytes: &self.data[start..start + (count - 1) * stride + self.slot_bytes], stride, count }
    }
}

/// airtd's cache store (`--kv-layout=blocks`), for timing only: blocks of `block` positions,
/// layer-major inside a block, each block's bytes at a coloured offset in its own buffer
/// (or in one arena).
struct BlocksKv {
    n_layer: usize,
    slot_bytes: usize,
    block: usize,
    colour: bool,
    arena: Arena,
    /// One buffer per block, one arena holding them all (`buffers[0]`), or one per layer.
    buffers: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Arena {
    /// A buffer per block.
    None,
    /// All blocks in one buffer, one after another.
    One,
    /// A buffer per layer; block b's run at b (or at a scrambled place) in it.
    Layer { shuffled: bool },
    /// airtd's pool: a buffer per superblock of `run` blocks, layer-major inside it (layer l's
    /// runs for the superblock's blocks one after another, then the next layer's).
    Super { run: usize },
}

/// `--kv-arena=layer-shuffled`: how many blocks a layer's buffer holds, and where block b goes.
const SHUFFLE_BLOCKS: usize = 64;
fn shuffled(b: usize) -> usize {
    assert!(b < SHUFFLE_BLOCKS, "--kv-arena=layer-shuffled holds {SHUFFLE_BLOCKS} blocks");
    (b * 37 + 11) % SHUFFLE_BLOCKS
}

impl BlocksKv {
    fn block_bytes(&self) -> usize {
        self.block * self.n_layer * self.slot_bytes
    }
    fn run_bytes(&self) -> usize {
        self.block * self.slot_bytes
    }
    fn offset(&self, b: usize) -> usize {
        let colour = if self.colour { (b % 32) * 128 } else { 0 };
        match self.arena {
            Arena::One => b * (self.block_bytes() + if self.colour { 4096 } else { 0 }) + colour,
            Arena::None => colour,
            Arena::Layer { .. } => 0,
            Arena::Super { run } => if self.colour { ((b / run) % 32) * 128 } else { 0 },
        }
    }
    /// The buffer and the byte offset of a slot.
    fn place(&self, layer: usize, pos: usize) -> (usize, usize) {
        let (b, i) = (pos / self.block, pos % self.block);
        match self.arena {
            Arena::One => (0, self.offset(b) + (layer * self.block + i) * self.slot_bytes),
            Arena::None => (b, self.offset(b) + (layer * self.block + i) * self.slot_bytes),
            Arena::Layer { shuffled: s } => (layer, (if s { shuffled(b) } else { b }) * self.run_bytes() + i * self.slot_bytes),
            Arena::Super { run } => (b / run, self.offset(b) + (layer * run + b % run) * self.run_bytes() + i * self.slot_bytes),
        }
    }
}

impl KvStore for BlocksKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        let (b, start) = self.place(layer, pos);
        &self.buffers[b][start..start + self.slot_bytes]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        let b = pos / self.block;
        match self.arena {
            Arena::One => {
                let need = self.offset(b) + self.block_bytes();
                if self.buffers.is_empty() {
                    self.buffers.push(Vec::new());
                }
                if self.buffers[0].len() < need {
                    self.buffers[0].resize(need, 0);
                }
            }
            Arena::None => {
                while self.buffers.len() <= b {
                    let k = self.buffers.len();
                    self.buffers.push(vec![0u8; self.offset(k) + self.block_bytes()]);
                }
            }
            Arena::Super { run } => {
                while self.buffers.len() <= b / run {
                    let first = self.buffers.len() * run;
                    self.buffers.push(vec![0u8; self.offset(first) + run * self.block_bytes()]);
                }
            }
            Arena::Layer { shuffled: s } => {
                if self.buffers.is_empty() {
                    let size = if s { SHUFFLE_BLOCKS * self.run_bytes() } else { 0 };
                    self.buffers = (0..self.n_layer).map(|_| vec![0u8; size]).collect();
                }
                if !s {
                    let need = (b + 1) * self.run_bytes();
                    for buf in &mut self.buffers {
                        if buf.len() < need {
                            buf.resize(need, 0);
                        }
                    }
                }
            }
        }
        let (i, start) = self.place(layer, pos);
        &mut self.buffers[i][start..start + self.slot_bytes]
    }
    /// The rest of the position's block (a layer's slots of a block are together).
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let (b, start) = self.place(layer, pos);
        let count = (self.block - pos % self.block).min(max).max(1);
        Slots { bytes: &self.buffers[b][start..start + count * self.slot_bytes], stride: self.slot_bytes, count }
    }
}

/// `--kv-layout=padded` (for timing only): a buffer per layer, allocated once and its start put
/// on a 4 KiB boundary, position p's slot at `offset + p x (slot + pad) + (p / gap_run) x gap`.
/// With every option 0 it is `layer` with a known alignment; `--kv-pad` changes the stride
/// between positions, `--kv-offset` where position 0 starts past the boundary, and `--kv-gap`
/// with `--kv-gap-run` shifts each run of positions by a further `gap` bytes (airtd's block
/// colouring, (block mod 32) x 128, inside one contiguous buffer when gap is 128 and the run 16).
struct PaddedKv {
    slot_bytes: usize,
    stride: usize,
    offset: usize,
    gap: usize,
    gap_run: usize,
    max_pos: usize,
    /// Per layer: the buffer and where its 4 KiB-aligned start is in it.
    layers: Vec<(Vec<u8>, usize)>,
}

impl PaddedKv {
    /// Without a gap this is one multiply-add, as `VecKv` (an integer division per slot
    /// costs the i7 about 1 ms/token of Qwen3's attention: truth9's E1 against E2).
    #[inline]
    fn at(&self, pos: usize) -> usize {
        let gap = if self.gap == 0 { 0 } else if self.gap_run.is_power_of_two() { (pos >> self.gap_run.trailing_zeros()) * self.gap } else { pos / self.gap_run * self.gap };
        self.offset + pos * self.stride + gap
    }
}

impl KvStore for PaddedKv {
    fn slot(&self, layer: usize, pos: usize) -> &[u8] {
        let (buf, base) = &self.layers[layer];
        let start = base + self.at(pos);
        &buf[start..start + self.slot_bytes]
    }
    fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
        assert!(pos < self.max_pos, "--kv-layout=padded holds {} positions (--kv-max=N)", self.max_pos);
        let start = self.at(pos);
        let (buf, base) = &mut self.layers[layer];
        if buf.is_empty() {
            // Zeroed and untouched until written (calloc), so the reserve costs no memory.
            *buf = vec![0u8; 4096 + self.offset + self.max_pos * self.stride + self.max_pos / self.gap_run * self.gap];
            *base = (4096 - buf.as_ptr() as usize % 4096) % 4096;
        }
        let start = *base + start;
        &mut buf[start..start + self.slot_bytes]
    }
    /// Up to the next gap.
    fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
        let (buf, base) = &self.layers[layer];
        let start = base + self.at(pos);
        let count = if self.gap == 0 { max } else { (self.gap_run - pos % self.gap_run).min(max) }.max(1);
        Slots { bytes: &buf[start..start + (count - 1) * self.stride + self.slot_bytes], stride: self.stride, count }
    }
}

/// Where the cache's slots are: for layers 0 and 1, the address of a few positions modulo
/// 4 KiB and 64 KiB and the step from the position before, so that a log shows the layout used.
fn print_addresses(kv: &dyn KvStore, n_layer: usize, n_pos: usize) {
    let picks = [0usize, 1, 2, 3, 15, 16, 17, 31, 32, 255, 256, 257];
    for l in 0..n_layer.min(2) {
        let mut parts = Vec::new();
        for &p in picks.iter().filter(|&&p| p < n_pos) {
            let a = kv.slot(l, p).as_ptr() as usize;
            let step = if p > 0 { a as isize - kv.slot(l, p - 1).as_ptr() as isize } else { 0 };
            parts.push(format!("p{p}:{:#x}/{:#x}{}", a % 4096, a % 65536, if p > 0 { format!("(+{step})") } else { String::new() }));
        }
        eprintln!("cache addresses layer {l} (address mod 4 KiB / mod 64 KiB, (step from the position before)): {}", parts.join(" "));
    }
    if n_layer > 1 && n_pos > 0 {
        let d = kv.slot(1, 0).as_ptr() as isize - kv.slot(0, 0).as_ptr() as isize;
        eprintln!("cache addresses: layer 1 position 0 is {d} bytes from layer 0 position 0");
    }
}

fn new_store(model: &Model, kind: &str, flags: &[String]) -> Box<dyn KvStore> {
    let flag = |name: &str| flags.iter().find_map(|a| a.strip_prefix(name));
    let num = |name: &str, default: usize| {
        flag(name).map_or(default, |v| v.parse().unwrap_or_else(|_| {
            eprintln!("{name} takes a number");
            std::process::exit(2)
        }))
    };
    match kind {
        "padded" => Box::new(PaddedKv {
            slot_bytes: model.kv.slot_bytes(),
            stride: model.kv.slot_bytes() + num("--kv-pad=", 0),
            offset: num("--kv-offset=", 0),
            gap: num("--kv-gap=", 0),
            gap_run: num("--kv-gap-run=", 16).max(1),
            max_pos: num("--kv-max=", 1024),
            layers: (0..model.cfg.n_layer).map(|_| (Vec::new(), 0)).collect(),
        }),
        "blocks" => Box::new(BlocksKv {
            n_layer: model.cfg.n_layer,
            slot_bytes: model.kv.slot_bytes(),
            block: flag("--kv-block=").map_or(16, |v| v.parse().expect("--kv-block takes a number")),
            colour: flag("--kv-colour=") != Some("0"),
            arena: match (flags.iter().any(|a| a == "--kv-arena"), flag("--kv-arena=")) {
                (true, _) => Arena::One,
                (_, Some("layer")) => Arena::Layer { shuffled: false },
                (_, Some("layer-shuffled")) => Arena::Layer { shuffled: true },
                (_, Some(v)) if v.starts_with("super") => Arena::Super { run: v[5..].parse().unwrap_or(16) },
                (_, Some(other)) => {
                    eprintln!("--kv-arena= takes layer or layer-shuffled, not {other}");
                    std::process::exit(2)
                }
                (false, None) => Arena::None,
            },
            buffers: Vec::new(),
        }),
        "layer" => Box::new(VecKv::new(model)),
        "token" => Box::new(TokenKv { n_layer: model.cfg.n_layer, slot_bytes: model.kv.slot_bytes(), data: Vec::new() }),
        other => {
            eprintln!("--kv-layout takes layer, token, blocks or padded, not {other}");
            std::process::exit(2)
        }
    }
}

fn main() {
    // First: a copy of this binary started as the i8mm probe answers and exits here.
    airt_engine::probe_main_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tokenize_only = args.iter().any(|a| a == "--tokenize");
    let profile = args.iter().any(|a| a == "--profile");
    let warm = args.iter().any(|a| a == "--warm");
    let flags: Vec<String> = args.iter().filter(|a| a.starts_with("--")).cloned().collect();
    let flag = |name: &str| flags.iter().find_map(|a| a.strip_prefix(name));
    let args: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (Some(path), Some(prompt)) = (args.first(), args.get(1)) else {
        eprintln!("usage: infer MODEL.gguf \"prompt\" [max_tokens] [--tokenize]");
        std::process::exit(2);
    };
    let max_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);

    let t0 = Instant::now();
    let model = Model::open(path).unwrap_or_else(|e| {
        eprintln!("cannot load {path}: {e}");
        std::process::exit(1);
    });
    let tok = Tokenizer::from_gguf(&model.header).unwrap_or_else(|e| {
        eprintln!("cannot read the tokenizer: {e}");
        std::process::exit(1);
    });
    let c = &model.cfg;
    eprintln!(
        "model: {} ({}), kernel {}, cache {}, {} layers, width {}, {} heads ({} key/value), vocabulary {}, {} MiB, cache {} KiB/token, loaded in {:.0} ms",
        c.name, c.arch, model.kernel().describe(), model.kv.format, c.n_layer, c.n_embd, c.n_head, c.n_kv_head, c.n_vocab,
        model.file_bytes() >> 20, model.kv_bytes_per_token() >> 10, t0.elapsed().as_secs_f64() * 1e3
    );

    let ids = tok.encode(prompt, true);
    println!("prompt_tokens: {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    if tokenize_only {
        return;
    }

    let number = |name: &str| {
        flag(name).map(|n| {
            n.parse::<usize>().unwrap_or_else(|_| {
                eprintln!("{name} takes a number");
                std::process::exit(2)
            })
        })
    };
    let mut engine = match (number("--threads="), number("--write-threads=")) {
        (Some(n), w) => Engine::with_thread_counts(&model, n, w.unwrap_or(n)),
        (None, Some(w)) => Engine::with_thread_counts(&model, airt_engine::pool::Pool::default_threads(), w),
        (None, None) => Engine::new(&model),
    };
    eprintln!("threads: {} ({} for writing)", engine.threads(), engine.write_threads());
    let kv_layout = flag("--kv-layout=").unwrap_or("layer").to_string();
    let mut kv = new_store(&model, &kv_layout, &flags);
    if kv_layout != "layer" {
        eprintln!("cache layout: {kv_layout} {}", flags.iter().filter(|a| a.starts_with("--kv-")).cloned().collect::<Vec<_>>().join(" "));
    }

    // --score-ids="1 2 3" --dump-logits=FILE: run exactly these tokens and write the
    // logits after each one (raw little-endian f32), to compare with a reference.
    if let (Some(list), Some(file)) = (flag("--score-ids="), flag("--dump-logits=")) {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(file).expect("cannot create the logits file"));
        for (pos, id) in list.split_whitespace().map(|s| s.parse::<u32>().expect("--score-ids takes numbers")).enumerate() {
            engine.forward(&model, &mut *kv, id, pos, true).expect("forward pass");
            for l in &engine.logits {
                f.write_all(&l.to_le_bytes()).unwrap();
            }
        }
        return;
    }

    if warm {
        let mut scratch = new_store(&model, &kv_layout, &flags);
        for (i, chunk) in ids.chunks(16).enumerate() {
            engine.forward_batch(&model, &mut *scratch, chunk, i * 16, Logits::Last).expect("forward pass");
        }
    }
    if profile {
        engine.profile = Some(PhaseTimes::default());
    }
    let t1 = Instant::now();
    // The prompt in batches of `--batch=N` tokens (default 16; 1: one at a time).
    let batch: usize = flag("--batch=").and_then(|v| v.parse().ok()).filter(|&b| b >= 1).unwrap_or(16);
    for (i, chunk) in ids.chunks(batch).enumerate() {
        let last = (i + 1) * batch >= ids.len();
        engine.forward_batch(&model, &mut *kv, chunk, i * batch, if last { Logits::Last } else { Logits::None }).expect("forward pass");
    }
    let prefill = t1.elapsed().as_secs_f64();
    let prefill_times = engine.profile.replace(PhaseTimes::default());

    let mut sampler = Sampler::new(0.0, 1.0, 0);
    // --draft=N: guess up to N tokens from the context and check them in one
    // batched pass (greedy, so the text is the same as without).
    let draft_max: usize = flag("--draft=").and_then(|v| v.parse().ok()).unwrap_or(0);
    let window: usize = flag("--window=").and_then(|v| v.parse().ok()).unwrap_or(0);
    let fixed_pos = flags.iter().any(|a| a == "--fixed-pos");
    if fixed_pos && draft_max > 0 {
        eprintln!("--fixed-pos does not go with --draft");
        std::process::exit(2);
    }
    let mut last = (PhaseTimes::default(), Instant::now(), ids.len());
    let (mut passes, mut drafted, mut kept) = (0usize, 0usize, 0usize);
    let mut out = Vec::new();
    let t2 = Instant::now();
    let mut pos = ids.len();
    let v = model.cfg.n_vocab;
    'gen: while out.len() < max_tokens {
        let next = sampler.pick(&engine.logits, &[], None);
        out.push(next);
        if Some(next) == tok.eos || out.len() >= max_tokens {
            break;
        }
        let mut ctx = ids.clone();
        ctx.extend_from_slice(&out);
        let draft = if draft_max > 0 { airt_engine::draft::lookup_draft(&ctx, draft_max.min(max_tokens - out.len())) } else { Vec::new() };
        passes += 1;
        if draft.is_empty() {
            engine.forward(&model, &mut *kv, next, pos, true).expect("forward pass");
            if !fixed_pos {
                pos += 1;
            }
            if window > 0 && out.len() % window == 0 {
                if let Some(t) = &engine.profile {
                    let n = (t.tokens - last.0.tokens).max(1) as f64;
                    let wall = last.1.elapsed().as_secs_f64();
                    let phases: Vec<String> = PHASE_NAMES.iter().enumerate().map(|(i, name)| {
                        format!("{}={:.3}", name.replace([' ', ','], "_").replace("__", "_"), (t.time[i] - last.0.time[i]).as_secs_f64() * 1e3 / n)
                    }).collect();
                    let first = if fixed_pos { pos } else { last.2 };
                    eprintln!("window {first} {pos} {:.2} {:.3} {}", t2.elapsed().as_secs_f64(), wall * 1e3 / n, phases.join(" "));
                    last = (t.clone(), Instant::now(), pos);
                }
            }
            continue;
        }
        let mut batch = vec![next];
        batch.extend_from_slice(&draft);
        engine.forward_batch(&model, &mut *kv, &batch, pos, Logits::All).expect("forward pass");
        drafted += draft.len();
        // Row i holds the scores after batch[i]: keep drafted tokens while the model agrees.
        let mut i = 0;
        while i < draft.len() {
            let row = &engine.logits_all[i * v..(i + 1) * v];
            if sampler.pick(row, &[], None) != draft[i] {
                break;
            }
            out.push(draft[i]);
            kept += 1;
            i += 1;
            if Some(draft[i - 1]) == tok.eos || out.len() >= max_tokens {
                break 'gen;
            }
        }
        engine.logits.copy_from_slice(&engine.logits_all[i * v..(i + 1) * v]);
        pos += 1 + i;
    }
    let gen = t2.elapsed().as_secs_f64();

    if draft_max > 0 {
        eprintln!("drafting: {passes} passes for {} tokens; {kept} of {drafted} drafted tokens kept", out.len());
    }
    println!("generated_tokens: {}", out.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    println!("text: {}", tok.decode(&out, false));
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tok/s); generated: {} tokens in {:.2} s ({:.1} tok/s)",
        ids.len(), prefill, ids.len() as f64 / prefill.max(1e-9), out.len(), gen, out.len() as f64 / gen.max(1e-9)
    );
    if engine.profile.is_some() {
        eprintln!("cache slot: {} bytes per position and layer (keys {} then values)", model.kv.slot_bytes(), model.kv.slot_bytes() / 2);
        print_addresses(&*kv, model.cfg.n_layer, if fixed_pos { ids.len() + 1 } else { pos });
        let bufs: Vec<String> = engine.attention_buffers().iter().map(|(n, a)| format!("{n} {:#x}/{:#x}", a % 4096, a % 65536)).collect();
        eprintln!("attention buffers (mod 4 KiB / mod 64 KiB; head h's outputs h x {} bytes on): {}", model.cfg.head_dim * 4, bufs.join(", "));
    }
    if let Some(t) = &prefill_times {
        print_profile("prompt", t, prefill);
    }
    if let Some(t) = &engine.profile {
        print_profile("generation", t, gen);
    }
}
