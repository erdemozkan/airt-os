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
//! CPU). `--profile` times each phase of the forward pass and prints where the
//! time went, for the prompt and for generation apart. `--warm` runs one pass of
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
//! position's slots of every layer together (one layer's positions `n_layer x slot` apart).

use airt_engine::infer::{Engine, KvStore, Logits, PhaseTimes, Sampler, VecKv, PHASE_NAMES};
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
}

fn new_store(model: &Model, kind: &str) -> Box<dyn KvStore> {
    match kind {
        "layer" => Box::new(VecKv::new(model)),
        "token" => Box::new(TokenKv { n_layer: model.cfg.n_layer, slot_bytes: model.kv.slot_bytes(), data: Vec::new() }),
        other => {
            eprintln!("--kv-layout takes layer or token, not {other}");
            std::process::exit(2)
        }
    }
}

fn main() {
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
        c.name, c.arch, model.kernel, model.kv.format, c.n_layer, c.n_embd, c.n_head, c.n_kv_head, c.n_vocab,
        model.file_bytes() >> 20, model.kv_bytes_per_token() >> 10, t0.elapsed().as_secs_f64() * 1e3
    );

    let ids = tok.encode(prompt, true);
    println!("prompt_tokens: {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    if tokenize_only {
        return;
    }

    let mut engine = match flag("--threads=") {
        Some(n) => Engine::with_threads(&model, n.parse().unwrap_or_else(|_| {
            eprintln!("--threads takes a number");
            std::process::exit(2)
        })),
        None => Engine::new(&model),
    };
    eprintln!("threads: {}", engine.threads());
    let kv_layout = flag("--kv-layout=").unwrap_or("layer").to_string();
    let mut kv = new_store(&model, &kv_layout);
    if kv_layout != "layer" {
        eprintln!("cache layout: {kv_layout}");
    }

    // --score-ids="1 2 3" --dump-logits=FILE: run exactly these tokens and write the
    // logits after each one (raw little-endian f32), to compare with a reference.
    if let (Some(list), Some(file)) = (flag("--score-ids="), flag("--dump-logits=")) {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(file).expect("cannot create the logits file"));
        for (pos, id) in list.split_whitespace().map(|s| s.parse::<u32>().expect("--score-ids takes numbers")).enumerate() {
            engine.forward(&model, &mut *kv, id, pos, true);
            for l in &engine.logits {
                f.write_all(&l.to_le_bytes()).unwrap();
            }
        }
        return;
    }

    if warm {
        let mut scratch = new_store(&model, &kv_layout);
        for (i, chunk) in ids.chunks(16).enumerate() {
            engine.forward_batch(&model, &mut *scratch, chunk, i * 16, Logits::Last);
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
        engine.forward_batch(&model, &mut *kv, chunk, i * batch, if last { Logits::Last } else { Logits::None });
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
            engine.forward(&model, &mut *kv, next, pos, true);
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
        engine.forward_batch(&model, &mut *kv, &batch, pos, Logits::All);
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
    if let Some(t) = &prefill_times {
        print_profile("prompt", t, prefill);
    }
    if let Some(t) = &engine.profile {
        print_profile("generation", t, gen);
    }
}
