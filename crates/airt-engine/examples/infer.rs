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
//! time went, for the prompt and for generation apart.

use airt_engine::infer::{Engine, Logits, PhaseTimes, Sampler, VecKv};
use airt_engine::model::Model;
use airt_engine::tokenizer::Tokenizer;
use std::time::Instant;

/// The arm64 counter (CNTVCT_EL0) and its stated frequency. On hardware it is a
/// clock; under unkernel it counts the guest's retired instructions and says 1 GHz.
#[cfg(target_arch = "aarch64")]
fn counter() -> Option<(u64, u64)> {
    let (ticks, freq): (u64, u64);
    // SAFETY: both registers are readable at EL0 on Linux and macOS.
    unsafe { core::arch::asm!("isb", "mrs {0}, cntvct_el0", "mrs {1}, cntfrq_el0", out(reg) ticks, out(reg) freq) };
    Some((ticks, freq))
}
#[cfg(not(target_arch = "aarch64"))]
fn counter() -> Option<(u64, u64)> {
    None
}

fn print_profile(label: &str, t: &PhaseTimes, wall: f64, weight_bytes: usize, ticks: Option<(u64, u64)>) {
    let n = t.tokens.max(1) as f64;
    let timed = t.total().as_secs_f64();
    eprintln!("\n{label}: {} tokens, {:.1} ms/token ({:.2} tok/s), phases cover {:.1}% of the wall time", t.tokens, wall * 1e3 / n, n / wall.max(1e-12), 100.0 * timed / wall.max(1e-12));
    for (name, d) in t.phases() {
        let s = d.as_secs_f64();
        if s > 0.0 {
            eprintln!("  {name:<28} {:>9.2} ms/token  {:>5.1}%", s * 1e3 / n, 100.0 * s / timed.max(1e-12));
        }
    }
    let matvec = (t.qkv + t.attn_out + t.ffn_gate_up + t.ffn_down + t.logits).as_secs_f64();
    eprintln!("  weights read per token: {:.1} MiB; matrix-vector work at {:.2} GB/s", weight_bytes as f64 / 1048576.0, weight_bytes as f64 * n / matvec.max(1e-12) / 1e9);
    if let Some((ticks, freq)) = ticks {
        eprintln!("  arm64 counter: {:.0} M ticks/token at {:.0} MHz (under unkernel: guest instructions; {:.0} M instructions/s)", ticks as f64 / n / 1e6, freq as f64 / 1e6, ticks as f64 / wall.max(1e-12) / 1e6);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tokenize_only = args.iter().any(|a| a == "--tokenize");
    let profile = args.iter().any(|a| a == "--profile");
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
    let mut kv = VecKv::new(&model);

    // --score-ids="1 2 3" --dump-logits=FILE: run exactly these tokens and write the
    // logits after each one (raw little-endian f32), to compare with a reference.
    if let (Some(list), Some(file)) = (flag("--score-ids="), flag("--dump-logits=")) {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(file).expect("cannot create the logits file"));
        for (pos, id) in list.split_whitespace().map(|s| s.parse::<u32>().expect("--score-ids takes numbers")).enumerate() {
            engine.forward(&model, &mut kv, id, pos, true);
            for l in &engine.logits {
                f.write_all(&l.to_le_bytes()).unwrap();
            }
        }
        return;
    }

    if profile {
        engine.profile = Some(PhaseTimes::default());
    }
    let c0 = counter();
    let t1 = Instant::now();
    // The prompt in batches of `--batch=N` tokens (default 16; 1: one at a time).
    let batch: usize = flag("--batch=").and_then(|v| v.parse().ok()).filter(|&b| b >= 1).unwrap_or(16);
    for (i, chunk) in ids.chunks(batch).enumerate() {
        let last = (i + 1) * batch >= ids.len();
        engine.forward_batch(&model, &mut kv, chunk, i * batch, if last { Logits::Last } else { Logits::None });
    }
    let prefill = t1.elapsed().as_secs_f64();
    let c1 = counter();
    let prefill_times = engine.profile.replace(PhaseTimes::default());

    let mut sampler = Sampler::new(0.0, 1.0, 0);
    // --draft=N: guess up to N tokens from the context and check them in one
    // batched pass (greedy, so the text is the same as without).
    let draft_max: usize = flag("--draft=").and_then(|v| v.parse().ok()).unwrap_or(0);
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
            engine.forward(&model, &mut kv, next, pos, true);
            pos += 1;
            continue;
        }
        let mut batch = vec![next];
        batch.extend_from_slice(&draft);
        engine.forward_batch(&model, &mut kv, &batch, pos, Logits::All);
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
    let c2 = counter();

    if draft_max > 0 {
        eprintln!("drafting: {passes} passes for {} tokens; {kept} of {drafted} drafted tokens kept", out.len());
    }
    println!("generated_tokens: {}", out.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    println!("text: {}", tok.decode(&out, false));
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tok/s); generated: {} tokens in {:.2} s ({:.1} tok/s)",
        ids.len(), prefill, ids.len() as f64 / prefill.max(1e-9), out.len(), gen, out.len() as f64 / gen.max(1e-9)
    );
    let span = |a: Option<(u64, u64)>, b: Option<(u64, u64)>| a.zip(b).map(|((x, f), (y, _))| (y.wrapping_sub(x), f));
    if let Some(t) = &prefill_times {
        print_profile("prompt", t, prefill, model.weight_bytes_per_token(false), span(c0, c1));
    }
    if let Some(t) = &engine.profile {
        print_profile("generation", t, gen, model.weight_bytes_per_token(true), span(c1, c2));
    }
}
