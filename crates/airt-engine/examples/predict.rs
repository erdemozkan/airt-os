//! Predict how fast a device would run a model (`device` module, step 2 of
//! `COST-MODEL.md`), without running it.
//!
//!   cargo run --release --no-default-features -p airt-engine --example predict -- MODEL.gguf [options]
//!
//! `--device=NAME` (a preset, or `all`: the default), `--threads=N` (default:
//! every core of the device), `--kernel=NAME` (default: the device's),
//! `--pos=N` context positions before generating (default 21), `--tokens=N`
//! generated (default 64), `--prompt=N` prompt tokens (default 21),
//! `--batch=N` prompt batch (default 16), `--detail`: one generated token,
//! phase by phase; `--prompt-detail`: the prompt's passes, phase by phase, in
//! milliseconds per prompt token (as `infer --profile` prints the prompt);
//! `--kv-pad=N`: the cache with N bytes after each position's slot (airtd's
//! padded pool; default 0, the engine's layer cache).
//! `--from=N`: the prompt's tokens come after N positions already in the
//! cache (a shared prefix), batches ending at multiples of `--batch` as airtd's.

use airt_engine::device::{self, Device, PhaseCost};
use airt_engine::infer::{Logits, PHASE_NAMES};
use airt_engine::model::Model;
use airt_engine::quant::Kernel;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name));
    let num = |name: &str, default: usize| flag(name).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("{name} takes a number")));
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: predict MODEL.gguf [--device=NAME|all] [--threads=N] [--kernel=NAME] [--pos=N] [--tokens=N] [--prompt=N] [--batch=N] [--detail]");
        std::process::exit(2);
    };
    let model = Model::open(path).unwrap_or_else(|e| {
        eprintln!("cannot load {path}: {e}");
        std::process::exit(1);
    });
    let devices: Vec<Device> = match flag("--device=") {
        None | Some("all") => device::presets(),
        Some(name) => vec![device::preset(name).unwrap_or_else(|| {
            let names: Vec<_> = device::presets().iter().map(|d| d.name).collect();
            eprintln!("no device {name}; presets: {}", names.join(", "));
            std::process::exit(2);
        })],
    };
    let kernel = flag("--kernel=").map(|k| {
        Kernel::ALL.into_iter().find(|x| x.name() == k).unwrap_or_else(|| {
            eprintln!("no kernel {k}");
            std::process::exit(2);
        })
    });
    let (pos, tokens, prompt, batch) = (num("--pos=", 21), num("--tokens=", 64), num("--prompt=", 21), num("--batch=", 16));
    let detail = args.iter().any(|a| a == "--detail");
    let prompt_detail = args.iter().any(|a| a == "--prompt-detail");

    let c = &model.cfg;
    println!("model: {} ({} layers, width {}, {} MiB); prompt {prompt} tokens in batches of {batch}, then {tokens} generated after position {pos}", c.name, c.n_layer, c.n_embd, model.file_bytes() >> 20);
    for mut dev in devices {
        if let Some(k) = kernel {
            dev = dev.with_kernel(k);
        }
        dev.kv_row_pad = num("--kv-pad=", 0);
        let threads = flag("--threads=").map_or(dev.cores, |v| v.parse().expect("--threads takes a number")).clamp(1, dev.cores * dev.smt);
        let p = device::prompt_tok_s(&model, &dev, threads, prompt, batch);
        let g = device::generation_tok_s(&model, &dev, threads, pos, tokens);
        println!("\n{}: {}\n  {} kernel, {} threads: prompt {:.1} tok/s, generation {:.1} tok/s", dev.name, dev.about, dev.kernel, threads, p, g);
        if detail {
            let phases = device::predict(&model, &dev, threads, pos, 1, Logits::Last);
            let total: f64 = phases.iter().map(PhaseCost::seconds).sum();
            println!("  {:<28} {:>9} {:>6} {:>10} {:>10} {:>10} {:>9}", "phase (one token)", "ms", "%", "M insns", "MiB", "limit", "sync ms");
            for (name, ph) in PHASE_NAMES.iter().zip(&phases) {
                if ph.seconds() > 0.0 {
                    println!(
                        "  {name:<28} {:>9.3} {:>5.1}% {:>10.2} {:>10.2} {:>10} {:>9.3}",
                        ph.seconds() * 1e3, 100.0 * ph.seconds() / total, ph.instructions / 1e6, ph.bytes / 1048576.0,
                        if ph.memory_bound() { "memory" } else { "compute" }, ph.sync_s * 1e3
                    );
                }
            }
            println!("  numbers: {}", dev.source);
        }
        if prompt_detail {
            // The prompt's passes as infer and airtd run them: batches of `batch`, logits after the last.
            let mut sums = [PhaseCost::default(); airt_engine::infer::PHASES];
            let mut secs = [0f64; airt_engine::infer::PHASES];
            let from = num("--from=", 0);
            let (prompt, mut at) = (from + prompt, from);
            while at < prompt {
                let n = (batch.max(1) - at % batch.max(1)).min(prompt - at);
                let want = if at + n >= prompt { Logits::Last } else { Logits::None };
                for ((s, t), ph) in sums.iter_mut().zip(secs.iter_mut()).zip(device::predict(&model, &dev, threads, at, n, want)) {
                    *t += ph.seconds();
                    s.instructions += ph.instructions;
                    s.bytes += ph.bytes;
                    s.compute_s += ph.compute_s;
                    s.memory_s += ph.memory_s;
                    s.sync_s += ph.sync_s;
                }
                at += n;
            }
            let per = |x: f64| x * 1e3 / (prompt - from) as f64;
            println!("  {:<28} {:>10} {:>10} {:>10} {:>9}", "phase (prompt, per token)", "ms", "compute", "memory", "sync");
            for ((name, ph), t) in PHASE_NAMES.iter().zip(&sums).zip(&secs) {
                if *t > 0.0 {
                    println!("  {name:<28} {:>10.4} {:>10.4} {:>10.4} {:>9.4}", per(*t), per(ph.compute_s), per(ph.memory_s), per(ph.sync_s));
                }
            }
            println!("  {:<28} {:>10.4}", "total", per(secs.iter().sum()));
        }
    }
}
