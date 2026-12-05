//! Check the device model against measured runs, and fit a device's numbers
//! to them (step 3 of `COST-MODEL.md`).
//!
//!   cargo run --release -p airt-engine --example calibrate -- --device=m3 [--fit] [--holdout]
//!
//! Reads `calibration/measurements.txt` (`--data=FILE`) and the models from
//! `dist/cache/models` (`--models=DIR`), predicts every run of the device with
//! its own kernel (`--all-kernels`: the other kernels too, with their counted
//! costs) and prints the error of each. `--fit` adjusts the numbers a
//! specification does not give (the kernel's cost per multiply-add by format,
//! the four-input factor, memory bandwidth per thread and in total, the
//! threads' hand-off cost, the hyper-thread gain) to minimize the squared
//! log error, generation weighted 1 and prompts 0.5, and prints them.
//! `--only=a,b`: fit only these numbers (names as `--fit` prints them), the
//! others staying as the preset has them. `--set=name=value,name=value`: start
//! from these values instead of the preset's (the fit steps multiplicatively, so a
//! number the preset has at 0 needs a start here to be fitted).
//! `--holdout`: for each model, fit on the other models' runs and check on its
//! own, which the fit has not seen. `phase` lines (one phase's milliseconds per
//! generated token) and `pphase` lines (one phase's milliseconds per prompt
//! token) also enter the fit, weighted 0.5: they separate costs that whole runs
//! cannot, such as Q4_K's from Q6_K's in a Q4_K_M model, or attention's and the
//! rotary positions' from the matrices' at each context length. When there are
//! more phase lines than runs, the phase lines together weigh half the runs.
//! Any of these lines may end in `pad=N`: measured with N bytes after each
//! position's cache slot (airtd's padded pool) instead of the engine's layer cache.

use airt_engine::device::{self, Device, FORMATS};
use airt_engine::infer::{Logits, PHASE_NAMES};
use airt_engine::model::Model;
use airt_engine::quant::Kernel;
use std::collections::HashMap;

/// One phase's measured time per generated token in a run (`phase` lines), or
/// per prompt token (`pphase` lines: `generated` is 0).
struct Phase {
    model: String,
    kernel: Kernel,
    threads: usize,
    prompt_tokens: usize,
    generated: usize,
    phase: usize,
    ms: f64,
    /// Bytes after each position's cache slot (`pad=N`; 0: the engine's layer cache).
    pad: usize,
}

struct Run {
    model: String,
    kernel: Kernel,
    threads: usize,
    prompt_tokens: usize,
    prompt_tok_s: f64,
    generated: usize,
    gen_tok_s: f64,
    /// As `Phase::pad`.
    pad: usize,
}

/// (prompt, generation) tokens/s predicted for `r`, timed as `examples/infer`
/// times them: the prompt in batches of 16, then `generated - 1` passes (the
/// first token comes from the prompt's last pass).
fn predict(models: &HashMap<String, Model>, dev: &Device, r: &Run) -> (f64, f64) {
    let m = &models[&r.model];
    let mut dev = dev.clone().with_kernel(r.kernel);
    dev.kv_row_pad = r.pad;
    let p = device::prompt_tok_s(m, &dev, r.threads, r.prompt_tokens, 16);
    if r.generated == 0 {
        return (p, 0.0);
    }
    let secs: f64 = (r.prompt_tokens..r.prompt_tokens + r.generated - 1).map(|pos| device::pass_seconds(m, &dev, r.threads, pos, 1, Logits::Last)).sum();
    (p, r.generated as f64 / secs.max(1e-12))
}

/// A phase's predicted milliseconds per generated token (or per prompt token,
/// the prompt in batches of 16), averaged as `examples/infer` averages it.
fn predict_phase(models: &HashMap<String, Model>, dev: &Device, ph: &Phase) -> f64 {
    let m = &models[&ph.model];
    let mut dev = dev.clone().with_kernel(ph.kernel);
    dev.kv_row_pad = ph.pad;
    if ph.generated == 0 {
        let (mut secs, mut pos) = (0.0, 0);
        while pos < ph.prompt_tokens {
            let n = 16.min(ph.prompt_tokens - pos);
            let want = if pos + n == ph.prompt_tokens { Logits::Last } else { Logits::None };
            secs += device::predict(m, &dev, ph.threads, pos, n, want)[ph.phase].seconds();
            pos += n;
        }
        return secs / ph.prompt_tokens as f64 * 1e3;
    }
    let passes = ph.prompt_tokens..ph.prompt_tokens + ph.generated - 1;
    let n = passes.len().max(1) as f64;
    passes.map(|pos| device::predict(m, &dev, ph.threads, pos, 1, Logits::Last)[ph.phase].seconds()).sum::<f64>() / n * 1e3
}

fn loss(models: &HashMap<String, Model>, dev: &Device, runs: &[&Run], phases: &[&Phase]) -> f64 {
    let r: f64 = runs
        .iter()
        .map(|r| {
            // A run line may hold only one of the two ("-", or a `prompt` line): no term for the other.
            let (p, g) = predict(models, dev, r);
            let gen = if r.gen_tok_s > 0.0 { (g / r.gen_tok_s).ln().powi(2) } else { 0.0 };
            let prompt = if r.prompt_tok_s > 0.0 { 0.5 * (p / r.prompt_tok_s).ln().powi(2) } else { 0.0 };
            gen + prompt
        })
        .sum();
    // The phase lines weigh as much together as half the runs: many phase lines must not outweigh the runs.
    let w = 0.5 * (runs.len() as f64 / phases.len().max(1) as f64).min(1.0);
    let p: f64 = phases.iter().map(|ph| w * (predict_phase(models, dev, ph) / ph.ms).ln().powi(2)).sum();
    r + p
}

/// The fitted numbers, as mutable references into a device.
fn params(d: &mut Device, formats: &[bool; 3]) -> Vec<(&'static str, *mut f64)> {
    let mut v: Vec<(&'static str, *mut f64)> = Vec::new();
    for (g, &used) in formats.iter().enumerate() {
        if used {
            v.push((["mac_cost Q8_0", "mac_cost Q4/Q5", "mac_cost Q6_K"][g], &mut d.mac_cost[g]));
        }
    }
    for (g, &used) in formats.iter().enumerate() {
        if used {
            v.push((["batched Q8_0", "batched Q4/Q5", "batched Q6_K"][g], &mut d.batched[g]));
        }
    }
    v.push(("attn_mac_cost", &mut d.attn_mac_cost));
    v.push(("attn_pos_cost", &mut d.attn_pos_cost));
    v.push(("attn_cache_cost", &mut d.attn_cache_cost));
    v.push(("attn_cache_pos_cost", &mut d.attn_cache_pos_cost));
    v.push(("attn_cache_pos_cost_unaliased", &mut d.attn_cache_pos_cost_unaliased));
    v.push(("attn_pos_cost_unaliased", &mut d.attn_pos_cost_unaliased));
    v.push(("attn_kv_cost", &mut d.attn_kv_cost));
    v.push(("attn_thread_cost", &mut d.attn_thread_cost));
    v.push(("attn_mac_floor", &mut d.attn_mac_floor));
    v.push(("batched_core_cost", &mut d.batched_core_cost));
    v.push(("tile_pack_cost", &mut d.tile_pack_cost));
    v.push(("rope_cost", &mut d.rope_cost));
    v.push(("norm_cost", &mut d.norm_cost));
    v.push(("silu_cost", &mut d.silu_cost));
    v.push(("core_gbs", &mut d.core_gbs));
    v.push(("mem_gbs", &mut d.mem_gbs));
    v.push(("sync_us", &mut d.sync_us));
    v.push(("split_us", &mut d.split_us));
    v.push(("core_cost", &mut d.core_cost));
    if d.smt > 1 {
        v.push(("smt_gain", &mut d.smt_gain));
        v.push(("smt_serial_cost", &mut d.smt_serial_cost));
    }
    v
}

/// Coordinate descent in multiplicative steps, over the numbers named in `only` (all if empty).
fn fit(models: &HashMap<String, Model>, start: &Device, runs: &[&Run], phases: &[&Phase], only: &[&str]) -> Device {
    let mut d = start.clone();
    let own: Vec<&Run> = runs.iter().copied().filter(|r| r.kernel == d.kernel).collect();
    let own_phases: Vec<&Phase> = phases.iter().copied().filter(|p| p.kernel == d.kernel).collect();
    let mut formats = [false; 3];
    for r in &own {
        for l in &models[&r.model].layers {
            for m in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
                formats[match m.dtype {
                    airt_engine::blocks::DType::Q6K => 2,
                    airt_engine::blocks::DType::Q8_0 | airt_engine::blocks::DType::F32 | airt_engine::blocks::DType::F16 => 0,
                    _ => 1,
                }] = true;
            }
        }
    }
    let chosen: Vec<usize> = params(&mut d, &formats).iter().enumerate().filter(|(_, (name, _))| only.is_empty() || only.contains(name)).map(|(i, _)| i).collect();
    let mut best = loss(models, &d, &own, &own_phases);
    let mut step = 0.5;
    while step > 1e-3 {
        let mut improved = false;
        for &i in &chosen {
            for f in [1.0 + step, 1.0 / (1.0 + step)] {
                let mut t = d.clone();
                let p = params(&mut t, &formats)[i].1;
                // SAFETY: p points into t, alive here.
                unsafe { *p *= f };
                // A core's second thread adds at most a core; the threads
                // together read at most the memory's peak.
                if t.smt_gain > 1.0 || t.mem_gbs > t.peak_gbs {
                    continue;
                }
                let l = loss(models, &t, &own, &own_phases);
                if l < best - 1e-12 {
                    best = l;
                    d = t;
                    improved = true;
                }
            }
        }
        if !improved {
            step /= 2.0;
        }
    }
    d
}

fn report(models: &HashMap<String, Model>, dev: &Device, runs: &[&Run], label: &str) -> Vec<f64> {
    println!("{label}");
    println!("  {:<30} {:<8} {:>3} | {:>9} {:>9} {:>7} | {:>9} {:>9} {:>7}", "model", "kernel", "thr", "prompt", "predicted", "error", "generate", "predicted", "error");
    let mut gen_errors = Vec::new();
    for r in runs {
        let (p, g) = predict(models, dev, r);
        let cell = |meas: f64, pred: f64| {
            if meas > 0.0 {
                format!("{:>9.1} {:>9.1} {:>+6.1}%", meas, pred, 100.0 * (pred / meas - 1.0))
            } else {
                format!("{:>9} {:>9} {:>7}", "-", "-", "-")
            }
        };
        if r.gen_tok_s > 0.0 {
            gen_errors.push(100.0 * (g / r.gen_tok_s - 1.0));
        }
        println!("  {:<30} {:<8} {:>3} | {} | {}", r.model, r.kernel.name(), r.threads, cell(r.prompt_tok_s, p), cell(r.gen_tok_s, g));
    }
    gen_errors
}

fn print_device(d: &Device) {
    let costs: Vec<String> = d.mac_cost.iter().zip(FORMATS).map(|(c, f)| format!("{f} {c:.3}")).collect();
    println!(
        "  fitted: mac_cost [{}] (at ipc_matrix {}), batched {:.3?}, attn_mac_cost {:.3}, attn_pos_cost {:.2}, attn_cache_cost {:.4}, attn_cache_pos_cost {:.3} (unaliased {:.3}, attn_pos_cost unaliased {:.2}), attn_kv_cost {:.3}, attn_thread_cost {:.3}, rope_cost {:.2}, norm_cost {:.2}, silu_cost {:.2} (at ipc_float {}), core_gbs {:.2}, mem_gbs {:.2}, sync_us {:.2}, split_us {:.2}, smt_gain {:.3}, smt_serial_cost {:.3}, core_cost {:.3}, attn_mac_floor {:.3}, batched_core_cost {:.3}, tile_pack_cost {:.2}",
        costs.join(", "), d.ipc_matrix, d.batched, d.attn_mac_cost, d.attn_pos_cost, d.attn_cache_cost, d.attn_cache_pos_cost, d.attn_cache_pos_cost_unaliased, d.attn_pos_cost_unaliased, d.attn_kv_cost, d.attn_thread_cost, d.rope_cost, d.norm_cost, d.silu_cost, d.ipc_float, d.core_gbs, d.mem_gbs, d.sync_us, d.split_us, d.smt_gain, d.smt_serial_cost, d.core_cost, d.attn_mac_floor, d.batched_core_cost, d.tile_pack_cost
    );
}

fn summary(errors: &[f64]) -> String {
    let n = errors.len().max(1) as f64;
    let mean = errors.iter().map(|e| e.abs()).sum::<f64>() / n;
    let max = errors.iter().fold(0f64, |a, e| a.max(e.abs()));
    format!("generation error: mean {mean:.1}%, largest {max:.1}%, {} of {} within 5%", errors.iter().filter(|e| e.abs() <= 5.0).count(), errors.len())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name));
    let has = |name: &str| args.iter().any(|a| a == name);
    let data = flag("--data=").unwrap_or("crates/airt-engine/calibration/measurements.txt");
    let dir = flag("--models=").unwrap_or("dist/cache/models");
    let Some(mut dev) = flag("--device=").and_then(device::preset) else {
        let names: Vec<_> = device::presets().iter().map(|d| d.name).collect();
        eprintln!("usage: calibrate --device=NAME [--fit] [--holdout] [--all-kernels]; presets: {}", names.join(", "));
        std::process::exit(2);
    };

    for kv in flag("--set=").map(|v| v.split(',').collect::<Vec<_>>()).unwrap_or_default() {
        let (name, value) = kv.split_once('=').unwrap_or_else(|| panic!("--set takes name=value, not {kv}"));
        let value: f64 = value.parse().unwrap_or_else(|_| panic!("--set {name}: {value} is not a number"));
        let p = params(&mut dev, &[true; 3]).into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("--set: no number {name}"));
        // SAFETY: the pointer is into `dev`, which lives here and is not borrowed elsewhere.
        unsafe { *p.1 = value };
    }

    let text = std::fs::read_to_string(data).unwrap_or_else(|e| panic!("cannot read {data}: {e}"));
    // A line's fields, and its `pad=N` (0 without one).
    let fields = |l: &str| -> (Vec<String>, usize) {
        let mut f: Vec<String> = l.split_whitespace().map(String::from).collect();
        let pad = match f.last().and_then(|x| x.strip_prefix("pad=")) {
            Some(v) => v.parse().unwrap_or_else(|_| panic!("bad {v} in pad=")),
            None => return (f, 0),
        };
        f.pop();
        (f, pad)
    };
    let runs: Vec<Run> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let (f, pad) = fields(l);
            let f: Vec<&str> = f.iter().map(String::as_str).collect();
            // DEVICE MODEL KERNEL THREADS PROMPT_TOKENS PROMPT_TOK_S|- GENERATED GEN_TOK_S, or
            // prompt DEVICE MODEL KERNEL THREADS PROMPT_TOKENS PROMPT_TOK_S (a prompt-only run)
            if f.len() == 7 && f[0] == "prompt" && f[1] == dev.name {
                return Some(Run {
                    model: f[2].to_string(),
                    kernel: Kernel::parse(f[3]).unwrap_or_else(|| panic!("unknown kernel {}", f[3])),
                    threads: f[4].parse().unwrap(),
                    prompt_tokens: f[5].parse().unwrap(),
                    prompt_tok_s: f[6].parse().unwrap(),
                    generated: 0,
                    gen_tok_s: 0.0,
                    pad,
                });
            }
            (f.len() == 8 && f[0] == dev.name).then(|| Run {
                model: f[1].to_string(),
                kernel: Kernel::parse(f[2]).unwrap_or_else(|| panic!("unknown kernel {}", f[2])),
                threads: f[3].parse().unwrap(),
                prompt_tokens: f[4].parse().unwrap(),
                prompt_tok_s: if f[5] == "-" { 0.0 } else { f[5].parse().unwrap() },
                generated: f[6].parse().unwrap(),
                gen_tok_s: f[7].parse().unwrap(),
                pad,
            })
        })
        .collect();
    let runs: Vec<&Run> = runs.iter().filter(|r| has("--all-kernels") || r.kernel == dev.kernel).collect();
    // phase DEVICE MODEL KERNEL THREADS PROMPT_TOKENS GENERATED PHASE MS_PER_TOKEN (generation)
    // pphase DEVICE MODEL KERNEL THREADS PROMPT_TOKENS PHASE MS_PER_PROMPT_TOKEN
    let phase_index = |name: &str| PHASE_NAMES.iter().position(|n| n.replace(' ', "_").replace(',', "") == name).unwrap_or_else(|| panic!("unknown phase {name}"));
    let phases: Vec<Phase> = text
        .lines()
        .filter_map(|l| {
            let (f, pad) = fields(l);
            let f: Vec<&str> = f.iter().map(String::as_str).collect();
            let prompt = f.len() == 8 && f[0] == "pphase";
            ((f.len() == 9 && f[0] == "phase" || prompt) && f[1] == dev.name).then(|| Phase {
                model: f[2].to_string(),
                kernel: Kernel::parse(f[3]).unwrap_or_else(|| panic!("unknown kernel {}", f[3])),
                threads: f[4].parse().unwrap(),
                prompt_tokens: f[5].parse().unwrap(),
                generated: if prompt { 0 } else { f[6].parse().unwrap() },
                phase: phase_index(if prompt { f[6] } else { f[7] }),
                ms: f[f.len() - 1].parse().unwrap(),
                pad,
            })
        })
        .collect();
    let phases: Vec<&Phase> = phases.iter().filter(|p| has("--all-kernels") || p.kernel == dev.kernel).collect();
    if runs.is_empty() {
        eprintln!("no runs of {} in {data}", dev.name);
        std::process::exit(1);
    }
    let mut models = HashMap::new();
    for name in runs.iter().map(|r| &r.model).chain(phases.iter().map(|p| &p.model)) {
        models.entry(name.clone()).or_insert_with(|| {
            let path = format!("{dir}/{name}.gguf");
            Model::open(&path).unwrap_or_else(|e| panic!("cannot load {path}: {e}"))
        });
    }

    println!("{}: {}", dev.name, dev.about);
    let e = report(&models, &dev, &runs, "preset as it is:");
    println!("  {}", summary(&e));
    if has("--fit") {
        let only: Vec<&str> = flag("--only=").map(|v| v.split(',').collect()).unwrap_or_default();
        let fitted = fit(&models, &dev, &runs, &phases, &only);
        let e = report(&models, &fitted, &runs, "\nfitted to all runs:");
        print_device(&fitted);
        println!("  {}", summary(&e));
        if !phases.is_empty() {
            println!("  phases (ms per generated token, or per prompt token for \"prompt\"): measured, predicted");
            for ph in &phases {
                let p = predict_phase(&models, &fitted, ph);
                let what = if ph.generated == 0 { "prompt" } else { "generate" };
                println!(
                    "    {:<30} {:<8} {:>2} {:>4} {:<8} {:<28} {:>8.3} {:>8.3} {:>+6.1}%",
                    ph.model, ph.kernel.name(), ph.threads, ph.prompt_tokens, what, PHASE_NAMES[ph.phase], ph.ms, p, 100.0 * (p / ph.ms - 1.0)
                );
            }
        }
    }
    if has("--holdout") {
        let mut names: Vec<&String> = models.keys().collect();
        names.sort();
        let mut all = Vec::new();
        for name in names {
            let train: Vec<&Run> = runs.iter().copied().filter(|r| &r.model != name).collect();
            let test: Vec<&Run> = runs.iter().copied().filter(|r| &r.model == name).collect();
            let train_phases: Vec<&Phase> = phases.iter().copied().filter(|p| &p.model != name).collect();
            let fitted = fit(&models, &dev, &train, &train_phases, &[]);
            all.extend(report(&models, &fitted, &test, &format!("\nfitted without {name}, checked on it:")));
        }
        println!("  held out: {}", summary(&all));
    }
}
