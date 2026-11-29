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
//! `--holdout`: for each model, fit on the other models' runs and check on its
//! own, which the fit has not seen. `phase` lines (one phase's milliseconds per
//! generated token) also enter the fit, weighted 0.5: they separate costs that
//! whole runs cannot, such as Q4_K's from Q6_K's in a Q4_K_M model.

use airt_engine::device::{self, Device, FORMATS};
use airt_engine::infer::{Logits, PHASE_NAMES};
use airt_engine::model::Model;
use airt_engine::quant::Kernel;
use std::collections::HashMap;

/// One phase's measured time per generated token in a run (`phase` lines).
struct Phase {
    model: String,
    kernel: Kernel,
    threads: usize,
    prompt_tokens: usize,
    generated: usize,
    phase: usize,
    ms: f64,
}

struct Run {
    model: String,
    kernel: Kernel,
    threads: usize,
    prompt_tokens: usize,
    prompt_tok_s: f64,
    generated: usize,
    gen_tok_s: f64,
}

/// (prompt, generation) tokens/s predicted for `r`, timed as `examples/infer`
/// times them: the prompt in batches of 16, then `generated - 1` passes (the
/// first token comes from the prompt's last pass).
fn predict(models: &HashMap<String, Model>, dev: &Device, r: &Run) -> (f64, f64) {
    let m = &models[&r.model];
    let dev = dev.clone().with_kernel(r.kernel);
    let p = device::prompt_tok_s(m, &dev, r.threads, r.prompt_tokens, 16);
    let secs: f64 = (r.prompt_tokens..r.prompt_tokens + r.generated - 1).map(|pos| device::pass_seconds(m, &dev, r.threads, pos, 1, Logits::Last)).sum();
    (p, r.generated as f64 / secs.max(1e-12))
}

/// A phase's predicted milliseconds per generated token, averaged as `examples/infer` averages it.
fn predict_phase(models: &HashMap<String, Model>, dev: &Device, ph: &Phase) -> f64 {
    let m = &models[&ph.model];
    let dev = dev.clone().with_kernel(ph.kernel);
    let passes = ph.prompt_tokens..ph.prompt_tokens + ph.generated - 1;
    let n = passes.len().max(1) as f64;
    passes.map(|pos| device::predict(m, &dev, ph.threads, pos, 1, Logits::Last)[ph.phase].seconds()).sum::<f64>() / n * 1e3
}

fn loss(models: &HashMap<String, Model>, dev: &Device, runs: &[&Run], phases: &[&Phase]) -> f64 {
    let r: f64 = runs
        .iter()
        .map(|r| {
            let (p, g) = predict(models, dev, r);
            (g / r.gen_tok_s).ln().powi(2) + 0.5 * (p / r.prompt_tok_s).ln().powi(2)
        })
        .sum();
    let p: f64 = phases.iter().map(|ph| 0.5 * (predict_phase(models, dev, ph) / ph.ms).ln().powi(2)).sum();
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
    v.push(("batched", &mut d.batched));
    v.push(("core_gbs", &mut d.core_gbs));
    v.push(("mem_gbs", &mut d.mem_gbs));
    v.push(("sync_us", &mut d.sync_us));
    if d.smt > 1 {
        v.push(("smt_gain", &mut d.smt_gain));
    }
    v
}

/// Coordinate descent in multiplicative steps.
fn fit(models: &HashMap<String, Model>, start: &Device, runs: &[&Run], phases: &[&Phase]) -> Device {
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
    let n = params(&mut d, &formats).len();
    let mut best = loss(models, &d, &own, &own_phases);
    let mut step = 0.5;
    while step > 1e-3 {
        let mut improved = false;
        for i in 0..n {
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
        let (ep, eg) = (100.0 * (p / r.prompt_tok_s - 1.0), 100.0 * (g / r.gen_tok_s - 1.0));
        gen_errors.push(eg);
        println!(
            "  {:<30} {:<8} {:>3} | {:>9.1} {:>9.1} {:>+6.1}% | {:>9.1} {:>9.1} {:>+6.1}%",
            r.model, r.kernel.name(), r.threads, r.prompt_tok_s, p, ep, r.gen_tok_s, g, eg
        );
    }
    gen_errors
}

fn print_device(d: &Device) {
    let costs: Vec<String> = d.mac_cost.iter().zip(FORMATS).map(|(c, f)| format!("{f} {c:.3}")).collect();
    println!(
        "  fitted: mac_cost [{}] (at ipc_matrix {}), batched {:.3}, core_gbs {:.2}, mem_gbs {:.2}, sync_us {:.2}, smt_gain {:.3}",
        costs.join(", "), d.ipc_matrix, d.batched, d.core_gbs, d.mem_gbs, d.sync_us, d.smt_gain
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
    let Some(dev) = flag("--device=").and_then(device::preset) else {
        let names: Vec<_> = device::presets().iter().map(|d| d.name).collect();
        eprintln!("usage: calibrate --device=NAME [--fit] [--holdout] [--all-kernels]; presets: {}", names.join(", "));
        std::process::exit(2);
    };

    let text = std::fs::read_to_string(data).unwrap_or_else(|e| panic!("cannot read {data}: {e}"));
    let runs: Vec<Run> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() == 8 && f[0] == dev.name).then(|| Run {
                model: f[1].to_string(),
                kernel: Kernel::parse(f[2]).unwrap_or_else(|| panic!("unknown kernel {}", f[2])),
                threads: f[3].parse().unwrap(),
                prompt_tokens: f[4].parse().unwrap(),
                prompt_tok_s: f[5].parse().unwrap(),
                generated: f[6].parse().unwrap(),
                gen_tok_s: f[7].parse().unwrap(),
            })
        })
        .collect();
    let runs: Vec<&Run> = runs.iter().filter(|r| has("--all-kernels") || r.kernel == dev.kernel).collect();
    // phase DEVICE MODEL KERNEL THREADS PROMPT_TOKENS GENERATED PHASE MS_PER_TOKEN (generation)
    let phases: Vec<Phase> = text
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() == 9 && f[0] == "phase" && f[1] == dev.name).then(|| Phase {
                model: f[2].to_string(),
                kernel: Kernel::parse(f[3]).unwrap_or_else(|| panic!("unknown kernel {}", f[3])),
                threads: f[4].parse().unwrap(),
                prompt_tokens: f[5].parse().unwrap(),
                generated: f[6].parse().unwrap(),
                phase: PHASE_NAMES.iter().position(|n| n.replace(' ', "_").replace(',', "") == f[7]).unwrap_or_else(|| panic!("unknown phase {}", f[7])),
                ms: f[8].parse().unwrap(),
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
        let fitted = fit(&models, &dev, &runs, &phases);
        let e = report(&models, &fitted, &runs, "\nfitted to all runs:");
        print_device(&fitted);
        println!("  {}", summary(&e));
        if !phases.is_empty() {
            println!("  phases (ms per generated token): measured, predicted");
            for ph in &phases {
                let p = predict_phase(&models, &fitted, ph);
                println!("    {:<30} {:<8} {:>2} {:<28} {:>8.3} {:>8.3} {:>+6.1}%", ph.model, ph.kernel.name(), ph.threads, PHASE_NAMES[ph.phase], ph.ms, p, 100.0 * (p / ph.ms - 1.0));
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
            let fitted = fit(&models, &dev, &train, &train_phases);
            all.extend(report(&models, &fitted, &test, &format!("\nfitted without {name}, checked on it:")));
        }
        println!("  held out: {}", summary(&all));
    }
}
