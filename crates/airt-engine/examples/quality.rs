//! The quality gate from the command line (see `airt_engine::quality`).
//!
//!   quality MODEL.gguf                          every integer kernel against the float one
//!   quality MODEL.gguf --reference=FILE         every kernel (float too) against saved scores,
//!                                               e.g. llama.cpp's (tests/reference/make_reference.py)
//!   quality MODEL.gguf --save=FILE --kernel=K   save one kernel's scores
//!
//! Options: --text=FILE (default: the built-in gate text), --test=K1,K2 (kernels
//! to test), --k=32, --max-kl=0.01, --min-top1=0.95. Exits 1 when a kernel fails.

use airt_engine::quality::{self, Gate, ScoreRow};
use airt_engine::{Kernel, Model, Tokenizer};
use std::time::Instant;

fn fail(msg: &str) -> ! {
    eprintln!("quality: {msg}");
    std::process::exit(2);
}

fn main() {
    // First: a copy of this binary started as the i8mm probe answers and exits here.
    airt_engine::probe_main_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)).map(str::to_string);
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        fail("usage: quality MODEL.gguf [--reference=FILE] [--save=FILE --kernel=K] [--text=FILE] [--test=K1,K2] [--k=32] [--max-kl=0.01] [--min-top1=0.95]");
    };
    let k: usize = flag("--k=").map_or(quality::DEFAULT_K, |v| v.parse().unwrap_or_else(|_| fail("--k takes a number")));
    let mut gate = Gate::default();
    if let Some(v) = flag("--max-kl=") {
        gate.max_mean_kl = v.parse().unwrap_or_else(|_| fail("--max-kl takes a number"));
    }
    if let Some(v) = flag("--min-top1=") {
        gate.min_top1 = v.parse().unwrap_or_else(|_| fail("--min-top1 takes a number"));
    }

    let mut model = Model::open(path).unwrap_or_else(|e| fail(&format!("cannot load {path}: {e}")));
    let tok = Tokenizer::from_gguf(&model.header).unwrap_or_else(|e| fail(&format!("cannot read the tokenizer: {e}")));
    let parse_kernel = |s: &str| Kernel::parse(s).unwrap_or_else(|| fail(&format!("unknown kernel `{s}`")));

    // The reference: saved scores (with their own tokens), or the float kernel on the text.
    let saved = flag("--reference=").map(|f| {
        let text = std::fs::read_to_string(&f).unwrap_or_else(|e| fail(&format!("cannot read {f}: {e}")));
        let (tokens, rows) = quality::read_scores(&text).unwrap_or_else(|e| fail(&format!("{f}: {e}")));
        (f, tokens, rows)
    });
    let tokens: Vec<u32> = match &saved {
        Some((_, tokens, _)) => tokens.clone(),
        None => {
            let text = match flag("--text=") {
                Some(f) => std::fs::read_to_string(&f).unwrap_or_else(|e| fail(&format!("cannot read {f}: {e}"))),
                None => quality::GATE_TEXT.to_string(),
            };
            tok.encode(&text, true)
        }
    };
    if tokens.len() < 2 {
        fail("the text has fewer than two tokens");
    }
    let run = |model: &mut Model, kernel: Kernel| -> (Vec<ScoreRow>, f64) {
        if let Err(e) = model.set_kernel(kernel) {
            fail(&e.to_string());
        }
        let t = Instant::now();
        let rows = quality::score_tokens(model, &tokens, k);
        (rows, t.elapsed().as_secs_f64())
    };
    eprintln!("model: {} ({}), {} tokens, k = {k}", model.cfg.name, model.cfg.arch, tokens.len());

    if let Some(file) = flag("--save=") {
        let kernel = flag("--kernel=").map_or(Kernel::best(), |s| parse_kernel(&s));
        if !kernel.available() {
            fail(&format!("this CPU cannot run the {kernel} kernel"));
        }
        let (rows, secs) = run(&mut model, kernel);
        let header = format!("airt-engine scores, kernel {kernel}\nmodel: {}", model.cfg.name);
        std::fs::write(&file, quality::write_scores(&header, &tokens, &rows)).unwrap_or_else(|e| fail(&format!("cannot write {file}: {e}")));
        eprintln!("saved {} positions ({kernel}, {secs:.1} s) to {file}", rows.len());
        return;
    }

    let (ref_name, reference) = match saved {
        Some((f, _, rows)) => (f, rows),
        None => ("float kernel".to_string(), run(&mut model, Kernel::Float).0),
    };
    let tests: Vec<Kernel> = match flag("--test=") {
        Some(list) => list.split(',').map(parse_kernel).collect(),
        None => Kernel::ALL.into_iter().filter(|&kk| kk.available() && (ref_name != "float kernel" || kk != Kernel::Float)).collect(),
    };
    println!("reference: {ref_name}; gate: mean KL <= {:.2e}, top-1 >= {:.1}%", gate.max_mean_kl, 100.0 * gate.min_top1);
    let mut failed = 0;
    for kernel in tests {
        if !kernel.available() {
            println!("  {kernel:<8} skipped: this CPU cannot run it");
            continue;
        }
        let (rows, secs) = run(&mut model, kernel);
        let summary = quality::compare(&reference, &rows).unwrap_or_else(|e| fail(&e));
        let why = gate.failures(&summary);
        println!("  {kernel:<8} {}  {summary}  ({:.0} tok/s)", if why.is_empty() { "PASS" } else { "FAIL" }, rows.len() as f64 / secs);
        for w in &why {
            println!("           {w}");
        }
        failed += !why.is_empty() as usize;
    }
    if failed > 0 {
        std::process::exit(1);
    }
}
