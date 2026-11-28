//! Run a GGUF model on the CPU engine without the daemon; for checking it
//! against a reference such as llama.cpp.
//!
//!   cargo run --release --no-default-features -p airt-compute --example infer -- MODEL.gguf "prompt" [max_tokens]
//!
//! The prompt is used as written (markers such as `<|im_start|>` are parsed),
//! generation is greedy, and the token ids are printed so that they can be
//! compared one by one. `--tokenize` prints only the prompt's ids.

use airt_compute::infer::{Engine, Sampler, VecKv};
use airt_compute::model::Model;
use airt_compute::tokenizer::Tokenizer;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tokenize_only = args.iter().any(|a| a == "--tokenize");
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
        "model: {} ({}), {} layers, width {}, {} heads ({} key/value), vocabulary {}, {} MiB, cache {} KiB/token, loaded in {:.0} ms",
        c.name, c.arch, c.n_layer, c.n_embd, c.n_head, c.n_kv_head, c.n_vocab,
        model.file_bytes() >> 20, c.kv_bytes_per_token() >> 10, t0.elapsed().as_secs_f64() * 1e3
    );

    let ids = tok.encode(prompt, true);
    println!("prompt_tokens: {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    if tokenize_only {
        return;
    }

    let mut engine = Engine::new(&model);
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

    let t1 = Instant::now();
    for (pos, &id) in ids.iter().enumerate() {
        engine.forward(&model, &mut kv, id, pos, pos + 1 == ids.len());
    }
    let prefill = t1.elapsed().as_secs_f64();

    let mut sampler = Sampler::new(0.0, 1.0, 0);
    let mut out = Vec::new();
    let t2 = Instant::now();
    let mut pos = ids.len();
    while out.len() < max_tokens {
        let next = sampler.pick(&engine.logits);
        out.push(next);
        if Some(next) == tok.eos {
            break;
        }
        engine.forward(&model, &mut kv, next, pos, true);
        pos += 1;
    }
    let gen = t2.elapsed().as_secs_f64();

    println!("generated_tokens: {}", out.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    println!("text: {}", tok.decode(&out, false));
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tok/s); generated: {} tokens in {:.2} s ({:.1} tok/s)",
        ids.len(), prefill, ids.len() as f64 / prefill.max(1e-9), out.len(), gen, out.len() as f64 / gen.max(1e-9)
    );
}
