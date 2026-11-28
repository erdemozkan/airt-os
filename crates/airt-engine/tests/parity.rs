//! Parity with llama.cpp and the quality gate on a real model.
//!
//! Needs SmolLM2-135M-Instruct-Q8_0.gguf (os-image/fetch-model.sh puts it in
//! dist/cache/models/) or AIRT_TEST_MODEL; without it these tests say so and pass.
//! The references in tests/reference/ were recorded with make_reference.py:
//!
//! - `*.batched.scores`: llama.cpp evaluating the text in one batch, a float
//!   path on macOS: our float kernel must match it almost exactly;
//! - `*.scores`: llama.cpp one token at a time, its generation path, which
//!   quantizes each matrix input to 8 bits as our integer kernels do.
//!
//! Measured on an M3 (398 positions): float against the batched reference KL
//! 1e-6 and 100% top-1; every integer kernel KL 2.1e-3 to 2.6e-3 and 96.0% to
//! 97.5% top-1, while llama.cpp's own two paths differ by KL 2.0e-3 and 97.2%.

use airt_engine::quality::{self, Gate, ScoreRow, Summary};
use airt_engine::{Kernel, Model, Tokenizer};
use std::path::PathBuf;

const BATCHED: &str = include_str!("reference/smollm2-135m-instruct-q8_0.batched.scores");
const ONE_TOKEN: &str = include_str!("reference/smollm2-135m-instruct-q8_0.scores");

/// What 8-bit matrix inputs may cost: PWL's KL limit, and top-1 agreement a
/// little under llama.cpp's own (97.2% between its generation and batch paths).
const INTEGER_GATE: Gate = Gate { max_mean_kl: 0.01, min_top1: 0.95 };
/// The float kernel against llama.cpp's float path: the same computation.
const FLOAT_GATE: Gate = Gate { max_mean_kl: 1e-4, min_top1: 0.99 };

fn model() -> Option<Model> {
    let path = std::env::var_os("AIRT_TEST_MODEL").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf")
    });
    if !path.exists() {
        eprintln!("skipped: no model at {} (run os-image/fetch-model.sh or set AIRT_TEST_MODEL)", path.display());
        return None;
    }
    Some(Model::open(&path).expect("the test model loads"))
}

fn reference(text: &str) -> (Vec<u32>, Vec<ScoreRow>) {
    quality::read_scores(text).expect("the reference parses")
}

fn check(gate: Gate, what: &str, reference: &[ScoreRow], rows: &[ScoreRow]) -> Summary {
    let s = quality::compare(reference, rows).expect("same tokens");
    eprintln!("{what}: {s}");
    let why = gate.failures(&s);
    assert!(why.is_empty(), "{what}: {}", why.join("; "));
    s
}

#[test]
fn tokenizer_matches_llamacpp_on_the_gate_text() {
    let Some(model) = model() else { return };
    let tok = Tokenizer::from_gguf(&model.header).unwrap();
    let (tokens, _) = reference(ONE_TOKEN);
    assert_eq!(tok.encode(quality::GATE_TEXT, true), tokens);
    assert_eq!(reference(BATCHED).0, tokens);
}

#[test]
fn float_kernel_matches_llamacpp() {
    let Some(mut model) = model() else { return };
    let (tokens, rows) = reference(BATCHED);
    model.kernel = Kernel::Float;
    check(FLOAT_GATE, "float vs llama.cpp (batched)", &rows, &quality::score_tokens(&model, &tokens, quality::DEFAULT_K));
}

#[test]
fn integer_kernels_pass_the_gate() {
    let Some(mut model) = model() else { return };
    let (tokens, batched) = reference(BATCHED);
    let (_, one_token) = reference(ONE_TOKEN);
    let mut tested = 0;
    for kernel in Kernel::ALL.into_iter().filter(|&k| k != Kernel::Float && k.available()) {
        model.kernel = kernel;
        let rows = quality::score_tokens(&model, &tokens, quality::DEFAULT_K);
        check(INTEGER_GATE, &format!("{kernel} vs llama.cpp (batched, float)"), &batched, &rows);
        check(INTEGER_GATE, &format!("{kernel} vs llama.cpp (one token, 8-bit inputs)"), &one_token, &rows);
        tested += 1;
    }
    assert!(tested >= 1, "no integer kernel ran");
}
