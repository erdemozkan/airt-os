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
//!
//! The lower-bit formats are checked on models that make_models.py makes from
//! the Q8_0 one (`*.requant.gguf`), against llama.cpp's batched scores of the
//! first 128 positions (`--batched --k=16 --positions=128`). Float matches
//! them at KL ~1e-6 except Q4_0: llama.cpp built with REPACK (arm64) runs
//! Q4_0 on 8-bit inputs even in a batch, so there float is only as close as
//! two 8-bit runs (KL 1.4e-3, 99% top-1).

use airt_engine::quality::{self, Gate, ScoreRow, Summary};
use airt_engine::infer::Logits;
use airt_engine::{Engine, Kernel, Model, Tokenizer, VecKv};
use std::path::PathBuf;

/// Threads per engine here: cargo runs these tests side by side, and engines
/// that each spin a thread per CPU would crowd each other out.
const TEST_THREADS: usize = 2;

const BATCHED: &str = include_str!("reference/smollm2-135m-instruct-q8_0.batched.scores");
const ONE_TOKEN: &str = include_str!("reference/smollm2-135m-instruct-q8_0.scores");

/// What 8-bit matrix inputs may cost: PWL's KL limit, and top-1 agreement a
/// little under llama.cpp's own (97.2% between its generation and batch paths).
const INTEGER_GATE: Gate = Gate { max_mean_kl: 0.01, min_top1: 0.95 };
/// The integer kernels on the 128-position format references: KL is as stable
/// as on 398 positions, but each top-1 miss there costs 0.8%, so the top-1
/// floor is lower (on all 398 positions every format scores 96.2% to 98.2%).
const FORMAT_GATE: Gate = Gate { max_mean_kl: 0.01, min_top1: 0.90 };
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
    model.set_kernel(Kernel::Float).unwrap();
    check(FLOAT_GATE, "float vs llama.cpp (batched)", &rows, &quality::score_tokens_with(&model, &tokens, quality::DEFAULT_K, TEST_THREADS));
}

#[test]
fn integer_kernels_pass_the_gate() {
    let Some(mut model) = model() else { return };
    let (tokens, batched) = reference(BATCHED);
    let (_, one_token) = reference(ONE_TOKEN);
    let mut tested = 0;
    for kernel in Kernel::ALL.into_iter().filter(|&k| k != Kernel::Float && k.available()) {
        model.set_kernel(kernel).unwrap();
        let rows = quality::score_tokens_with(&model, &tokens, quality::DEFAULT_K, TEST_THREADS);
        check(INTEGER_GATE, &format!("{kernel} vs llama.cpp (batched, float)"), &batched, &rows);
        check(INTEGER_GATE, &format!("{kernel} vs llama.cpp (one token, 8-bit inputs)"), &one_token, &rows);
        tested += 1;
    }
    assert!(tested >= 1, "no integer kernel ran");
}

/// One lower-bit format: float against llama.cpp's float path (decoding is
/// right), every integer kernel within the gate (the kernels are right).
fn check_format(file: &str, reference_text: &str, float_gate: Gate) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/cache/models").join(file);
    if !path.exists() {
        eprintln!("skipped: no {} (run tests/reference/make_models.py or os-image/fetch-model.sh all)", path.display());
        return;
    }
    let mut model = Model::open(&path).expect("the test model loads");
    let (tokens, rows) = reference(reference_text);
    let tokens = &tokens[..rows.len() + 1];
    model.set_kernel(Kernel::Float).unwrap();
    check(float_gate, &format!("{file}: float vs llama.cpp (batched)"), &rows, &quality::score_tokens_with(&model, tokens, 16, TEST_THREADS));
    for kernel in Kernel::ALL.into_iter().filter(|&k| k != Kernel::Float && k.available()) {
        model.set_kernel(kernel).unwrap();
        check(FORMAT_GATE, &format!("{file}: {kernel} vs llama.cpp (batched)"), &rows, &quality::score_tokens_with(&model, tokens, 16, TEST_THREADS));
    }
}

macro_rules! format_test {
    ($name:ident, $file:literal, $gate:expr) => {
        #[test]
        fn $name() {
            check_format(
                concat!("SmolLM2-135M-Instruct-", $file, ".requant.gguf"),
                include_str!(concat!("reference/smollm2-135m-instruct-", $file, ".requant.batched.scores")),
                $gate,
            );
        }
    };
}

format_test!(format_q4_0, "Q4_0", FORMAT_GATE);
format_test!(format_q4_1, "Q4_1", FLOAT_GATE);
format_test!(format_q5_0, "Q5_0", FLOAT_GATE);
format_test!(format_q5_1, "Q5_1", FLOAT_GATE);
format_test!(format_q4_k_m, "Q4_K_M", FLOAT_GATE);
format_test!(format_q5_k_m, "Q5_K_M", FLOAT_GATE);
format_test!(format_q6_k, "Q6_K", FLOAT_GATE);

/// Each output row is computed whole by one thread, so any number of threads
/// gives bit-identical logits.
#[test]
fn thread_count_does_not_change_the_logits() {
    let Some(model) = model() else { return };
    let (tokens, _) = reference(BATCHED);
    let run = |threads: usize| {
        let mut engine = Engine::with_threads(&model, threads);
        assert_eq!(engine.threads(), threads);
        let mut kv = VecKv::new(&model);
        let mut all = Vec::new();
        for (pos, &t) in tokens[..48].iter().enumerate() {
            engine.forward(&model, &mut kv, t, pos, true).expect("forward pass");
            all.extend(engine.logits.iter().map(|v| v.to_bits()));
        }
        all
    };
    let one = run(1);
    for threads in [2, 3, 8] {
        assert!(run(threads) == one, "{threads} threads give different logits than one");
    }
}

/// The same for batches, whose per-token steps (norms, rotary positions,
/// residuals, SwiGLU, quantizing) run on the pool's threads a token per job.
#[test]
fn thread_count_does_not_change_a_batch() {
    let Some(model) = model() else { return };
    let (tokens, _) = reference(BATCHED);
    let run = |threads: usize| {
        let mut engine = Engine::with_threads(&model, threads);
        let mut kv = VecKv::new(&model);
        let mut all = Vec::new();
        let mut pos = 0;
        for len in [1, 2, 7, 16, 22] {
            engine.forward_batch(&model, &mut kv, &tokens[pos..pos + len], pos, Logits::All).expect("forward pass");
            all.extend(engine.logits_all.iter().map(|v| v.to_bits()));
            pos += len;
        }
        all
    };
    let one = run(1);
    for threads in [2, 3, 8] {
        assert!(run(threads) == one, "{threads} threads give a batch different logits than one");
    }
}

// Larger models, as published (os-image/fetch-model.sh qwen3 / llama32):
// Qwen3's per-head query/key norms, head size 128 and neox rotation, and
// Llama 3's rotary frequency factors and digit grouping, on real Q4_K/Q6_K.
#[test]
fn model_qwen3_0_6b_q8_0() {
    check_format("Qwen3-0.6B-Q8_0.gguf", include_str!("reference/qwen3-0.6b-q8_0.batched.scores"), FLOAT_GATE);
}

#[test]
fn model_llama_3_2_1b_instruct_q4_k_m() {
    check_format("Llama-3.2-1B-Instruct-Q4_K_M.gguf", include_str!("reference/llama-3.2-1b-instruct-q4_k_m.batched.scores"), FLOAT_GATE);
}

/// A batch gives the same scores as its tokens one at a time: each token
/// attends to the same positions and every product is computed the same way.
/// On the integer kernels that is exact: the multi-input kernels add up each
/// input's products in the single-input kernel's order.
#[test]
fn a_batch_matches_one_token_at_a_time() {
    let Some(mut model) = model() else { return };
    let (tokens, _) = reference(BATCHED);
    let tokens = &tokens[..40];
    let v = model.cfg.n_vocab;
    for kernel in Kernel::ALL.into_iter().filter(|k| k.available()) {
        model.set_kernel(kernel).unwrap();
        let mut one = Engine::with_threads(&model, TEST_THREADS);
        let mut kv1 = VecKv::new(&model);
        let mut want = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            one.forward(&model, &mut kv1, t, pos, true).expect("forward pass");
            want.extend_from_slice(&one.logits);
        }
        // A prompt in batches of uneven size (whole tiles of four inputs and
        // every remainder), scores after every token.
        let mut batch = Engine::with_threads(&model, TEST_THREADS);
        let mut kv2 = VecKv::new(&model);
        let mut got = Vec::new();
        let mut pos = 0;
        for len in [1, 5, 6, 9, 19] {
            batch.forward_batch(&model, &mut kv2, &tokens[pos..pos + len], pos, Logits::All).expect("forward pass");
            got.extend_from_slice(&batch.logits_all);
            pos += len;
        }
        assert_eq!(pos, tokens.len());
        assert_eq!(got.len(), want.len());
        if kernel == Kernel::Float {
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-3, "{kernel}: largest logit difference {worst}");
        } else {
            let differ = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert!(differ == 0, "{kernel}: {differ} of {} logits differ between the batch and one token at a time", got.len());
        }
        assert_eq!(batch.logits, want[(tokens.len() - 1) * v..], "{kernel}");
    }
}

/// A token outside the vocabulary, or positions past the context, are an
/// error before anything runs; a kernel the CPU lacks cannot be chosen.
#[test]
fn bad_tokens_positions_and_kernels_are_errors() {
    let Some(mut model) = model() else { return };
    let (v, ctx) = (model.cfg.n_vocab, model.cfg.n_ctx);
    let mut engine = Engine::with_threads(&model, TEST_THREADS);
    let mut kv = VecKv::new(&model);
    assert!(engine.forward(&model, &mut kv, v as u32, 0, true).is_err());
    assert!(engine.forward_batch(&model, &mut kv, &[1, u32::MAX, 2], 0, Logits::Last).is_err());
    assert!(engine.forward(&model, &mut kv, 1, ctx, true).is_err());
    assert!(engine.forward_batch(&model, &mut kv, &[1, 2], ctx - 1, Logits::Last).is_err());
    assert!(engine.forward_batch(&model, &mut kv, &[1], usize::MAX, Logits::Last).is_err());
    assert!(engine.forward_batch(&model, &mut kv, &[], 0, Logits::Last).is_ok());
    assert!(engine.forward(&model, &mut kv, 1, 0, true).is_ok());
    for k in Kernel::ALL {
        let before = model.kernel();
        assert_eq!(model.set_kernel(k).is_ok(), k.available(), "{k}");
        assert_eq!(model.kernel(), if k.available() { k } else { before });
    }
}

/// The scores a step got and its cache's bytes (every layer, positions up to its end).
type StepResult = (Vec<u32>, Vec<u8>);

fn cache_bytes(model: &Model, kv: &VecKv, end: usize) -> Vec<u8> {
    use airt_engine::KvStore;
    let mut out = Vec::new();
    for l in 0..model.cfg.n_layer {
        for p in 0..end {
            out.extend_from_slice(kv.slot(l, p));
        }
    }
    out
}

/// A cache holding `tokens`, filled in passes of `chunk` without scores.
fn filled(model: &Model, engine: &mut Engine, tokens: &[u32], chunk: usize) -> VecKv {
    let mut kv = VecKv::new(model);
    for (i, c) in tokens.chunks(chunk).enumerate() {
        engine.forward_batch(model, &mut kv, c, i * chunk, Logits::None).expect("forward pass");
    }
    kv
}

/// Steps `(stream, pos, n, want)`: each step's sequence is `stream` (an offset into the
/// text's tokens, so that the sequences differ), its cache holding the first `pos` of
/// them, the pass running the next `n`. Each step alone with `forward_batch`, and all
/// of them with `forward_multi` on engines of 1 and 3 threads: the same scores and
/// cache bytes, to the bit.
fn check_multi(model: &Model, text: &[u32], steps: &[(usize, usize, usize, Logits)]) {
    use airt_engine::infer::SeqStep;
    let v = model.cfg.n_vocab;
    let seq = |stream: usize, len: usize| -> Vec<u32> { text.iter().cycle().skip(stream).take(len).copied().collect() };
    let mut alone = Engine::with_threads(model, TEST_THREADS);
    let want: Vec<StepResult> = steps
        .iter()
        .map(|&(stream, pos, n, w)| {
            let tokens = seq(stream, pos + n);
            let mut kv = filled(model, &mut alone, &tokens[..pos], 7);
            alone.forward_batch(model, &mut kv, &tokens[pos..], pos, w).expect("forward pass");
            let scores = match (w, n) {
                (Logits::None, _) | (_, 0) => Vec::new(),
                (Logits::Last, _) => alone.logits.clone(),
                (Logits::All, _) => alone.logits_all[..n * v].to_vec(),
            };
            (scores.iter().map(|x| x.to_bits()).collect(), cache_bytes(model, &kv, pos + n))
        })
        .collect();
    for threads in [1, 3] {
        let mut engine = Engine::with_threads(model, threads);
        let tokens: Vec<Vec<u32>> = steps.iter().map(|&(stream, pos, n, _)| seq(stream, pos + n)).collect();
        // The caches filled in other chunks than above: the engine's numbers do not depend on them.
        let mut kvs: Vec<VecKv> = steps.iter().zip(&tokens).map(|(&(_, pos, _, _), t)| filled(model, &mut engine, &t[..pos], 5)).collect();
        let before = engine.logits.clone();
        let mut multi: Vec<SeqStep> = kvs
            .iter_mut()
            .zip(steps.iter().zip(&tokens))
            .map(|(kv, (&(_, pos, _, w), t))| SeqStep { kv, tokens: &t[pos..], pos, want: w })
            .collect();
        engine.forward_multi(model, &mut multi).expect("forward pass");
        assert!(engine.logits == before, "forward_multi changed `logits`");
        let mut row = 0;
        for (i, (&(stream, pos, n, w), kv)) in steps.iter().zip(&kvs).enumerate() {
            let rows = w.rows(n);
            let got: Vec<u32> = engine.logits_all[row * v..(row + rows) * v].iter().map(|x| x.to_bits()).collect();
            row += rows;
            let what = format!("{} kernel, {threads} threads, step {i} of {} (stream {stream}, pos {pos}, n {n}, {w:?})", model.kernel(), steps.len());
            assert!(got == want[i].0, "{what}: the scores differ from the step alone");
            assert!(cache_bytes(model, kv, pos + n) == want[i].1, "{what}: the cache differs from the step alone");
        }
    }
}

/// Mixed steps: 1 to 8 sequences, single tokens and prompt chunks, at the start and deep
/// in a cache, with every kind of scores wanted.
fn multi_cases() -> Vec<Vec<(usize, usize, usize, Logits)>> {
    use Logits::{All, Last, None};
    vec![
        vec![(0, 0, 1, Last)],
        vec![(0, 5, 1, Last), (3, 40, 1, Last)],
        vec![(1, 17, 1, Last), (2, 0, 16, None), (5, 33, 9, All)],
        vec![(0, 3, 1, Last), (9, 3, 1, Last), (4, 31, 2, All), (6, 16, 33, Last)],
        (0..8).map(|i| (i * 5, i * 9 + 1, 1, Last)).collect(),
        (0..8).map(|i| (i * 3, [0, 1, 15, 16, 17, 40, 2, 63][i], [1, 9, 1, 4, 16, 1, 7, 2][i], [Last, All, Last, None, Last, All, Last, All][i])).collect(),
        // A sequence with no tokens is left out.
        vec![(0, 4, 0, Last), (2, 4, 3, All)],
    ]
}

/// `Engine::forward_multi` gives every sequence what `forward_batch` gives it alone, on
/// every kernel and any number of threads.
#[test]
fn a_multi_sequence_pass_matches_each_sequence_alone() {
    let Some(mut model) = model() else { return };
    let (text, _) = reference(BATCHED);
    let mut tested = 0;
    for kernel in Kernel::ALL.into_iter().filter(|&k| k.available()) {
        model.set_kernel(kernel).unwrap();
        // The float kernel (slow) on two of the cases: its products do not depend on the batch either.
        let cases: Vec<_> = multi_cases().into_iter().enumerate().filter(|&(i, _)| kernel != Kernel::Float || i == 3 || i == 5).map(|(_, c)| c).collect();
        for case in cases {
            check_multi(&model, &text, &case);
        }
        tested += 1;
    }
    assert!(tested >= 2, "no integer kernel ran");
}

/// The same on the larger models (Qwen3's head size 128 and per-head norms, Llama 3's
/// Q4_K/Q6_K), on the default kernel, when they are there.
#[test]
fn a_multi_sequence_pass_matches_alone_on_larger_models() {
    let (text, _) = reference(BATCHED);
    for file in ["Qwen3-0.6B-Q8_0.gguf", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/cache/models").join(file);
        if !path.exists() {
            eprintln!("skipped: no {}", path.display());
            continue;
        }
        let model = Model::open(&path).expect("the model loads");
        for case in [multi_cases()[3].clone(), multi_cases()[5].clone()] {
            check_multi(&model, &text, &case);
        }
    }
}
