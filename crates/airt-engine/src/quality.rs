//! The quality gate: how much accuracy does a setting cost?
//!
//! The same tokens go through the model twice, once with a reference setting
//! (the float kernel, or llama.cpp itself) and once with the setting under test
//! (an integer kernel, a smaller cache, a lower-bit file). At every position
//! the two next-token distributions are compared:
//!
//! - **KL divergence**, KL(reference || test): 0 means identical; the mean,
//!   the 99th percentile and the largest are reported;
//! - **top-1 agreement**: how often both pick the same most likely token;
//! - **perplexity** of the text under each.
//!
//! The default gate fails when the mean KL is above 0.01 (PWL's limit) or
//! top-1 agreement below 95% (PWL uses 97%; 8-bit matrix inputs alone move the
//! top choice at 2.5-4% of positions on SmolLM2-135M, as they do in llama.cpp's
//! own generation path, so 97% would fail llama.cpp itself). For scale: f16
//! against f32 cache is KL 7e-7, and Q4_0 against Q5_K_M files of Llama 3.2 1B
//! is KL 0.073 with 83% top-1 agreement (both measured with PWL); our integer
//! kernels against our float one are KL ~2e-3 with 96-97.5% agreement. A run is kept as rows of the k most likely tokens
//! and the mass of the rest, so a reference from another engine is a small
//! text file. Ported from PWL (`sdk/src/backends/webgpu/score.ts`).

use crate::infer::{Engine, VecKv};
use crate::model::Model;
use std::fmt;

/// A built-in text for the gate (prose, numbers, a little code and dialogue).
pub const GATE_TEXT: &str = include_str!("gate_text.txt");

/// Tokens kept per position by default.
pub const DEFAULT_K: usize = 32;

/// One position: the next token's k most likely ids (most likely first) with
/// their log-probabilities, the log of everything else's probability, and the
/// token that actually follows with its log-probability.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreRow {
    pub ids: Vec<u32>,
    pub logp: Vec<f64>,
    pub rest: f64,
    pub target: u32,
    pub target_logp: f64,
}

/// Softmax of `logits`, then the `k` largest (ties by lower id).
pub fn top_log_probs(logits: &[f32], k: usize, target: u32) -> ScoreRow {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
    let lse = max + logits.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let k = k.min(order.len());
    let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    if k < order.len() {
        order.select_nth_unstable_by(k, by_logit);
        order.truncate(k);
    }
    order.sort_by(by_logit);
    let logp: Vec<f64> = order.iter().map(|&i| logits[i as usize] as f64 - lse).collect();
    let top: f64 = logp.iter().map(|l| l.exp()).sum();
    ScoreRow {
        ids: order,
        logp,
        rest: (1.0 - top).max(1e-30).ln(),
        target,
        target_logp: logits.get(target as usize).map_or(f64::NEG_INFINITY, |&v| v as f64 - lse),
    }
}

/// KL(reference || test) at one position. Tokens both rows list are compared
/// one by one; every other token goes into one bucket per distribution. Merging
/// tokens can only lower the divergence, so this is a lower bound, close when
/// the bucket is small.
pub fn kl_divergence(reference: &ScoreRow, test: &ScoreRow) -> f64 {
    let (mut kl, mut p_in, mut q_in) = (0.0, 0.0, 0.0);
    for (id, &lp) in reference.ids.iter().zip(&reference.logp) {
        let Some(j) = test.ids.iter().position(|t| t == id) else { continue };
        let lq = test.logp[j];
        let p = lp.exp();
        kl += p * (lp - lq);
        p_in += p;
        q_in += lq.exp();
    }
    let (pb, qb) = ((1.0f64 - p_in).max(1e-12), (1.0f64 - q_in).max(1e-12));
    (kl + pb * (pb / qb).ln()).max(0.0)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub positions: usize,
    pub mean_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    /// The position with the largest KL divergence.
    pub worst: usize,
    /// Share of positions where both runs pick the same most likely token.
    pub top1: f64,
    pub ppl_ref: f64,
    pub ppl_test: f64,
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "KL mean {:.2e}, p99 {:.2e}, max {:.2e} (position {}); top-1 {:.1}% of {}; perplexity {:.3} -> {:.3}",
            self.mean_kl, self.p99_kl, self.max_kl, self.worst, 100.0 * self.top1, self.positions, self.ppl_ref, self.ppl_test
        )
    }
}

/// Compare a test run's rows with the reference's, position by position.
pub fn compare(reference: &[ScoreRow], test: &[ScoreRow]) -> Result<Summary, String> {
    let n = reference.len().min(test.len());
    if n == 0 {
        return Err("no positions to compare".into());
    }
    let mut kls = Vec::with_capacity(n);
    let (mut agree, mut nll_r, mut nll_t) = (0usize, 0.0, 0.0);
    for (i, (r, t)) in reference.iter().zip(test).enumerate() {
        if r.target != t.target {
            return Err(format!("position {i} scores different tokens ({} and {})", r.target, t.target));
        }
        kls.push(kl_divergence(r, t));
        agree += (r.ids.first() == t.ids.first()) as usize;
        nll_r -= r.target_logp;
        nll_t -= t.target_logp;
    }
    let worst = (0..n).max_by(|&a, &b| kls[a].total_cmp(&kls[b])).unwrap_or(0);
    let mut sorted = kls.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(Summary {
        positions: n,
        mean_kl: kls.iter().sum::<f64>() / n as f64,
        p99_kl: sorted[((0.99 * n as f64) as usize).min(n - 1)],
        max_kl: sorted[n - 1],
        worst,
        top1: agree as f64 / n as f64,
        ppl_ref: (nll_r / n as f64).exp(),
        ppl_test: (nll_t / n as f64).exp(),
    })
}

/// Pass/fail limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gate {
    pub max_mean_kl: f64,
    pub min_top1: f64,
}

impl Default for Gate {
    fn default() -> Self {
        Gate { max_mean_kl: 0.01, min_top1: 0.95 }
    }
}

impl Gate {
    /// Why `s` fails this gate (empty: it passes).
    pub fn failures(&self, s: &Summary) -> Vec<String> {
        let mut out = Vec::new();
        if !(s.mean_kl <= self.max_mean_kl) {
            out.push(format!("mean KL {:.2e} is above {:.2e}", s.mean_kl, self.max_mean_kl));
        }
        if !(s.top1 >= self.min_top1) {
            out.push(format!("top-1 agreement {:.1}% is below {:.1}%", 100.0 * s.top1, 100.0 * self.min_top1));
        }
        out
    }
}

/// Run `tokens` through `model` (with its current kernel) one at a time and
/// score each position's prediction of the token after it. Stops at the
/// model's context, or at a token outside its vocabulary.
pub fn score_tokens(model: &Model, tokens: &[u32], k: usize) -> Vec<ScoreRow> {
    score_tokens_with(model, tokens, k, crate::pool::Pool::default_threads())
}

/// `score_tokens` on `threads` threads (the result is the same for any number).
pub fn score_tokens_with(model: &Model, tokens: &[u32], k: usize, threads: usize) -> Vec<ScoreRow> {
    let mut engine = Engine::with_threads(model, threads);
    let mut kv = VecKv::new(model);
    let mut rows = Vec::with_capacity(tokens.len().saturating_sub(1));
    for (pos, pair) in tokens.windows(2).enumerate() {
        // Past the context or outside the vocabulary: the rows so far.
        if engine.forward(model, &mut kv, pair[0], pos, true).is_err() {
            break;
        }
        rows.push(top_log_probs(&engine.logits, k, pair[1]));
    }
    rows
}

/// Scores as text: `tokens` and one `row` line per position (lines starting
/// with `#` are comments). A row is `row TARGET TARGET_LOGP REST ID:LOGP ...`.
pub fn write_scores(header: &str, tokens: &[u32], rows: &[ScoreRow]) -> String {
    let mut s = String::new();
    for line in header.lines() {
        s.push_str("# ");
        s.push_str(line);
        s.push('\n');
    }
    s.push_str("tokens");
    for t in tokens {
        s.push_str(&format!(" {t}"));
    }
    s.push('\n');
    for r in rows {
        s.push_str(&format!("row {} {} {}", r.target, r.target_logp, r.rest));
        for (id, lp) in r.ids.iter().zip(&r.logp) {
            s.push_str(&format!(" {id}:{lp}"));
        }
        s.push('\n');
    }
    s
}

/// The tokens and rows of `write_scores` text.
pub fn read_scores(text: &str) -> Result<(Vec<u32>, Vec<ScoreRow>), String> {
    let (mut tokens, mut rows) = (Vec::new(), Vec::new());
    let num = |s: &str, line: usize| -> Result<f64, String> {
        match s {
            "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
            _ => s.parse().map_err(|_| format!("line {line}: `{s}` is not a number")),
        }
    };
    let id = |s: &str, line: usize| -> Result<u32, String> { s.parse().map_err(|_| format!("line {line}: `{s}` is not a token id")) };
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        let mut f = line.split_whitespace();
        match f.next() {
            None => {}
            Some(c) if c.starts_with('#') => {}
            Some("tokens") => tokens = f.map(|t| id(t, n)).collect::<Result<_, _>>()?,
            Some("row") => {
                let (Some(t), Some(tl), Some(rest)) = (f.next(), f.next(), f.next()) else {
                    return Err(format!("line {n}: a row needs a target, its log-probability and the rest"));
                };
                let (mut ids, mut logp) = (Vec::new(), Vec::new());
                for pair in f {
                    let (a, b) = pair.split_once(':').ok_or_else(|| format!("line {n}: `{pair}` is not ID:LOGP"))?;
                    ids.push(id(a, n)?);
                    logp.push(num(b, n)?);
                }
                rows.push(ScoreRow { ids, logp, rest: num(rest, n)?, target: id(t, n)?, target_logp: num(tl, n)? });
            }
            Some(other) => return Err(format!("line {n}: unknown line `{other}`")),
        }
    }
    Ok((tokens, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_runs_have_zero_divergence() {
        let logits: Vec<f32> = (0..100).map(|i| ((i * 37) % 23) as f32 * 0.3).collect();
        let a = top_log_probs(&logits, 8, 5);
        let s = compare(&[a.clone()], &[a.clone()]).unwrap();
        assert!(s.mean_kl < 1e-12 && s.top1 == 1.0 && (s.ppl_ref - s.ppl_test).abs() < 1e-12);
        assert_eq!(a.ids.len(), 8);
        assert!(a.logp.windows(2).all(|w| w[0] >= w[1]));
        let total: f64 = a.logp.iter().map(|l| l.exp()).sum::<f64>() + a.rest.exp();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn divergence_matches_the_exact_value_when_k_covers_everything() {
        let p = [2.0f32, 1.0, 0.5, -1.0];
        let q = [1.5f32, 1.2, 0.4, -0.5];
        let (a, b) = (top_log_probs(&p, 4, 0), top_log_probs(&q, 4, 0));
        let soft = |v: &[f32]| {
            let s: f64 = v.iter().map(|&x| (x as f64).exp()).sum();
            v.iter().map(|&x| (x as f64).exp() / s).collect::<Vec<_>>()
        };
        let (pp, qq) = (soft(&p), soft(&q));
        let exact: f64 = pp.iter().zip(&qq).map(|(a, b)| a * (a / b).ln()).sum();
        assert!((kl_divergence(&a, &b) - exact).abs() < 1e-9);
        let s = compare(&[a], &[b]).unwrap();
        assert_eq!(s.top1, 1.0);
        assert!(Gate::default().failures(&s).len() == 1); // KL ~0.03: above 0.01
    }

    #[test]
    fn scores_survive_a_round_trip_through_text() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.7).sin()).collect();
        let rows = vec![top_log_probs(&logits, 5, 3), top_log_probs(&logits, 5, 49)];
        let text = write_scores("test\nsecond line", &[7, 3, 49], &rows);
        let (tokens, back) = read_scores(&text).unwrap();
        assert_eq!(tokens, vec![7, 3, 49]);
        assert_eq!(back, rows);
    }
}
