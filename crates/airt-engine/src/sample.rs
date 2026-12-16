//! Choosing the next token from the logits (ported from PWL's `sampler.ts`).
//!
//! Without settings the best logit is taken. With them, in this order:
//!
//!   1. penalties: tokens among the last `repeat_last_n`: a positive logit is
//!      divided by `repeat_penalty` and a negative one multiplied; then
//!      `frequency_penalty` per occurrence and `presence_penalty` once are
//!      taken off;
//!   2. a grammar: tokens it does not allow are out (`allowed`, a bitset);
//!   3. `top_k`: the K best logits stay;
//!   4. `top_p`: the fewest of them whose probabilities reach P stay;
//!   5. `min_p`: those with at least min_p of the best one's probability stay;
//!   6. `temperature`: the logits left are divided by it;
//!   7. the draw: one token by its probability, from a seeded generator.
//!
//! Steps 4 and 5 read probabilities at temperature 1: the temperature comes
//! last, as llama.cpp applies them, so the same settings mean the same thing
//! in both. A temperature of 0 takes the best logit left after steps 1 and 2.
//! The generator is PWL's (mulberry32), so a seed gives the same draws.

use crate::expf::exp_f32;
use std::collections::HashMap;
use std::fmt;

/// Tokens this far below the best logit (times the temperature, above 1) are
/// left out: together they weigh less than a sum of probabilities registers.
const FLOOR: f32 = 35.0;
/// Tokens within this of the best logit are sorted at once; the others only
/// when a filter reaches them.
const NEAR: f32 = 12.0;

/// Sampling settings; the defaults change nothing (the best token).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0: the best token. Above 0: a draw, flatter the higher it is.
    pub temperature: f32,
    /// Keep the K most likely tokens; 0: all.
    pub top_k: usize,
    /// Keep the most likely tokens whose probabilities add up to this; 1: all.
    pub top_p: f32,
    /// Keep tokens at least this likely relative to the best; 0: all.
    pub min_p: f32,
    /// Above 1 makes tokens already written less likely; 1: off.
    pub repeat_penalty: f32,
    /// How many of the last tokens the penalties look at; `None`: all of them.
    pub repeat_last_n: Option<usize>,
    /// Taken off a token's logit for each time it was written.
    pub frequency_penalty: f32,
    /// Taken off a token's logit if it was written at all.
    pub presence_penalty: f32,
    /// The same seed, prompt and settings give the same text.
    pub seed: u32,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: Some(64),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingError(String);

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SamplingError {}

impl Sampling {
    /// An error naming the first setting out of range.
    pub fn check(&self) -> Result<(), SamplingError> {
        let bad = |name: &str, v: f32, want: &str| Err(SamplingError(format!("sampling: {name} is {v}; it must be {want}")));
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return bad("temperature", self.temperature, "a number, 0 or above");
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad("top_p", self.top_p, "above 0 and at most 1");
        }
        if !(self.min_p >= 0.0 && self.min_p < 1.0) {
            return bad("min_p", self.min_p, "at least 0 and below 1");
        }
        if !(self.repeat_penalty.is_finite() && self.repeat_penalty > 0.0) {
            return bad("repeat_penalty", self.repeat_penalty, "above 0");
        }
        if !self.frequency_penalty.is_finite() {
            return bad("frequency_penalty", self.frequency_penalty, "a number");
        }
        if !self.presence_penalty.is_finite() {
            return bad("presence_penalty", self.presence_penalty, "a number");
        }
        Ok(())
    }

    /// Whether these settings can choose another token than the best one.
    pub fn active(&self) -> bool {
        self.temperature > 0.0 || self.repeat_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0
    }
}

/// The tokens a draw is made from and their probabilities (adding up to 1).
#[derive(Debug, Clone, PartialEq)]
pub struct Candidates {
    pub ids: Vec<u32>,
    pub probs: Vec<f64>,
}

pub struct Sampler {
    s: Sampling,
    state: u32,
    lg: Vec<f32>,
}

impl Sampler {
    /// A sampler; panics on settings out of range (check them with `Sampling::check`).
    pub fn with(s: Sampling) -> Self {
        if let Err(e) = s.check() {
            panic!("{e}");
        }
        Sampler { s, state: s.seed, lg: Vec::new() }
    }

    /// Temperature and top-p only (the daemon's older settings).
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self::with(Sampling { temperature, top_p: if top_p > 0.0 && top_p <= 1.0 { top_p } else { 1.0 }, seed: seed as u32, ..Sampling::default() })
    }

    pub fn settings(&self) -> &Sampling {
        &self.s
    }

    /// mulberry32: a number in [0, 1).
    fn random(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        (t ^ (t >> 14)) as f64 / 4_294_967_296.0
    }

    /// The logits with the penalties for `history` (oldest first) applied.
    fn penalized<'a>(&'a mut self, logits: &'a [f32], history: &[u32]) -> &'a [f32] {
        let s = self.s;
        if s.repeat_penalty == 1.0 && s.frequency_penalty == 0.0 && s.presence_penalty == 0.0 {
            return logits;
        }
        let from = s.repeat_last_n.map_or(0, |n| history.len().saturating_sub(n));
        if from >= history.len() {
            return logits;
        }
        let mut count: HashMap<u32, u32> = HashMap::new();
        for &id in &history[from..] {
            if (id as usize) < logits.len() {
                *count.entry(id).or_default() += 1;
            }
        }
        self.lg.clear();
        self.lg.extend_from_slice(logits);
        for (&id, &n) in &count {
            let v = self.lg[id as usize];
            let v = if v <= 0.0 { v * s.repeat_penalty } else { v / s.repeat_penalty };
            self.lg[id as usize] = v - n as f32 * s.frequency_penalty - s.presence_penalty;
        }
        &self.lg
    }

    /// What the coming token is drawn from. `allowed` is a grammar's bitset
    /// (bit `id & 31` of word `id >> 5`); `None` allows every token. `None`
    /// is returned when no token is allowed.
    pub fn candidates(&mut self, logits: &[f32], history: &[u32], allowed: Option<&[u32]>) -> Option<Candidates> {
        let s = self.s;
        let lg = self.penalized(logits, history);
        let ok = |i: usize| allowed.is_none_or(|a| a.get(i >> 5).is_some_and(|w| (w >> (i & 31)) & 1 == 1));
        let mut best = None;
        let mut max = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > max && ok(i) {
                max = v;
                best = Some(i as u32);
            }
        }
        let best = best?;
        let t = s.temperature;
        if t <= 0.0 {
            return Some(Candidates { ids: vec![best], probs: vec![1.0] });
        }

        // Sort only the tokens near the best; the far ones (a thousandth of the
        // weight or less) stay in id order behind them unless a filter reaches them.
        let scale = t.max(1.0);
        let (floor, near) = (max - FLOOR * scale, max - NEAR * scale);
        let (mut ids, mut far) = (Vec::new(), Vec::new());
        for (i, &v) in lg.iter().enumerate() {
            if v < floor || !ok(i) {
                continue;
            }
            if v >= near {
                ids.push(i as u32);
            } else {
                far.push(i as u32);
            }
        }
        let order = |a: &u32, b: &u32| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b));
        ids.sort_by(order);
        let mut far_sorted = false;
        let w = |i: u32| exp_f32(lg[i as usize] - max) as f64;

        if s.top_k > 0 {
            if s.top_k > ids.len() && !far.is_empty() {
                far.sort_by(order);
                let take = (s.top_k - ids.len()).min(far.len());
                ids.extend_from_slice(&far[..take]);
            } else {
                ids.truncate(s.top_k);
            }
            far.clear();
        }
        if s.top_p < 1.0 {
            let sum: f64 = ids.iter().chain(&far).map(|&i| w(i)).sum();
            let (mut acc, mut keep) = (0.0, None);
            for (k, &i) in ids.iter().enumerate() {
                acc += w(i) / sum;
                if acc >= s.top_p as f64 {
                    keep = Some(k + 1);
                    break;
                }
            }
            if keep.is_none() && !far.is_empty() {
                if !far_sorted {
                    far.sort_by(order);
                    far_sorted = true;
                }
                let n = ids.len();
                ids.append(&mut far);
                for k in n..ids.len() {
                    acc += w(ids[k]) / sum;
                    if acc >= s.top_p as f64 {
                        keep = Some(k + 1);
                        break;
                    }
                }
            }
            if let Some(k) = keep {
                ids.truncate(k);
            }
            far.clear();
        }
        let _ = far_sorted;
        if s.min_p > 0.0 {
            let least = max + s.min_p.ln();
            let first = ids.first().copied();
            ids.retain(|&i| Some(i) == first || lg[i as usize] >= least);
            if least < near {
                ids.extend(far.iter().filter(|&&i| lg[i as usize] >= least));
            }
            far.clear();
        }
        ids.append(&mut far);
        let weights: Vec<f64> = ids.iter().map(|&i| exp_f32((lg[i as usize] - max) / t) as f64).collect();
        let total: f64 = weights.iter().sum();
        Some(Candidates { ids, probs: weights.iter().map(|x| x / total).collect() })
    }

    /// One of the candidates, by its probability.
    pub fn draw(&mut self, c: &Candidates) -> u32 {
        if c.ids.len() == 1 {
            return c.ids[0];
        }
        let r = self.random();
        let mut acc = 0.0;
        for (&id, &p) in c.ids.iter().zip(&c.probs) {
            acc += p;
            if r < acc {
                return id;
            }
        }
        *c.ids.last().expect("candidates are never empty")
    }

    /// The coming token: `history` is the prompt and what was written (for
    /// the penalties), `allowed` a grammar's bitset. Falls back to the best
    /// logit when no token is allowed.
    pub fn pick(&mut self, logits: &[f32], history: &[u32], allowed: Option<&[u32]>) -> u32 {
        match self.candidates(logits, history, allowed) {
            Some(c) => self.draw(&c),
            None => logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32,
        }
    }
}

/// Text held back for stop strings: with `text` written so far and `emitted`
/// bytes of it already given out, where the text ends (`stop_at`, the start
/// of the first stop string) and how far it can be given out (`safe`)
/// without giving out the start of a stop string the next tokens may finish.
/// Byte offsets, on character boundaries.
pub fn stop_scan(text: &str, emitted: usize, stops: &[&str]) -> (Option<usize>, usize) {
    let longest = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut from = emitted.saturating_sub(longest.saturating_sub(1)).min(text.len());
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    let stop_at = stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text[from..].find(s).map(|k| from + k)).min();
    if let Some(at) = stop_at {
        return (Some(at), emitted.max(at));
    }
    let mut hold = 0;
    for s in stops {
        for n in (1..s.len().min(text.len() + 1)).rev() {
            if n <= hold {
                break;
            }
            if s.is_char_boundary(n) && text.ends_with(&s[..n]) {
                hold = n;
                break;
            }
        }
    }
    (None, emitted.max(text.len() - hold))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits() -> Vec<f32> {
        vec![1.0, 3.0, 2.5, -1.0, 0.0, 2.9]
    }

    #[test]
    fn greedy_takes_the_best_and_respects_the_grammar() {
        let mut s = Sampler::with(Sampling::default());
        assert_eq!(s.pick(&logits(), &[], None), 1);
        let allowed = [0b100100u32]; // tokens 2 and 5
        assert_eq!(s.pick(&logits(), &[], Some(&allowed)), 5);
        assert_eq!(s.candidates(&logits(), &[], Some(&[0])), None);
    }

    #[test]
    fn penalties_move_repeated_tokens_down() {
        let mut s = Sampler::with(Sampling { repeat_penalty: 2.0, ..Sampling::default() });
        assert_eq!(s.pick(&logits(), &[1], None), 5); // 3.0 / 2 = 1.5 < 2.9
        let mut s = Sampler::with(Sampling { presence_penalty: 0.5, frequency_penalty: 0.1, ..Sampling::default() });
        assert_eq!(s.pick(&logits(), &[1, 1], None), 5); // 3.0 - 0.2 - 0.5 = 2.3
        let mut s = Sampler::with(Sampling { repeat_penalty: 2.0, repeat_last_n: Some(1), ..Sampling::default() });
        assert_eq!(s.pick(&logits(), &[1, 4], None), 1); // token 1 is out of the window
    }

    #[test]
    fn filters_cut_as_documented() {
        let base = Sampling { temperature: 1.0, ..Sampling::default() };
        let mut s = Sampler::with(Sampling { top_k: 2, ..base });
        assert_eq!(s.candidates(&logits(), &[], None).unwrap().ids, vec![1, 5]);
        let mut s = Sampler::with(Sampling { top_p: 0.4, ..base });
        assert_eq!(s.candidates(&logits(), &[], None).unwrap().ids, vec![1, 5]);
        let mut s = Sampler::with(Sampling { min_p: 0.5, ..base });
        assert_eq!(s.candidates(&logits(), &[], None).unwrap().ids, vec![1, 5, 2]);
        let c = Sampler::with(base).candidates(&logits(), &[], None).unwrap();
        assert_eq!(c.ids.len(), 6);
        assert!((c.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_seed_repeats_its_draws_and_they_follow_the_probabilities() {
        let st = Sampling { temperature: 1.0, seed: 42, ..Sampling::default() };
        let draws = |n: usize| {
            let mut s = Sampler::with(st);
            (0..n).map(|_| s.pick(&logits(), &[], None)).collect::<Vec<_>>()
        };
        assert_eq!(draws(50), draws(50));
        let all = draws(20000);
        let c = Sampler::with(st).candidates(&logits(), &[], None).unwrap();
        for (&id, &p) in c.ids.iter().zip(&c.probs) {
            let got = all.iter().filter(|&&t| t == id).count() as f64 / all.len() as f64;
            assert!((got - p).abs() < 0.02, "token {id}: {got} vs {p}");
        }
    }

    #[test]
    fn mulberry32_matches_pwl() {
        // PWL's generator(1) under Node: the first three numbers, times 2^32.
        let mut s = Sampler::with(Sampling { seed: 1, ..Sampling::default() });
        let got: Vec<u64> = (0..3).map(|_| (s.random() * 4_294_967_296.0) as u64).collect();
        assert_eq!(got, vec![2_693_262_067, 11_749_833, 2_265_367_787]);
    }

    #[test]
    fn stop_strings_end_the_text_and_hold_back_their_start() {
        assert_eq!(stop_scan("Hello END more", 0, &["END"]), (Some(6), 6));
        assert_eq!(stop_scan("Hello EN", 0, &["END"]), (None, 6));
        assert_eq!(stop_scan("Hello there", 3, &["END"]), (None, 11));
        assert_eq!(stop_scan("aé ", 0, &["é c"]), (None, 1));
        assert_eq!(stop_scan("aé b", 0, &["é c"]), (None, 5));
    }
}
