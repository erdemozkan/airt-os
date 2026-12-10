//! Byte-pair-encoding tokenizer driven by the vocabulary inside a GGUF file
//! (`tokenizer.ggml.model = "gpt2"`: SmolLM2, Qwen and other GPT-2 style
//! vocabularies).
//!
//! Text is first cut into words by the model family's rule (llama.cpp's
//! "pre-tokenizer" regexes, written out by hand here), each word's bytes are
//! mapped to GPT-2's printable alphabet, and adjacent symbols are merged in
//! the order of the file's merge list. Letters, digits and white space are
//! classified with Rust's `char` methods, which differ from the Unicode
//! categories llama.cpp uses for a few rare characters.

use crate::gguf::{GgufHeader, GgufValue};
use crate::model::ModelError;
use std::collections::HashMap;

pub type TokenId = u32;

/// GGUF token types that are matched literally in text and never split.
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

/// Words longer than this many bytes are merged with a queue (`bpe_long`)
/// rather than by rounds, which take time quadratic in the length.
const LONG_WORD: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pre {
    /// GPT-2's rule (also "default").
    Gpt2,
    /// GPT-2's rule after every digit is cut off on its own.
    Smollm,
    /// Qwen2 and Qwen3.
    Qwen2,
    /// Llama 3 ("llama-bpe"): Qwen2's rule with numbers in runs of up to three digits.
    Llama3,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    control: Vec<bool>,
    ids: HashMap<String, TokenId>,
    /// "left right" -> rank in the merge list (lower merges first).
    ranks: HashMap<String, u32>,
    /// Literal tokens by first character, longest first.
    specials: HashMap<char, Vec<(String, TokenId)>>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre: Pre,
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub chat_template: Option<String>,
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// GPT-2's byte alphabet: printable Latin-1 bytes stand for themselves, the rest move to U+0100 and up.
fn byte_alphabet() -> [char; 256] {
    let printable = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    table
}

/// Length in chars of a GPT-2 contraction ('s 't 're 've 'm 'll 'd) at the start of `s`, if any.
fn contraction(s: &[char], any_case: bool) -> Option<usize> {
    if s.first() != Some(&'\'') {
        return None;
    }
    let at = |i: usize| s.get(i).map(|c| if any_case { c.to_ascii_lowercase() } else { *c });
    match (at(1), at(2)) {
        (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => Some(3),
        (Some('s' | 't' | 'm' | 'd'), _) => Some(2),
        _ => None,
    }
}

/// How many chars from the start of `s` satisfy `f`.
fn run(s: &[char], f: fn(char) -> bool) -> usize {
    s.iter().take_while(|c| f(**c)).count()
}

/// `\s+(?!\S)`: a white-space run, minus its last char when a non-space follows.
fn trailing_space(s: &[char]) -> Option<usize> {
    let n = run(s, is_space);
    let keep = if n < s.len() { n.saturating_sub(1) } else { n };
    (keep > 0).then_some(keep)
}

/// One match of GPT-2's word rule at the start of `s`: its length in chars.
fn gpt2_match(s: &[char]) -> Option<usize> {
    if let Some(n) = contraction(s, false) {
        return Some(n);
    }
    let lead = usize::from(s.first() == Some(&' '));
    for class in [is_letter as fn(char) -> bool, is_number, is_other] {
        let n = run(&s[lead..], class);
        if n > 0 {
            return Some(lead + n);
        }
    }
    trailing_space(s)
}

/// One match of Qwen2's word rule at the start of `s` (numbers one digit at a time).
fn qwen2_match(s: &[char]) -> Option<usize> {
    qwen_like_match(s, 1)
}

/// One match of Llama 3's word rule: Qwen2's, with numbers in runs of up to three digits.
fn llama3_match(s: &[char]) -> Option<usize> {
    qwen_like_match(s, 3)
}

fn qwen_like_match(s: &[char], max_digits: usize) -> Option<usize> {
    if let Some(n) = contraction(s, true) {
        return Some(n);
    }
    let c = *s.first()?;
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if c != '\r' && c != '\n' && !is_letter(c) && !is_number(c) {
        let n = run(&s[1..], is_letter);
        if n > 0 {
            return Some(1 + n);
        }
    }
    let n = run(s, is_letter);
    if n > 0 {
        return Some(n);
    }
    if is_number(c) {
        return Some(run(&s[..s.len().min(max_digits)], is_number));
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    let lead = usize::from(c == ' ');
    let n = run(&s[lead..], is_other);
    if n > 0 {
        let end = lead + n;
        return Some(end + run(&s[end..], |c| c == '\r' || c == '\n'));
    }
    // \s*[\r\n]+ : the white-space run up to its last line break
    let spaces = run(s, is_space);
    if let Some(last) = s[..spaces].iter().rposition(|c| *c == '\r' || *c == '\n') {
        return Some(last + 1);
    }
    trailing_space(s).or((spaces > 0).then_some(spaces))
}

/// Cut `s` into matches of `rule`; chars no match covers become pieces of their own.
fn split_by(s: &[char], rule: fn(&[char]) -> Option<usize>, out: &mut Vec<String>) {
    let mut i = 0;
    let mut gap = String::new();
    while i < s.len() {
        match rule(&s[i..]) {
            Some(n) if n > 0 => {
                if !gap.is_empty() {
                    out.push(std::mem::take(&mut gap));
                }
                out.push(s[i..i + n].iter().collect());
                i += n;
            }
            _ => {
                gap.push(s[i]);
                i += 1;
            }
        }
    }
    if !gap.is_empty() {
        out.push(gap);
    }
}

impl Tokenizer {
    pub fn from_gguf(header: &GgufHeader) -> Result<Self, ModelError> {
        let get = |k: &str| header.metadata.get(k);
        let kind = get("tokenizer.ggml.model").and_then(GgufValue::as_str).unwrap_or("");
        if kind != "gpt2" {
            return Err(ModelError::Unsupported(format!("tokenizer type `{kind}`; only GPT-2 style byte-pair encoding is supported")));
        }
        let strings = |k: &str| -> Result<Vec<String>, ModelError> {
            let arr = get(k).and_then(GgufValue::as_array).ok_or_else(|| ModelError::Missing(k.to_string()))?;
            Ok(arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i64> = get("tokenizer.ggml.token_type")
            .and_then(GgufValue::numbers)
            .map(|a| a.map(|v| match v { GgufValue::I32(t) => t as i64, other => other.as_usize().unwrap_or(1) as i64 }).collect())
            .unwrap_or_default();
        let pre = match get("tokenizer.ggml.pre").and_then(GgufValue::as_str).unwrap_or("default") {
            "smollm" => Pre::Smollm,
            "qwen2" => Pre::Qwen2,
            "llama-bpe" | "llama3" => Pre::Llama3,
            _ => Pre::Gpt2,
        };

        let mut ids = HashMap::with_capacity(tokens.len());
        let mut specials: HashMap<char, Vec<(String, TokenId)>> = HashMap::new();
        let mut control = vec![false; tokens.len()];
        for (i, t) in tokens.iter().enumerate() {
            ids.insert(t.clone(), i as TokenId);
            let ty = types.get(i).copied().unwrap_or(1);
            control[i] = ty == TOKEN_TYPE_CONTROL;
            if (ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED) && !t.is_empty() {
                specials.entry(t.chars().next().unwrap()).or_default().push((t.clone(), i as TokenId));
            }
        }
        for list in specials.values_mut() {
            list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        let ranks = merges.into_iter().enumerate().map(|(i, m)| (m, i as u32)).collect();
        let byte_to_char = byte_alphabet();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let id = |k: &str| get(k).and_then(GgufValue::as_usize).map(|v| v as TokenId);
        Ok(Self {
            tokens,
            control,
            ids,
            ranks,
            specials,
            byte_to_char,
            char_to_byte,
            pre,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            chat_template: get("tokenizer.chat_template").and_then(GgufValue::as_str).map(str::to_string),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The id of a token given its exact text (for example `<|im_end|>`).
    pub fn id_of(&self, text: &str) -> Option<TokenId> {
        self.ids.get(text).copied()
    }

    /// Whether `id` is a control token (a marker such as `<|im_start|>`, not text).
    pub fn is_control(&self, id: TokenId) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    fn words(&self, text: &str, out: &mut Vec<String>) {
        let chars: Vec<char> = text.chars().collect();
        match self.pre {
            Pre::Qwen2 => split_by(&chars, qwen2_match, out),
            Pre::Llama3 => split_by(&chars, llama3_match, out),
            Pre::Gpt2 => split_by(&chars, gpt2_match, out),
            Pre::Smollm => {
                // Every digit stands alone; the GPT-2 rule cuts what lies between them.
                let mut start = 0;
                for (i, &c) in chars.iter().enumerate() {
                    if is_number(c) {
                        split_by(&chars[start..i], gpt2_match, out);
                        out.push(c.to_string());
                        start = i + 1;
                    }
                }
                split_by(&chars[start..], gpt2_match, out);
            }
        }
    }

    fn bpe(&self, word: &str, out: &mut Vec<TokenId>) {
        if word.len() > LONG_WORD {
            self.bpe_long(word, out);
        } else {
            self.bpe_rounds(word, out);
        }
    }

    /// The symbols' ids, in order.
    fn ids_of<'s>(&self, syms: impl Iterator<Item = &'s str>, out: &mut Vec<TokenId>) {
        for s in syms {
            match self.ids.get(s) {
                Some(&id) => out.push(id),
                // A symbol the vocabulary lacks: fall back to its single characters.
                None => out.extend(s.chars().filter_map(|c| self.ids.get(c.encode_utf8(&mut [0; 4]) as &str).copied())),
            }
        }
    }

    /// The rank of merging `left` and `right`, if the merge list has it.
    fn rank(&self, key: &mut String, left: &str, right: &str) -> Option<u32> {
        key.clear();
        key.push_str(left);
        key.push(' ');
        key.push_str(right);
        self.ranks.get(key.as_str()).copied()
    }

    /// BPE with a queue of candidate merges, lowest rank first and leftmost
    /// first among equals: n log n in the word's length. With a merge list
    /// in which every merge ranks below the merges that build on its result
    /// (as BPE training produces), the merges happen in the order of
    /// `bpe_rounds` and the result is the same.
    fn bpe_long(&self, word: &str, out: &mut Vec<TokenId>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        const NONE: usize = usize::MAX;
        let mut syms: Vec<String> = word.bytes().map(|b| self.byte_to_char[b as usize].to_string()).collect();
        let n = syms.len();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { NONE } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut key = String::new();
        let mut queue = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let Some(r) = self.rank(&mut key, &syms[i], &syms[i + 1]) {
                queue.push(Reverse((r, i)));
            }
        }
        while let Some(Reverse((r, i))) = queue.pop() {
            let j = next[i];
            // Stale: the symbol was merged into its left neighbour, or its pair changed.
            if !alive[i] || j == NONE || self.rank(&mut key, &syms[i], &syms[j]) != Some(r) {
                continue;
            }
            let right = std::mem::take(&mut syms[j]);
            syms[i].push_str(&right);
            alive[j] = false;
            next[i] = next[j];
            if next[j] != NONE {
                prev[next[j]] = i;
            }
            if prev[i] != NONE {
                if let Some(r) = self.rank(&mut key, &syms[prev[i]], &syms[i]) {
                    queue.push(Reverse((r, prev[i])));
                }
            }
            if next[i] != NONE {
                if let Some(r) = self.rank(&mut key, &syms[i], &syms[next[i]]) {
                    queue.push(Reverse((r, i)));
                }
            }
        }
        let kept = (0..n).filter(|&i| alive[i]).map(|i| syms[i].as_str());
        self.ids_of(kept, out);
    }

    /// BPE by rounds: each round merges every occurrence of the lowest-ranked
    /// pair, left to right. Quadratic in the word's length.
    fn bpe_rounds(&self, word: &str, out: &mut Vec<TokenId>) {
        let mut syms: Vec<String> = word.bytes().map(|b| self.byte_to_char[b as usize].to_string()).collect();
        let mut key = String::new();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                key.clear();
                key.push_str(&syms[i]);
                key.push(' ');
                key.push_str(&syms[i + 1]);
                if let Some(&r) = self.ranks.get(&key) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let (left, right) = (syms[at].clone(), syms[at + 1].clone());
            let mut merged = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == left && syms[i + 1] == right {
                    merged.push(format!("{left}{right}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut syms[i]));
                    i += 1;
                }
            }
            syms = merged;
        }
        self.ids_of(syms.iter().map(String::as_str), out);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut words = Vec::new();
        self.words(text, &mut words);
        for w in &words {
            self.bpe(w, out);
        }
    }

    /// Text to token ids. With `parse_special`, markers such as `<|im_start|>` become their own tokens.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::new();
        if !parse_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut plain_from = 0;
        let mut i = 0;
        while i < text.len() {
            let c = text[i..].chars().next().unwrap();
            let hit = self.specials.get(&c).and_then(|list| list.iter().find(|(t, _)| text[i..].starts_with(t.as_str())));
            if let Some((t, id)) = hit {
                self.encode_plain(&text[plain_from..i], &mut out);
                out.push(*id);
                i += t.len();
                plain_from = i;
            } else {
                i += c.len_utf8();
            }
        }
        self.encode_plain(&text[plain_from..], &mut out);
        out
    }

    /// The bytes a token stands for (control tokens give their marker text).
    pub fn token_bytes(&self, id: TokenId, out: &mut Vec<u8>) {
        let Some(t) = self.tokens.get(id as usize) else { return };
        if self.is_control(id) {
            out.extend_from_slice(t.as_bytes());
            return;
        }
        for c in t.chars() {
            match self.char_to_byte.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
    }

    /// Token ids back to text; control tokens are left out unless `show_control`.
    pub fn decode(&self, ids: &[TokenId], show_control: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if show_control || !self.is_control(id) {
                self.token_bytes(id, &mut bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a stream of token bytes into text, holding back a character that is not complete yet.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Add bytes; returns the text that is complete so far (possibly empty).
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // An incomplete character at the end waits; anything else broken is replaced below.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }

    /// What is left when the stream ends.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(rule: fn(&[char]) -> Option<usize>, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        split_by(&chars, rule, &mut out);
        out
    }

    #[test]
    fn gpt2_rule_splits_like_the_regex() {
        assert_eq!(pieces(gpt2_match, "Hello world"), ["Hello", " world"]);
        assert_eq!(pieces(gpt2_match, "a  b"), ["a", " ", " b"]);
        assert_eq!(pieces(gpt2_match, "it's 42!"), ["it", "'s", " 42", "!"]);
        assert_eq!(pieces(gpt2_match, "x\ny"), ["x", "\n", "y"]);
        assert_eq!(pieces(gpt2_match, "end  "), ["end", "  "]);
    }

    #[test]
    fn llama3_rule_groups_digits_by_three() {
        assert_eq!(pieces(llama3_match, "In 1234567 ways"), ["In", " ", "123", "456", "7", " ways"]);
        assert_eq!(pieces(llama3_match, "I'm 42!"), ["I", "'m", " ", "42", "!"]);
    }

    #[test]
    fn qwen2_rule_splits_like_the_regex() {
        assert_eq!(pieces(qwen2_match, "Hello world 42"), ["Hello", " world", " ", "4", "2"]);
        assert_eq!(pieces(qwen2_match, "a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(pieces(qwen2_match, "I'M ok."), ["I", "'M", " ok", "."]);
        assert_eq!(pieces(qwen2_match, "x  \n y"), ["x", "  \n", " y"]);
    }

    #[test]
    fn byte_alphabet_matches_gpt2() {
        let t = byte_alphabet();
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b' ' as usize], '\u{120}');
        assert_eq!(t[b'\n' as usize], '\u{10a}');
        assert_eq!(t[0xad], '\u{143}');
    }

    /// The tokenizers of the test models that are present (dist/cache/models).
    fn test_tokenizers() -> Vec<(String, Tokenizer)> {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/cache/models");
        let mut out = Vec::new();
        for file in ["SmolLM2-135M-Instruct-Q8_0.gguf", "Qwen3-0.6B-Q8_0.gguf", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"] {
            let path = dir.join(file);
            let Ok(w) = crate::weights::Weights::open(&path) else {
                eprintln!("skipped: no {}", path.display());
                continue;
            };
            let header = GgufHeader::parse(w.as_bytes()).unwrap();
            out.push((file.to_string(), Tokenizer::from_gguf(&header).unwrap()));
        }
        out
    }

    /// Text of many kinds: prose, code, numbers, other scripts, runs of one
    /// character and long words of every length up to a few thousand bytes.
    fn varied_text() -> String {
        let mut s = String::from(crate::quality::GATE_TEXT);
        s.push_str("\nfn main() {\n    let x: Vec<u8> = vec![1, 2, 3]; // comment\n}\n\tTabs\r\nCRLF  double  spaces 3.14159 1e-9 0x1F $100,000.00\n");
        s.push_str("Ünïcödé, 日本語のテキスト, русский текст, العربية, emoji 😀🎉 and mixed: naïve café résumé.\n");
        s.push_str("I'm we'll they've she'd IT'S DON'T ''quoted'' ``tick`` --dash-- ... !!! ??? <|im_start|> <tag attr=\"v\">\n");
        let palette: Vec<char> = "aaaaeeeiioutnsrhldcmfpgwybvkxjqzAEIOTNS0123456789 .,;:'\"!?-_()[]{}<>/\\|@#$%^&*+=~`\n\téüñ日本😀".chars().collect();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for _ in 0..20_000 {
            s.push(palette[rnd(palette.len())]);
        }
        let letters: Vec<char> = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".chars().collect();
        for len in [100, 255, 256, 257, 300, 512, 1000, 3000] {
            s.push(' ');
            for _ in 0..len {
                s.push(letters[rnd(letters.len())]);
            }
        }
        for unit in ["a", "ab", "the", "ing", "0", "x9", "é", "日", "!", ".", " ", "\n", "=-"] {
            s.push(' ');
            s.push_str(&unit.repeat(1500));
        }
        s.push_str(" aGVsbG8gd29ybGQgdGhpcyBpcyBiYXNlNjQgdGV4dCB0aGF0IGdvZXMgb24gYW5kIG9u".repeat(20).as_str());
        s.push_str(" https://example.com/a/very/long/path?with=query&and=more&params=1234567890#fragment".repeat(10).as_str());
        s
    }

    #[test]
    fn the_queue_merges_exactly_as_the_rounds_do() {
        let text = varied_text();
        for (file, tok) in test_tokenizers() {
            let mut words = Vec::new();
            tok.words(&text, &mut words);
            let mut long_words = 0;
            for w in &words {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                tok.bpe_rounds(w, &mut a);
                tok.bpe_long(w, &mut b);
                assert_eq!(a, b, "{file}: the word {w:?}");
                long_words += (w.len() > LONG_WORD) as usize;
            }
            assert!(long_words >= 10, "{file}: {long_words} long words");
        }
    }

    #[test]
    fn a_very_long_word_encodes_quickly() {
        for (file, tok) in test_tokenizers() {
            let word: String = (0..200_000).map(|i| (b'a' + (i * 7 % 26) as u8) as char).collect();
            let t = std::time::Instant::now();
            let ids = tok.encode(&word, true);
            eprintln!("{file}: 200 KB of letters in {:?}", t.elapsed());
            assert!(t.elapsed().as_millis() < 3000, "{file}: {:?}", t.elapsed());
            assert_eq!(tok.decode(&ids, true), word, "{file}");
            for text in [" ".repeat(200_000), "1".repeat(200_000), "!".repeat(200_000), "\n".repeat(200_000), "é".repeat(100_000)] {
                let t = std::time::Instant::now();
                let ids = tok.encode(&text, true);
                assert!(t.elapsed().as_millis() < 3000, "{file}: {:?} for {:?}...", t.elapsed(), &text[..2]);
                assert_eq!(tok.decode(&ids, true), text, "{file}");
            }
        }
    }

    #[test]
    fn utf8_stream_waits_for_whole_characters() {
        let mut s = Utf8Stream::default();
        let bytes = "aé€".as_bytes();
        assert_eq!(s.push(&bytes[..2]), "a");
        assert_eq!(s.push(&bytes[2..4]), "é");
        assert_eq!(s.push(&bytes[4..]), "€");
        assert_eq!(s.finish(), "");
    }
}
