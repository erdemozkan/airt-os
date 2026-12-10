//! Structured output: a grammar over the output's bytes, and for every step
//! the set of tokens that keep the output inside it (ported from PWL's
//! `grammar.ts`).
//!
//! The sampler picks each token from the logits. With a grammar it picks
//! among the tokens the grammar allows: this module works out that set as a
//! bitset over the vocabulary (bit `id & 31` of word `id >> 5`, the `allowed`
//! that [`crate::sample::Sampler::pick`] takes). Nothing here touches the
//! model.
//!
//! Four parts:
//!   - [`Grammar`]: rules of alternatives of byte sets and rule references.
//!   - [`json_schema_grammar`], which compiles a JSON Schema into one (and
//!     [`tool_call_grammar`], the same for a model's tool calls).
//!   - [`TokenTable`]: every token's bytes, sorted, so tokens with a common
//!     prefix share the work of walking it.
//!   - [`GrammarMatcher`]: the state of one generation. `next()` is the mask
//!     for the coming token, `accept()` advances by the token chosen.
//!
//! The grammar works on bytes, not characters, because tokens are byte
//! strings and a character can be split across two tokens. A string's
//! non-ASCII characters are spelled out as UTF-8 sequences (well-formed ones:
//! no overlong forms, no surrogates), so the output is valid UTF-8 whatever
//! the split.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use crate::json::{self, Json};

// ── Grammar ─────────────────────────────────────────────────────────────────

/// A set of bytes, as four 64-bit words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    pub const EMPTY: ByteSet = ByteSet([0; 4]);

    pub fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] >> (b & 63)) & 1 == 1
    }

    pub fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1 << (b & 63);
    }

    /// The bytes `lo..=hi`.
    pub fn range(lo: u8, hi: u8) -> ByteSet {
        let mut s = ByteSet::EMPTY;
        for b in lo..=hi {
            s.insert(b);
        }
        s
    }
}

/// One symbol of an alternative: a set of bytes, or a reference to a rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sym {
    Set(ByteSet),
    Rule(usize),
}

/// A grammar: `rules[r]` is a list of alternatives, an alternative a sequence
/// of symbols. The output is one reading of the `root` rule.
#[derive(Clone, Debug)]
pub struct Grammar {
    pub rules: Vec<Vec<Vec<Sym>>>,
    /// One name per rule, for reading the grammar (and [`to_gbnf`]).
    pub names: Vec<String>,
    pub root: usize,
    /// The rule matching one non-ASCII character as UTF-8, if the grammar has
    /// one ([`to_gbnf`] writes it as a character class).
    pub utf8_rule: Option<usize>,
}

/// Why a schema has no grammar, or why the matcher refused a token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarError(pub String);

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GrammarError {}

/// Repeated without end (`max` of a repeat, a string's maxLength when there is none).
const INF: usize = usize::MAX;

/// The largest count a schema or a pattern may ask for: minItems, maxItems,
/// minLength, maxLength and a pattern's `{n,m}`. A bounded repeat costs one
/// rule per step, so the bound is kept to a size that compiles at once.
pub const MAX_REPEAT: usize = 4096;

/// How deep a schema may nest (counting each object, array, `$ref` and
/// `allOf` it goes through), and how deep a pattern's groups: compiling
/// recurses once per level, and a schema may come from the network.
const MAX_NESTING: usize = 128;

/// The most symbols a compiled grammar may hold, over all its rules.
pub const MAX_SYMBOLS: usize = 1 << 19;

/// The most rules a compiled grammar may hold.
pub const MAX_RULES: usize = 1 << 18;

/// The most properties one object schema may list (allOf members together),
/// and the most keys its `required` may list.
pub const MAX_PROPERTIES: usize = 4096;

/// A pattern's size with every repeat multiplied out (one per character it
/// matches, a repeat without end counted once): a bound on how much nested
/// repeats may describe.
pub const MAX_PATTERN_SIZE: u64 = 1 << 16;

fn set(ranges: &[(u8, u8)]) -> Sym {
    let mut s = ByteSet::EMPTY;
    for &(lo, hi) in ranges {
        for b in lo..=hi {
            s.insert(b);
        }
    }
    Sym::Set(s)
}

fn byte(b: u8) -> Sym {
    set(&[(b, b)])
}

fn bytes_of(bs: &[u8]) -> Sym {
    let mut s = ByteSet::EMPTY;
    for &b in bs {
        s.insert(b);
    }
    Sym::Set(s)
}

/// A literal string, one single-byte set per UTF-8 byte.
fn lit(s: &[u8]) -> Vec<Sym> {
    s.iter().map(|&b| byte(b)).collect()
}

/// A JSON value as `JSON.stringify` writes it, as a literal.
fn lit_json(v: &Json) -> Vec<Sym> {
    lit(v.to_string().as_bytes())
}

fn quoted(s: &str) -> String {
    let mut out = String::new();
    json::write_string(s, &mut out);
    out
}

// ── Building ────────────────────────────────────────────────────────────────

struct Builder {
    rules: Vec<Vec<Vec<Sym>>>,
    names: Vec<String>,
    shared: HashMap<String, usize>,
    utf8_rule: Option<usize>,
    /// Symbols in the rules defined so far.
    symbols: usize,
    /// Set once the grammar is past [`MAX_SYMBOLS`] or [`MAX_RULES`]: the
    /// compilation stops at its next check and fails.
    over: bool,
}

impl Builder {
    fn new() -> Builder {
        Builder { rules: Vec::new(), names: Vec::new(), shared: HashMap::new(), utf8_rule: None, symbols: 0, over: false }
    }

    /// Reserve a rule, to be defined later (a rule may refer to itself).
    fn reserve(&mut self, name: impl Into<String>) -> usize {
        if self.rules.len() >= MAX_RULES {
            self.over = true;
        }
        self.rules.push(Vec::new());
        self.names.push(name.into());
        self.rules.len() - 1
    }

    fn define(&mut self, id: usize, alts: Vec<Vec<Sym>>) -> usize {
        self.symbols = self.symbols.saturating_add(alts.iter().map(|a| a.len() + 1).sum::<usize>());
        if self.symbols > MAX_SYMBOLS {
            self.over = true;
        }
        self.rules[id] = alts;
        id
    }

    /// Room left for symbols before the limit.
    fn room(&self) -> usize {
        MAX_SYMBOLS.saturating_sub(self.symbols)
    }

    /// An error once the grammar has grown past its limits.
    fn check(&self) -> Result<(), String> {
        if self.over {
            return Err(format!("the grammar grows past its limit of {MAX_SYMBOLS} symbols or {MAX_RULES} rules"));
        }
        Ok(())
    }

    fn add(&mut self, name: impl Into<String>, alts: Vec<Vec<Sym>>) -> usize {
        let id = self.reserve(name);
        self.define(id, alts)
    }

    /// A rule built once per grammar, by name.
    fn once(&mut self, name: &str, make: impl FnOnce(&mut Builder, usize) -> Vec<Vec<Sym>>) -> usize {
        if let Some(&id) = self.shared.get(name) {
            return id;
        }
        let id = self.reserve(name);
        self.shared.insert(name.to_string(), id);
        let alts = make(self, id);
        self.define(id, alts)
    }

    /// `seq` repeated `min..=max` times (`max` may be [`INF`]). A sequence of
    /// more than one symbol used more than once becomes a rule of its own
    /// rather than being copied. Past the limits it returns nothing and marks
    /// the builder over.
    fn repeat(&mut self, name: &str, seq: &[Sym], min: usize, max: usize) -> Vec<Sym> {
        let uses = min.saturating_add(if max == INF { 1 } else { max - min });
        let item;
        let seq = if seq.len() > 1 && uses > 1 {
            item = [Sym::Rule(self.add(format!("{name}-item"), vec![seq.to_vec()]))];
            &item[..]
        } else {
            seq
        };
        if self.over || seq.len().saturating_add(2).saturating_mul(uses) > self.room() {
            self.over = true;
            return Vec::new();
        }
        let mut out = Vec::with_capacity(seq.len() * min + 1);
        for _ in 0..min {
            out.extend_from_slice(seq);
        }
        if max == INF {
            let r = self.reserve(format!("{name}-more"));
            let mut alt = seq.to_vec();
            alt.push(Sym::Rule(r));
            self.define(r, vec![vec![], alt]);
            out.push(Sym::Rule(r));
        } else if max > min {
            // opt(k) ::= "" | seq opt(k-1): up to k more.
            let mut next: Option<usize> = None;
            for k in 1..=max - min {
                let mut alt = seq.to_vec();
                if let Some(n) = next {
                    alt.push(Sym::Rule(n));
                }
                next = Some(self.add(format!("{name}-upto{k}"), vec![vec![], alt]));
            }
            out.extend(next.map(Sym::Rule));
        }
        out
    }

    fn grammar(self, root: usize) -> Grammar {
        Grammar { rules: self.rules, names: self.names, root, utf8_rule: self.utf8_rule }
    }

    // The JSON pieces every schema shares.

    /// At most one space, allowed after ':' and ','. The output is one line.
    fn ws(&mut self) -> Sym {
        Sym::Rule(self.once("ws", |_, _| vec![vec![], vec![byte(b' ')]]))
    }

    fn hex() -> Sym {
        set(&[(b'0', b'9'), (b'A', b'F'), (b'a', b'f')])
    }

    /// One character of a string: plain, an escape, or a UTF-8 sequence.
    fn char(&mut self) -> Sym {
        Sym::Rule(self.once("char", |b, _| {
            // Well-formed UTF-8 only (RFC 3629): no overlong forms, no
            // surrogates, nothing above U+10FFFF.
            let cont = set(&[(0x80, 0xBF)]);
            let utf8 = b.add(
                "utf8",
                vec![
                    vec![set(&[(0xC2, 0xDF)]), cont],
                    vec![byte(0xE0), set(&[(0xA0, 0xBF)]), cont],
                    vec![set(&[(0xE1, 0xEC), (0xEE, 0xEF)]), cont, cont],
                    vec![byte(0xED), set(&[(0x80, 0x9F)]), cont],
                    vec![byte(0xF0), set(&[(0x90, 0xBF)]), cont, cont],
                    vec![set(&[(0xF1, 0xF3)]), cont, cont, cont],
                    vec![byte(0xF4), set(&[(0x80, 0x8F)]), cont, cont],
                ],
            );
            b.utf8_rule = Some(utf8);
            let h = Builder::hex();
            vec![
                vec![set(&[(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)])],
                vec![byte(b'\\'), bytes_of(b"\"\\/bfnrt")],
                vec![byte(b'\\'), byte(b'u'), h, h, h, h],
                vec![Sym::Rule(utf8)],
            ]
        }))
    }

    fn string(&mut self, min: usize, max: usize) -> Sym {
        let name = if min == 0 && max == INF {
            "string".to_string()
        } else if max == INF {
            format!("string-{min}-inf")
        } else {
            format!("string-{min}-{max}")
        };
        Sym::Rule(self.once(&name, |b, _| {
            let c = b.char();
            let mut alt = vec![byte(b'"')];
            alt.extend(b.repeat(&name, &[c], min, max));
            alt.push(byte(b'"'));
            vec![alt]
        }))
    }

    /// Digits are bounded so a number cannot run on for ever.
    fn integer(&mut self) -> Sym {
        Sym::Rule(self.once("integer", |b, _| {
            let digit = set(&[(b'0', b'9')]);
            let mut many = vec![set(&[(b'1', b'9')])];
            many.extend(b.repeat("int", &[digit], 0, 15));
            let body = b.add("int-body", vec![vec![byte(b'0')], many]);
            vec![vec![Sym::Rule(body)], vec![byte(b'-'), Sym::Rule(body)]]
        }))
    }

    fn number(&mut self) -> Sym {
        Sym::Rule(self.once("number", |b, _| {
            let digit = set(&[(b'0', b'9')]);
            let mut f = vec![byte(b'.'), digit];
            f.extend(b.repeat("frac", &[digit], 0, 15));
            let frac = b.add("frac", vec![vec![], f]);
            let e = bytes_of(b"eE");
            let mut e1 = vec![e, digit];
            e1.extend(b.repeat("exp", &[digit], 0, 2));
            let mut e2 = vec![e, bytes_of(b"+-"), digit];
            e2.extend(b.repeat("exps", &[digit], 0, 2));
            let exp = b.add("exp", vec![vec![], e1, e2]);
            let int = b.integer();
            vec![vec![int, Sym::Rule(frac), Sym::Rule(exp)]]
        }))
    }

    fn digits(n: usize) -> Vec<Sym> {
        vec![set(&[(b'0', b'9')]); n]
    }

    fn inline(&mut self, name: &str, mut alts: Vec<Vec<Sym>>) -> Vec<Sym> {
        if alts.len() == 1 {
            alts.pop().unwrap_or_default()
        } else {
            vec![Sym::Rule(self.add(name, alts))]
        }
    }

    /// The digit strings from `lo` to `hi`, which have the same length.
    fn same_length(&mut self, lo: &[u8], hi: &[u8]) -> Vec<Vec<Sym>> {
        let n = lo.len();
        if n == 0 {
            return vec![vec![]];
        }
        if lo.iter().all(|&d| d == b'0') && hi.iter().all(|&d| d == b'9') {
            return vec![Builder::digits(n)];
        }
        let (a, z) = (lo[0], hi[0]);
        if a == z {
            let mut alt = vec![byte(a)];
            let rest = self.same_length(&lo[1..], &hi[1..]);
            alt.extend(self.inline("digits", rest));
            return vec![alt];
        }
        let nines = vec![b'9'; n - 1];
        let zeros = vec![b'0'; n - 1];
        let mut first = vec![byte(a)];
        let rest = self.same_length(&lo[1..], &nines);
        first.extend(self.inline("digits", rest));
        let mut alts = vec![first];
        if z - a > 1 {
            let mut mid = vec![set(&[(a + 1, z - 1)])];
            mid.extend(Builder::digits(n - 1));
            alts.push(mid);
        }
        let mut last = vec![byte(z)];
        let rest = self.same_length(&zeros, &hi[1..]);
        last.extend(self.inline("digits", rest));
        alts.push(last);
        alts
    }

    /// The integers `lo..=hi` written in decimal, `0 <= lo <= hi`; `hi` may be
    /// infinite (16 digits at most, as [`Builder::integer`]). The bounds are
    /// whole numbers within 1e15 or infinite, so they convert exactly.
    fn non_negative(&mut self, lo: f64, hi: f64) -> Vec<Sym> {
        const TOP: u64 = 10_u64.pow(16) - 1;
        let a = lo.max(0.0) as u64;
        let z = if hi.is_infinite() { TOP } else { (hi as u64).min(TOP) };
        let mut alts = Vec::new();
        let (la, lz) = (a.to_string().len() as u32, z.to_string().len() as u32);
        for len in la..=lz {
            let first = if len == 1 { 0 } else { 10_u64.pow(len - 1) };
            let last = 10_u64.pow(len) - 1;
            let (from, to) = (a.max(first), z.min(last));
            if from <= to {
                let more = self.same_length(from.to_string().as_bytes(), to.to_string().as_bytes());
                alts.extend(more);
            }
        }
        let name = format!("int-{}-{}", json::number_string(lo), json::number_string(hi));
        self.inline(&name, alts)
    }

    /// The integers `lo..=hi`; either end may be infinite.
    fn integer_range(&mut self, lo: f64, hi: f64) -> Vec<Vec<Sym>> {
        let mut alts = Vec::new();
        if hi >= 0.0 {
            alts.push(self.non_negative(lo.max(0.0), hi));
        }
        if lo < 0.0 {
            let mut neg = vec![byte(b'-')];
            neg.extend(self.non_negative((-hi).max(1.0), -lo));
            alts.push(neg);
        }
        alts
    }

    /// The numbers `lo..=hi` for whole-number bounds, written without an
    /// exponent: a whole part inside the range and any fraction, or the bound
    /// itself with a fraction of zeros.
    fn number_range(&mut self, lo: f64, hi: f64) -> Vec<Vec<Sym>> {
        let digit = set(&[(b'0', b'9')]);
        let frac = Sym::Rule(self.once("range-frac", |b, _| {
            let mut f = vec![byte(b'.'), digit];
            f.extend(b.repeat("range-frac", &[digit], 0, 15));
            vec![vec![], f]
        }));
        let zeros = Sym::Rule(self.once("range-zeros", |b, _| {
            let mut z = vec![byte(b'.'), byte(b'0')];
            z.extend(b.repeat("range-zeros", &[byte(b'0')], 0, 15));
            vec![vec![], z]
        }));
        let whole = |v: f64| lit((v as i64).to_string().as_bytes());
        let mut alts = Vec::new();
        if hi >= 0.0 {
            let from = lo.max(0.0);
            if hi.is_infinite() {
                let mut a = self.non_negative(from, f64::INFINITY);
                a.push(frac);
                alts.push(a);
            } else {
                if hi - 1.0 >= from {
                    let mut a = self.non_negative(from, hi - 1.0);
                    a.push(frac);
                    alts.push(a);
                }
                let mut a = whole(hi);
                a.push(zeros);
                alts.push(a);
            }
        }
        if lo < 0.0 {
            let from = (-hi).max(0.0); // magnitudes
            if lo.is_infinite() {
                let mut a = vec![byte(b'-')];
                a.extend(self.non_negative(from, f64::INFINITY));
                a.push(frac);
                alts.push(a);
            } else {
                if -lo - 1.0 >= from {
                    let mut a = vec![byte(b'-')];
                    a.extend(self.non_negative(from, -lo - 1.0));
                    a.push(frac);
                    alts.push(a);
                }
                let mut a = whole(lo);
                a.push(zeros);
                alts.push(a);
            }
        }
        alts
    }

    /// Any JSON object whose values match `value`.
    fn map_alts(&mut self, name: &str, value: Sym) -> Vec<Vec<Sym>> {
        let s = self.string(0, INF);
        let ws = self.ws();
        let pair = [s, byte(b':'), ws, value];
        let mut more = vec![byte(b','), ws];
        more.extend_from_slice(&pair);
        let mut full = vec![byte(b'{')];
        full.extend_from_slice(&pair);
        full.extend(self.repeat(name, &more, 0, INF));
        full.push(byte(b'}'));
        vec![vec![byte(b'{'), byte(b'}')], full]
    }

    fn list_alts(&mut self, name: &str, item: Sym, min: usize, max: usize) -> Vec<Vec<Sym>> {
        let mut alts = Vec::new();
        if min == 0 {
            alts.push(vec![byte(b'['), byte(b']')]);
        }
        if max >= 1 {
            let ws = self.ws();
            let mut a = vec![byte(b'['), item];
            let more_max = if max == INF { INF } else { max - 1 };
            a.extend(self.repeat(name, &[byte(b','), ws, item], min.max(1) - 1, more_max));
            a.push(byte(b']'));
            alts.push(a);
        }
        alts
    }

    /// A rule of its own for one schema's object (PWL shares these by name,
    /// which two schemas whose paths spell the same can collide on).
    fn map(&mut self, name: &str, value: Sym) -> Sym {
        let id = self.reserve(name);
        let alts = self.map_alts(name, value);
        Sym::Rule(self.define(id, alts))
    }

    fn list(&mut self, name: &str, item: Sym, min: usize, max: usize) -> Sym {
        let id = self.reserve(name);
        let alts = self.list_alts(name, item, min, max);
        Sym::Rule(self.define(id, alts))
    }

    /// Any JSON value.
    fn value(&mut self) -> Sym {
        Sym::Rule(self.once("value", |b, id| {
            let me = Sym::Rule(id);
            let object = Sym::Rule(b.once("object", |b, _| b.map_alts("object", me)));
            let array = Sym::Rule(b.once("array", |b, _| b.list_alts("array", me, 0, INF)));
            let string = b.string(0, INF);
            let number = b.number();
            vec![vec![object], vec![array], vec![string], vec![number], lit(b"true"), lit(b"false"), lit(b"null")]
        }))
    }
}

// ── Patterns ────────────────────────────────────────────────────────────────

/// A set of characters: the ASCII ones by code, and whether every non-ASCII one is in it.
#[derive(Clone, Copy)]
struct CharSet {
    ascii: [bool; 128],
    high: bool,
}

impl CharSet {
    fn new(high: bool) -> CharSet {
        CharSet { ascii: [false; 128], high }
    }

    /// From a spec such as `A-Za-z0-9_`.
    fn of(spec: &str) -> CharSet {
        let s = spec.as_bytes();
        let mut c = CharSet::new(false);
        let mut i = 0;
        while i < s.len() {
            if s.get(i + 1) == Some(&b'-') && i + 2 < s.len() {
                for k in s[i]..=s[i + 2] {
                    c.ascii[k as usize] = true;
                }
                i += 3;
            } else {
                c.ascii[s[i] as usize] = true;
                i += 1;
            }
        }
        c
    }

    fn negate(&self) -> CharSet {
        let mut o = CharSet::new(!self.high);
        for i in 0..128 {
            o.ascii[i] = !self.ascii[i];
        }
        o
    }

    fn union(&mut self, c: &CharSet) {
        for i in 0..128 {
            self.ascii[i] |= c.ascii[i];
        }
        self.high |= c.high;
    }

    /// `\d \w \s` and their opposites.
    fn class(c: char) -> Option<CharSet> {
        Some(match c {
            'd' => CharSet::of("0-9"),
            'w' => CharSet::of("A-Za-z0-9_"),
            's' => CharSet::of(" \t\n\r\x0C\x0B"),
            'D' => CharSet::of("0-9").negate(),
            'W' => CharSet::of("A-Za-z0-9_").negate(),
            'S' => CharSet::of(" \t\n\r\x0C\x0B").negate(),
            _ => return None,
        })
    }
}

/// One ASCII character as it is written inside a JSON string.
fn json_ascii(c: u8) -> Vec<Sym> {
    if c == b'"' || c == b'\\' {
        return vec![byte(b'\\'), byte(c)];
    }
    if c < 0x20 {
        return match c {
            8 => lit(b"\\b"),
            9 => lit(b"\\t"),
            10 => lit(b"\\n"),
            12 => lit(b"\\f"),
            13 => lit(b"\\r"),
            _ => lit(format!("\\u{c:04x}").as_bytes()),
        };
    }
    vec![byte(c)]
}

/// After a backslash: a set, or one character's code.
enum Escape {
    Set(CharSet),
    Char(u32),
}

/// A regular expression as the contents of a JSON string (the quotes are the
/// caller's): each character it matches is written as JSON writes it, so a
/// quote is `\"` and a line break `\n`. Like a JSON Schema `pattern`, it
/// matches anywhere in the string unless anchored with `^` and `$`.
///
/// Supported: literals, `.`, classes, `\d \w \s` and their opposites, groups,
/// `|`, and the quantifiers `? * + {n} {n,} {n,m}` (lazy ones too: they match
/// the same strings). Refused: back-references, look-around, `\b`, possessive
/// quantifiers, and a class that names a non-ASCII character.
struct Pattern<'b> {
    b: &'b mut Builder,
    cps: Vec<char>,
    i: usize,
    name: String,
    depth: usize,
}

type PResult<T> = Result<T, String>;

impl Pattern<'_> {
    fn peek(&self) -> Option<char> {
        self.cps.get(self.i).copied()
    }

    fn at(&self, i: usize) -> Option<char> {
        self.cps.get(i).copied()
    }

    fn any(&mut self) -> Vec<Sym> {
        let c = self.b.char();
        let name = format!("{}-any", self.name);
        self.b.repeat(&name, &[c], 0, INF)
    }

    fn one(&mut self, set: &CharSet) -> PResult<Vec<Sym>> {
        let mut alts: Vec<Vec<Sym>> = Vec::new();
        let mut raw = ByteSet::EMPTY;
        let mut any_raw = false;
        for c in 0u8..128 {
            if !set.ascii[c as usize] {
                continue;
            }
            if c >= 0x20 && c != b'"' && c != b'\\' {
                raw.insert(c);
                any_raw = true;
            } else {
                alts.push(json_ascii(c));
            }
        }
        if any_raw {
            alts.insert(0, vec![Sym::Set(raw)]);
        }
        if set.high {
            self.b.char();
            if let Some(u) = self.b.utf8_rule {
                alts.push(vec![Sym::Rule(u)]);
            }
        }
        if alts.is_empty() {
            return Err("a class that matches nothing".into());
        }
        let name = format!("{}-class", self.name);
        Ok(self.b.inline(&name, alts))
    }

    fn hex(&mut self, n: usize) -> PResult<u32> {
        let h: String = self.cps.iter().skip(self.i).take(n).collect();
        if h.chars().count() != n || !h.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!("a bad escape before position {}", self.i));
        }
        self.i += n;
        u32::from_str_radix(&h, 16).map_err(|_| format!("a bad escape before position {}", self.i))
    }

    fn escape(&mut self) -> PResult<Escape> {
        let Some(c) = self.peek() else { return Err("a backslash at the end".into()) };
        self.i += 1;
        if let Some(set) = CharSet::class(c) {
            return Ok(Escape::Set(set));
        }
        Ok(Escape::Char(match c {
            'b' | 'B' => return Err("\\b is not supported".into()),
            '1'..='9' => return Err("back-references are not supported".into()),
            'x' => self.hex(2)?,
            'u' => {
                let hi = self.hex(4)?;
                // A surrogate pair written as two escapes is one character.
                if (0xD800..0xDC00).contains(&hi) && self.peek() == Some('\\') && self.at(self.i + 1) == Some('u') {
                    let save = self.i;
                    self.i += 2;
                    match self.hex(4) {
                        Ok(lo) if (0xDC00..0xE000).contains(&lo) => return Ok(Escape::Char(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))),
                        _ => self.i = save,
                    }
                }
                hi
            }
            'n' => 10,
            't' => 9,
            'r' => 13,
            'f' => 12,
            'v' => 11,
            '0' => 0,
            c if c.is_ascii_alphabetic() => return Err(format!("\\{c} is not supported")),
            c => c as u32,
        }))
    }

    fn char(&mut self, cp: u32) -> PResult<Vec<Sym>> {
        if cp < 0x80 {
            return Ok(json_ascii(cp as u8));
        }
        let c = char::from_u32(cp).ok_or_else(|| format!("\\u{cp:04x} alone (half a surrogate pair) is not supported"))?;
        let mut buf = [0; 4];
        Ok(lit(c.encode_utf8(&mut buf).as_bytes()))
    }

    fn klass(&mut self) -> PResult<Vec<Sym>> {
        let neg = self.peek() == Some('^');
        if neg {
            self.i += 1;
        }
        let mut set = CharSet::new(false);
        let mut first = true;
        loop {
            let Some(c) = self.peek() else { return Err("a class without its ]".into()) };
            self.i += 1;
            if c == ']' && !first {
                break;
            }
            first = false;
            let lo = if c == '\\' {
                match self.escape()? {
                    Escape::Set(e) => {
                        set.union(&e);
                        continue;
                    }
                    Escape::Char(n) => n,
                }
            } else {
                c as u32
            };
            let mut hi = lo;
            if self.peek() == Some('-') && self.at(self.i + 1).is_some_and(|n| n != ']') {
                self.i += 1;
                let c2 = self.peek().unwrap_or(']');
                self.i += 1;
                hi = if c2 == '\\' {
                    match self.escape()? {
                        Escape::Set(_) => return Err("a class range that ends in a set".into()),
                        Escape::Char(n) => n,
                    }
                } else {
                    c2 as u32
                };
            }
            if hi >= 0x80 {
                return Err("a class that names a non-ASCII character is not supported".into());
            }
            if hi < lo {
                return Err("a class range out of order".into());
            }
            for k in lo..=hi {
                set.ascii[k as usize] = true;
            }
        }
        self.one(&if neg { set.negate() } else { set })
    }

    /// `{n}`, `{n,}` or `{n,m}` at `at`: its length in characters, n, and m
    /// (`None` for no upper bound). Counts too large for a u64 saturate; the
    /// caller refuses them against [`MAX_REPEAT`].
    fn quantifier_at(&self, at: usize) -> Option<(usize, u64, Option<u64>)> {
        let mut i = at;
        if self.at(i) != Some('{') {
            return None;
        }
        i += 1;
        let num = |i: &mut usize| -> Option<u64> {
            let from = *i;
            let mut v: u64 = 0;
            while let Some(d) = self.at(*i).and_then(|c| c.to_digit(10).filter(|_| c.is_ascii_digit())) {
                v = v.saturating_mul(10).saturating_add(d as u64);
                *i += 1;
            }
            (*i > from).then_some(v)
        };
        let min = num(&mut i)?;
        let max = if self.at(i) == Some(',') {
            i += 1;
            num(&mut i)
        } else {
            Some(min)
        };
        if self.at(i) != Some('}') {
            return None;
        }
        Some((i + 1 - at, min, max))
    }

    fn count(&mut self) -> PResult<Option<(usize, usize)>> {
        let Some((len, min, max)) = self.quantifier_at(self.i) else { return Ok(None) };
        self.i += len;
        if max.is_some_and(|m| m < min) {
            return Err("a quantifier with its bounds out of order".into());
        }
        if min > MAX_REPEAT as u64 || max.is_some_and(|m| m > MAX_REPEAT as u64) {
            return Err(format!("a quantifier above the limit of {MAX_REPEAT}"));
        }
        Ok(Some((min as usize, max.map_or(INF, |m| m as usize))))
    }

    /// A sequence, up to `|` or `)` or the end. At the top level it may carry
    /// `^` and `$`. With it, its size with repeats multiplied out.
    fn seq(&mut self, top: bool) -> PResult<(Vec<Sym>, u64)> {
        let mut out = Vec::new();
        let mut size: u64 = 0;
        let mut open = top;
        let mut closed = false;
        if top && self.peek() == Some('^') {
            self.i += 1;
            open = false;
        }
        while let Some(c) = self.peek().filter(|&c| c != '|' && c != ')') {
            self.i += 1;
            if c == '$' && top && matches!(self.peek(), None | Some('|')) {
                closed = true;
                break;
            }
            let mut atom_size = 1;
            let mut atom = match c {
                '^' | '$' => return Err(format!("{c} inside the pattern is not supported")),
                '(' => {
                    if self.peek() == Some('?') {
                        if self.at(self.i + 1) != Some(':') {
                            return Err("look-around and named groups are not supported".into());
                        }
                        self.i += 2;
                    }
                    self.depth += 1;
                    if self.depth > MAX_NESTING {
                        return Err(format!("groups nested deeper than {MAX_NESTING}"));
                    }
                    let (alts, inner) = self.alt(false)?;
                    atom_size = inner;
                    self.depth -= 1;
                    if self.peek() != Some(')') {
                        return Err("a group without its )".into());
                    }
                    self.i += 1;
                    let name = format!("{}-group", self.name);
                    self.b.inline(&name, alts)
                }
                '[' => self.klass()?,
                '.' => self.one(&CharSet::of("\n\r").negate())?,
                '\\' => match self.escape()? {
                    Escape::Char(cp) => self.char(cp)?,
                    Escape::Set(s) => self.one(&s)?,
                },
                '*' | '+' | '?' => return Err(format!("a quantifier with nothing to repeat before position {}", self.i)),
                '{' if self.quantifier_at(self.i - 1).is_some() => {
                    return Err(format!("a quantifier with nothing to repeat before position {}", self.i))
                }
                c => self.char(c as u32)?,
            };
            let range = match self.peek() {
                Some('*') => {
                    self.i += 1;
                    Some((0, INF))
                }
                Some('+') => {
                    self.i += 1;
                    Some((1, INF))
                }
                Some('?') => {
                    self.i += 1;
                    Some((0, 1))
                }
                Some('{') => self.count()?,
                _ => None,
            };
            if let Some((min, max)) = range {
                match self.peek() {
                    Some('?') => self.i += 1, // lazy: the same strings
                    Some('+') => return Err("possessive quantifiers are not supported".into()),
                    _ => {}
                }
                let times = if max == INF { min.max(1) } else { max };
                atom_size = atom_size.saturating_mul(times as u64);
                if atom_size > MAX_PATTERN_SIZE {
                    return Err(too_long());
                }
                let name = format!("{}-rep", self.name);
                atom = self.b.repeat(&name, &atom, min, max);
                self.b.check()?;
            }
            size = size.saturating_add(atom_size);
            if size > MAX_PATTERN_SIZE {
                return Err(too_long());
            }
            out.extend(atom);
        }
        let mut whole = if open { self.any() } else { Vec::new() };
        whole.extend(out);
        if top && !closed {
            whole.extend(self.any());
        }
        Ok((whole, size))
    }

    /// Alternatives, and their sizes added up.
    fn alt(&mut self, top: bool) -> PResult<(Vec<Vec<Sym>>, u64)> {
        let (first, mut size) = self.seq(top)?;
        let mut alts = vec![first];
        while self.peek() == Some('|') {
            self.i += 1;
            let (next, n) = self.seq(top)?;
            alts.push(next);
            size = size.saturating_add(n);
            if size > MAX_PATTERN_SIZE {
                return Err(too_long());
            }
        }
        Ok((alts, size))
    }
}

fn pattern_syms(b: &mut Builder, src: &str, name: &str) -> PResult<Vec<Sym>> {
    let mut p = Pattern { b, cps: src.chars().collect(), i: 0, name: name.to_string(), depth: 0 };
    let (alts, _) = p.alt(true)?;
    if p.i < p.cps.len() {
        return Err("a ) without its (".into());
    }
    let name = format!("{name}-top");
    let syms = p.b.inline(&name, alts);
    p.b.check()?;
    Ok(syms)
}

fn too_long() -> String {
    format!("longer than {MAX_PATTERN_SIZE} characters with its repeats multiplied out")
}

macro_rules! time_re {
    () => {
        r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,9})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)"
    };
}
macro_rules! date_re {
    () => {
        r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
    };
}

/// The string formats enforced, as patterns. A date's day is 01-31 whatever the month.
const FORMATS: [(&str, &str); 4] = [
    ("date", concat!("^", date_re!(), "$")),
    ("time", concat!("^", time_re!(), "$")),
    ("date-time", concat!("^", date_re!(), "T", time_re!(), "$")),
    ("uuid", "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"),
];

// ── JSON Schema ─────────────────────────────────────────────────────────────

/// Keywords that describe and do not constrain.
const ANNOTATIONS: [&str; 12] = [
    "title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions", "deprecated",
    "readOnly", "writeOnly",
];

/// The keywords each type takes besides `type`.
fn keywords(t: &str) -> Option<&'static [&'static str]> {
    Some(match t {
        "object" => &["properties", "required", "additionalProperties"],
        "array" => &["items", "minItems", "maxItems"],
        "string" => &["minLength", "maxLength", "pattern", "format"],
        "number" => &["minimum", "maximum"],
        "integer" => &["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"],
        "boolean" | "null" => &[],
        _ => return None,
    })
}

/// A grammar for the JSON values a schema accepts.
///
/// The supported subset: `type` (one or a list), `properties` / `required` /
/// `additionalProperties`, `items` / `minItems` / `maxItems`, `minLength` /
/// `maxLength`, `pattern` (see [`Pattern`]), `format` (date, time, date-time,
/// uuid), `minimum` / `maximum` (any integer range; for a number, whole-number
/// bounds, written without an exponent), `exclusiveMinimum` /
/// `exclusiveMaximum` on an integer, `enum`, `const`, `anyOf` / `oneOf` (as
/// anyOf), `allOf` of objects (their properties together), and `$ref` into the
/// schema itself. Anything else that would constrain the value (`multipleOf`,
/// `uniqueItems`, another format ...) is refused by name: accepting a keyword
/// and not enforcing it would return output the caller believes was checked.
///
/// Two choices a schema does not make:
///   - An object with `properties` takes those keys only, in the order
///     written, unless it says additionalProperties. Optional keys may be
///     left out.
///   - The output is one line: at most one space after ':' and ','.
pub fn json_schema_grammar(schema: &Json) -> Result<Grammar, GrammarError> {
    let mut b = Builder::new();
    let root = schema_sym(&mut b, schema, "")?;
    let root = match root {
        Sym::Rule(r) => r,
        s => b.add("root", vec![vec![s]]),
    };
    b.check().map_err(GrammarError)?;
    Ok(b.grammar(root))
}

/// The rule for one JSON Schema, built into `b`. `base` begins its rules'
/// names and its errors' paths.
fn schema_sym(b: &mut Builder, schema: &Json, base: &str) -> Result<Sym, GrammarError> {
    let mut c = Compiler { b, root: schema, seen: HashMap::new(), depth: 0 };
    c.visit(schema, base)
}

fn fail<T>(path: &str, msg: impl fmt::Display) -> Result<T, GrammarError> {
    Err(GrammarError(format!("JSON Schema {}: {msg}", if path.is_empty() { "#" } else { path })))
}

/// A schema object seen as its keys, with `allOf` left out when it has been
/// taken apart (the `own` member of an allOf).
#[derive(Clone, Copy)]
struct Obj<'a> {
    entries: &'a [(String, Json)],
    skip_all_of: bool,
}

impl<'a> Obj<'a> {
    fn get(&self, key: &str) -> Option<&'a Json> {
        if self.skip_all_of && key == "allOf" {
            return None;
        }
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn has(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// The keys that constrain (not annotations).
    fn keys(&self) -> Vec<&'a str> {
        self.entries
            .iter()
            .map(|(k, _)| k.as_str())
            .filter(|k| !ANNOTATIONS.contains(k) && (!self.skip_all_of || *k != "allOf"))
            .collect()
    }
}

/// What an allOf comes to: one member that stands for all of them, or the
/// members' properties and required keys joined into one object.
enum Merged<'a> {
    One(Obj<'a>),
    Object { props: Vec<(&'a str, &'a Json)>, required: Vec<&'a Json> },
}

struct Compiler<'a, 'b> {
    b: &'b mut Builder,
    root: &'a Json,
    /// Schemas already given a rule, by address: the schema is borrowed for
    /// the whole compilation, so an address names one schema object.
    seen: HashMap<*const Json, usize>,
    depth: usize,
}

impl<'a> Compiler<'a, '_> {
    fn count(&self, s: Obj<'a>, key: &str, path: &str, dflt: usize) -> Result<usize, GrammarError> {
        let Some(v) = s.get(key) else { return Ok(dflt) };
        let n = match v {
            Json::Number(n) if n.fract() == 0.0 && *n >= 0.0 => *n,
            _ => return fail(path, format!("{key} must be a non-negative integer")),
        };
        if n > MAX_REPEAT as f64 {
            return fail(path, format!("{key} {} is above the limit of {MAX_REPEAT}", json::number_string(n)));
        }
        Ok(n as usize)
    }

    fn resolve(&self, r: &str, path: &str) -> Result<&'a Json, GrammarError> {
        if r != "#" && !r.starts_with("#/") {
            return fail(path, format!("$ref \"{r}\" does not point into this schema"));
        }
        let mut at = self.root;
        for part in r.split('/').skip(1) {
            let key = percent_decode(part).map(|k| k.replace("~1", "/").replace("~0", "~"));
            let next = key.and_then(|key| match at {
                Json::Object(o) => o.iter().find(|(k, _)| *k == key).map(|(_, v)| v),
                Json::Array(a) => key.parse::<usize>().ok().filter(|i| i.to_string() == key).and_then(|i| a.get(i)),
                _ => None,
            });
            match next {
                Some(v) => at = v,
                None => return fail(path, format!("$ref \"{r}\" not found")),
            }
        }
        Ok(at)
    }

    fn visit(&mut self, s: &'a Json, path: &str) -> Result<Sym, GrammarError> {
        let o = match s {
            Json::Bool(true) => return Ok(self.b.value()),
            Json::Object(o) => o,
            _ => return fail(path, "a schema must be an object or true"),
        };
        let key = s as *const Json;
        if let Some(&id) = self.seen.get(&key) {
            return Ok(Sym::Rule(id));
        }
        // Reserved before the body is compiled, so a schema may refer to itself.
        let id = self.b.reserve(if path.is_empty() { "root" } else { path });
        self.seen.insert(key, id);
        let alts = self.body(Obj { entries: o, skip_all_of: false }, path)?;
        self.b.define(id, alts);
        if let Err(msg) = self.b.check() {
            return fail(path, msg);
        }
        Ok(Sym::Rule(id))
    }

    fn body(&mut self, s: Obj<'a>, path: &str) -> Result<Vec<Vec<Sym>>, GrammarError> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return fail(path, format!("the schema nests deeper than {MAX_NESTING} levels (or an allOf takes in itself)"));
        }
        let r = self.body_inner(s, path);
        self.depth -= 1;
        r
    }

    fn body_inner(&mut self, s: Obj<'a>, path: &str) -> Result<Vec<Vec<Sym>>, GrammarError> {
        let keys = s.keys();
        let only = |allowed: &[&str]| -> Result<(), GrammarError> {
            for k in &keys {
                if !allowed.contains(k) {
                    let with = allowed.first().map(|a| format!(" here (with {a})")).unwrap_or_default();
                    return fail(path, format!("\"{k}\" is not supported{with}"));
                }
            }
            Ok(())
        };
        if let Some(r) = s.get("$ref") {
            only(&["$ref"])?;
            let Some(r) = r.as_str() else { return fail(path, "$ref must be a string") };
            let target = self.resolve(r, path)?;
            return Ok(vec![vec![self.visit(target, r)?]]);
        }
        if s.has("allOf") {
            return match self.merged(s, path)? {
                Merged::One(m) => self.body(m, path),
                Merged::Object { props, required } => Ok(vec![self.object_parts(props, required, None, path)?]),
            };
        }
        if let Some(c) = s.get("const") {
            only(&["const", "type"])?;
            return Ok(vec![lit_json(c)]);
        }
        if let Some(e) = s.get("enum") {
            only(&["enum", "type"])?;
            return match e.as_array() {
                Some(list) if !list.is_empty() => Ok(list.iter().map(lit_json).collect()),
                _ => fail(path, "enum must be a non-empty array"),
            };
        }
        for any in ["anyOf", "oneOf"] {
            if let Some(list) = s.get(any) {
                only(&[any])?;
                let list = match list.as_array() {
                    Some(l) if !l.is_empty() => l,
                    _ => return fail(path, format!("{any} must be a non-empty array")),
                };
                return list.iter().enumerate().map(|(i, x)| Ok(vec![self.visit(x, &format!("{path}/{any}/{i}"))?])).collect();
            }
        }
        let Some(t) = s.get("type") else {
            if let Some(k) = keys.first() {
                return fail(path, format!("\"{k}\" without a type is not supported"));
            }
            return Ok(vec![vec![self.b.value()]]);
        };
        let types: Vec<&Json> = match t {
            Json::Array(a) => a.iter().collect(),
            t => vec![t],
        };
        if types.is_empty() {
            return fail(path, "type must not be an empty list");
        }
        let mut allowed = vec!["type"];
        let mut names = Vec::new();
        for t in types {
            match t.as_str().and_then(|n| keywords(n).map(|k| (n, k))) {
                Some((n, k)) => {
                    allowed.extend_from_slice(k);
                    names.push(n);
                }
                None => return fail(path, format!("type {t} is not a JSON Schema type")),
            }
        }
        only(&allowed)?;
        names.into_iter().map(|t| self.typed(t, s, path)).collect()
    }

    /// allOf, for objects: one object with every member's properties, in the
    /// order met, and every member's required keys.
    fn merged(&self, s: Obj<'a>, path: &str) -> Result<Merged<'a>, GrammarError> {
        let all_of = match s.get("allOf").and_then(Json::as_array) {
            Some(a) if !a.is_empty() => a,
            _ => return fail(path, "allOf must be a non-empty array"),
        };
        let mut members = vec![Obj { entries: s.entries, skip_all_of: true }];
        for (i, m) in all_of.iter().enumerate() {
            let mut at = m;
            let mut hops = 0;
            while let Json::Object(o) = at {
                let obj = Obj { entries: o, skip_all_of: false };
                let Some(r) = obj.get("$ref") else { break };
                if obj.keys().len() != 1 {
                    break;
                }
                hops += 1;
                if hops > 32 {
                    return fail(path, "allOf: $ref goes round in a circle");
                }
                let Some(r) = r.as_str() else { return fail(path, "$ref must be a string") };
                at = self.resolve(r, path)?;
            }
            match at {
                Json::Object(o) => members.push(Obj { entries: o, skip_all_of: false }),
                _ => return fail(path, format!("allOf/{i} is not a schema object")),
            }
        }
        let real: Vec<Obj<'a>> = members.into_iter().filter(|m| !m.keys().is_empty()).collect();
        if real.len() == 1 {
            return Ok(Merged::One(real[0]));
        }
        let mut props: Vec<(&'a str, &'a Json)> = Vec::new();
        let mut required: Vec<&'a Json> = Vec::new();
        let mut prop_names: HashSet<&'a str> = HashSet::new();
        let mut required_names: HashSet<&'a str> = HashSet::new();
        for m in real {
            for k in m.keys() {
                if !["type", "properties", "required", "additionalProperties"].contains(&k) {
                    return fail(path, format!("allOf joins objects only: \"{k}\" is not supported in it"));
                }
            }
            if m.get("type").is_some_and(|t| t.as_str() != Some("object")) {
                return fail(path, "allOf joins objects only");
            }
            if m.get("additionalProperties").is_some_and(|a| *a != Json::Bool(false)) {
                return fail(path, "allOf: additionalProperties beside properties is not supported");
            }
            match m.get("properties") {
                None => {}
                Some(Json::Object(p)) => {
                    for (k, v) in p {
                        if !prop_names.insert(k) {
                            return fail(path, format!("allOf: the key {} is in two members", quoted(k)));
                        }
                        props.push((k, v));
                    }
                }
                Some(_) => return fail(path, "properties must be an object"),
            }
            if props.len() > MAX_PROPERTIES {
                return fail(path, format!("more than {MAX_PROPERTIES} properties or required keys"));
            }
            if let Some(Json::Array(r)) = m.get("required") {
                for x in r {
                    // A key that is not a string is kept, to be refused by name later.
                    if x.as_str().is_none_or(|k| required_names.insert(k)) {
                        required.push(x);
                    }
                    if required.len() > MAX_PROPERTIES {
                        return fail(path, format!("more than {MAX_PROPERTIES} properties or required keys"));
                    }
                }
            }
        }
        Ok(Merged::Object { props, required })
    }

    /// minimum / maximum as whole numbers `lo..=hi` (either may be infinite),
    /// or `None` when there is none.
    fn bounds(&self, s: Obj<'a>, path: &str, integer: bool) -> Result<Option<(f64, f64)>, GrammarError> {
        let num = |key: &str| -> Result<Option<f64>, GrammarError> {
            let Some(v) = s.get(key) else { return Ok(None) };
            let v = match v {
                Json::Number(n) if n.is_finite() => *n,
                _ => return fail(path, format!("{key} must be a number")),
            };
            if v.abs() > 1e15 {
                return fail(path, format!("{key} is beyond 1e15"));
            }
            if !integer && v.fract() != 0.0 {
                return fail(
                    path,
                    format!("{key} on a number must be a whole number ({} is not supported)", json::number_string(v)),
                );
            }
            Ok(Some(v))
        };
        let (min, max, xmin, xmax) = (num("minimum")?, num("maximum")?, num("exclusiveMinimum")?, num("exclusiveMaximum")?);
        if min.is_none() && max.is_none() && xmin.is_none() && xmax.is_none() {
            return Ok(None);
        }
        let mut lo = min.map_or(f64::NEG_INFINITY, f64::ceil);
        let mut hi = max.map_or(f64::INFINITY, f64::floor);
        if let Some(x) = xmin {
            lo = lo.max(x.floor() + 1.0);
        }
        if let Some(x) = xmax {
            hi = hi.min(x.ceil() - 1.0);
        }
        if lo > hi {
            return fail(path, "the range is empty");
        }
        Ok(Some((lo, hi)))
    }

    fn typed(&mut self, t: &str, s: Obj<'a>, path: &str) -> Result<Vec<Sym>, GrammarError> {
        Ok(match t {
            "null" => lit(b"null"),
            "boolean" => vec![Sym::Rule(self.b.once("boolean", |_, _| vec![lit(b"true"), lit(b"false")]))],
            "integer" => match self.bounds(s, path, true)? {
                Some((lo, hi)) => {
                    let alts = self.b.integer_range(lo, hi);
                    vec![Sym::Rule(self.b.add(format!("{path}/integer"), alts))]
                }
                None => vec![self.b.integer()],
            },
            "number" => match self.bounds(s, path, false)? {
                Some((lo, hi)) => {
                    let alts = self.b.number_range(lo, hi);
                    vec![Sym::Rule(self.b.add(format!("{path}/number"), alts))]
                }
                None => vec![self.b.number()],
            },
            "string" => {
                if s.has("pattern") || s.has("format") {
                    if s.has("minLength") || s.has("maxLength") {
                        return fail(
                            path,
                            "minLength / maxLength beside pattern or format is not supported: put the length in the pattern",
                        );
                    }
                    if s.has("pattern") && s.has("format") {
                        return fail(path, "pattern beside format is not supported");
                    }
                    let src = if let Some(f) = s.get("format") {
                        match FORMATS.iter().find(|(n, _)| Some(*n) == f.as_str()) {
                            Some((_, p)) => *p,
                            None => {
                                let names: Vec<&str> = FORMATS.iter().map(|(n, _)| *n).collect();
                                return fail(path, format!("format {f} is not supported ({} are)", names.join(", ")));
                            }
                        }
                    } else {
                        match s.get("pattern").and_then(Json::as_str) {
                            Some(p) => p,
                            None => return fail(path, "pattern must be a string"),
                        }
                    };
                    let syms = match pattern_syms(self.b, src, &format!("{path}/pattern")) {
                        Ok(syms) => syms,
                        Err(msg) => return fail(path, format!("pattern {}: {msg}", quoted(src))),
                    };
                    let mut out = vec![byte(b'"')];
                    out.extend(syms);
                    out.push(byte(b'"'));
                    return Ok(out);
                }
                let min = self.count(s, "minLength", path, 0)?;
                let max = self.count(s, "maxLength", path, INF)?;
                if max < min {
                    return fail(path, "maxLength is below minLength");
                }
                vec![self.b.string(min, max)]
            }
            "array" => {
                let min = self.count(s, "minItems", path, 0)?;
                let max = self.count(s, "maxItems", path, INF)?;
                if max < min {
                    return fail(path, "maxItems is below minItems");
                }
                let item = match s.get("items") {
                    Some(items) => self.visit(items, &format!("{path}/items"))?,
                    None => self.b.value(),
                };
                vec![self.b.list(&format!("{path}/array"), item, min, max)]
            }
            _ => {
                let props = match s.get("properties") {
                    None => Vec::new(),
                    Some(Json::Object(p)) => p.iter().map(|(k, v)| (k.as_str(), v)).collect(),
                    Some(_) => return fail(path, "properties must be an object"),
                };
                let required = match s.get("required") {
                    None => Vec::new(),
                    Some(Json::Array(r)) => r.iter().collect(),
                    Some(_) => return fail(path, "required must be an array"),
                };
                self.object_parts(props, required, s.get("additionalProperties"), path)?
            }
        })
    }

    fn object_parts(
        &mut self,
        props: Vec<(&'a str, &'a Json)>,
        required: Vec<&'a Json>,
        extra: Option<&'a Json>,
        path: &str,
    ) -> Result<Vec<Sym>, GrammarError> {
        if props.len() > MAX_PROPERTIES || required.len() > MAX_PROPERTIES {
            return fail(path, format!("more than {MAX_PROPERTIES} properties or required keys"));
        }
        let names: HashSet<&str> = props.iter().map(|(k, _)| *k).collect();
        for r in &required {
            if !r.as_str().is_some_and(|r| names.contains(r)) {
                return fail(path, format!("required key {r} is not in properties"));
            }
        }
        if props.is_empty() {
            // No keys named: any object, its values free or as additionalProperties says.
            let value = match extra {
                Some(Json::Bool(false)) => return Ok(vec![byte(b'{'), byte(b'}')]),
                None | Some(Json::Bool(true)) => self.b.value(),
                Some(x) => self.visit(x, &format!("{path}/additionalProperties"))?,
            };
            return Ok(vec![self.b.map(&format!("{path}/map"), value)]);
        }
        if extra.is_some_and(|x| *x != Json::Bool(false)) {
            return fail(path, "additionalProperties beside properties is not supported: an object takes its listed keys only");
        }
        let n = props.len();
        let wanted: HashSet<&str> = required.iter().filter_map(|r| r.as_str()).collect();
        let is_req: Vec<bool> = props.iter().map(|(k, _)| wanted.contains(k)).collect();
        let ws = self.b.ws();
        // pair[i]: one key and its value, as a rule of its own.
        let mut pair = Vec::with_capacity(n);
        for (k, v) in &props {
            let mut p = lit(quoted(k).as_bytes());
            p.push(byte(b':'));
            p.push(ws);
            p.push(self.visit(v, &format!("{path}/properties/{k}"))?);
            pair.push(Sym::Rule(self.b.add(format!("{path}/pair{}", pair.len()), vec![p])));
            if let Err(msg) = self.b.check() {
                return fail(path, msg);
            }
        }
        // rest[i]: the keys from i on, each after a comma; keys[i]: the same
        // with no comma before the first. An optional key may be skipped.
        let rest: Vec<usize> = (0..=n).map(|i| self.b.reserve(format!("{path}/rest{i}"))).collect();
        let keys: Vec<usize> = (0..=n).map(|i| self.b.reserve(format!("{path}/keys{i}"))).collect();
        for i in 0..=n {
            if i == n {
                self.b.define(rest[i], vec![Vec::new()]);
                self.b.define(keys[i], vec![Vec::new()]);
                continue;
            }
            let mut with = vec![vec![byte(b','), ws, pair[i], Sym::Rule(rest[i + 1])]];
            let mut first = vec![vec![pair[i], Sym::Rule(rest[i + 1])]];
            if !is_req[i] {
                with.push(vec![Sym::Rule(rest[i + 1])]);
                first.push(vec![Sym::Rule(keys[i + 1])]);
            }
            self.b.define(rest[i], with);
            self.b.define(keys[i], first);
        }
        if let Err(msg) = self.b.check() {
            return fail(path, msg);
        }
        Ok(vec![byte(b'{'), Sym::Rule(keys[0]), byte(b'}')])
    }
}

/// `%XX` escapes in a `$ref` (JSON Pointer in a URI fragment) back to bytes.
fn percent_decode(s: &str) -> Option<String> {
    if !s.contains('%') {
        return Some(s.to_string());
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let h = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(h, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

// ── Tool calls ──────────────────────────────────────────────────────────────

/// How a model lays out its tool calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallKind {
    /// One call an object, each between a marker and `close`, on lines of their own (Qwen, SmolLM3).
    Blocks,
    /// One JSON list of calls after the marker (Granite, Mistral).
    List,
    /// The reply is one call, with no marker (Llama 3).
    Object,
}

/// How a model writes a tool call, as far as a grammar needs to know (see [`tool_call_grammar`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallForm {
    pub kind: ToolCallKind,
    /// The token that opens a call (`Blocks`, `List`). The grammar begins after it.
    pub marker: Option<String>,
    /// `Blocks`: the text that closes a call.
    pub close: Option<String>,
    /// The key the arguments are under: `arguments` or `parameters`.
    pub args_key: String,
}

/// One tool a call may name.
#[derive(Clone, Copy, Debug)]
pub struct Tool<'a> {
    pub name: &'a str,
    /// Its arguments' JSON Schema; none means it takes `{}`.
    pub parameters: Option<&'a Json>,
}

/// A grammar for the tool calls of a reply, from just after the marker that
/// opens the first one: each call names one of `tools` and its arguments are
/// JSON that tool's `parameters` schema accepts ([`json_schema_grammar`]'s
/// rules: listed properties only, in the order written, on one line). A tool
/// with no schema takes `{}`. A schema that cannot be enforced is refused by
/// name. With `at_least_one` false a list may be empty.
pub fn tool_call_grammar(tools: &[Tool<'_>], form: &ToolCallForm, at_least_one: bool) -> Result<Grammar, GrammarError> {
    if tools.is_empty() {
        return Err(GrammarError("tool_call_grammar: no tools".into()));
    }
    let no_args = Json::Object(vec![
        ("type".into(), Json::String("object".into())),
        ("properties".into(), Json::Object(Vec::new())),
        ("additionalProperties".into(), Json::Bool(false)),
    ]);
    let mut b = Builder::new();
    let ws = b.ws();
    let mut calls = Vec::new();
    for t in tools {
        let mut a = lit(b"{\"name\":");
        a.push(ws);
        a.extend(lit(quoted(t.name).as_bytes()));
        a.push(byte(b','));
        a.push(ws);
        a.extend(lit(format!("\"{}\":", form.args_key).as_bytes()));
        a.push(ws);
        a.push(schema_sym(&mut b, t.parameters.unwrap_or(&no_args), &format!("tool {}", t.name))?);
        a.push(byte(b'}'));
        calls.push(a);
    }
    let call = b.add("call", calls);
    let nl = Sym::Rule(b.add("nl", vec![vec![], vec![byte(b'\n')]]));
    let root = match form.kind {
        ToolCallKind::Object => call,
        ToolCallKind::List => {
            let more = b.reserve("more-calls");
            b.define(more, vec![vec![], vec![byte(b','), ws, Sym::Rule(call), Sym::Rule(more)]]);
            // A model may open a list and call nothing (Granite, after an answer in text): [] unless a call is required.
            let mut alts = vec![vec![byte(b'['), Sym::Rule(call), Sym::Rule(more), byte(b']')]];
            if !at_least_one {
                alts.push(vec![byte(b'['), byte(b']')]);
            }
            b.add("calls", alts)
        }
        ToolCallKind::Blocks => {
            let mut block = vec![nl, Sym::Rule(call), nl];
            block.extend(lit(form.close.as_deref().unwrap_or("").as_bytes()));
            let more = b.reserve("more-calls");
            let mut again = vec![nl];
            again.extend(lit(form.marker.as_deref().unwrap_or("").as_bytes()));
            again.extend_from_slice(&block);
            again.push(Sym::Rule(more));
            b.define(more, vec![vec![], again]);
            let mut first = block;
            first.push(Sym::Rule(more));
            b.add("calls", vec![first])
        }
    };
    b.check().map_err(|msg| GrammarError(format!("tool calls: {msg}")))?;
    Ok(b.grammar(root))
}

/// The grammar as GBNF text, to give another runtime the same constraint.
/// GBNF classes are characters, not bytes, so the UTF-8 rule is written as
/// one class of every non-ASCII character.
pub fn to_gbnf(g: &Grammar) -> String {
    let name = |r: usize| if r == g.root { "root".to_string() } else { format!("r{r}") };
    let sym = |s: &Sym| -> String {
        match s {
            Sym::Rule(r) => name(*r),
            Sym::Set(set) => {
                let mut out = String::from("[");
                let mut b = 0usize;
                while b < 256 {
                    if !set.contains(b as u8) {
                        b += 1;
                        continue;
                    }
                    let mut e = b;
                    while e + 1 < 256 && set.contains((e + 1) as u8) {
                        e += 1;
                    }
                    if e > b {
                        out.push_str(&format!("\\x{b:02X}-\\x{e:02X}"));
                    } else {
                        out.push_str(&format!("\\x{b:02X}"));
                    }
                    b = e + 1;
                }
                out.push(']');
                out
            }
        }
    };
    let mut out = String::new();
    for (r, alts) in g.rules.iter().enumerate() {
        let body = if Some(r) == g.utf8_rule {
            "[\\x80-\\U0010FFFF]".to_string()
        } else {
            let a: Vec<String> = alts
                .iter()
                .map(|a| if a.is_empty() { "\"\"".to_string() } else { a.iter().map(sym).collect::<Vec<_>>().join(" ") })
                .collect();
            a.join(" | ")
        };
        out.push_str(&format!("{} ::= {body}\n", name(r)));
    }
    out
}

// ── Tokens ──────────────────────────────────────────────────────────────────

/// The vocabulary's byte strings in sorted order, with the length of the
/// prefix each shares with the one before it. Walking them in this order, a
/// token starts from the state its predecessor reached at the end of that
/// prefix, and a prefix the grammar refuses is refused once for every token
/// under it.
///
/// Built once per model and shared (an `Arc`) by every matcher. From the
/// engine's tokenizer: one entry per id, `token_bytes(id)` for text tokens
/// and empty for control tokens (`is_control(id)`), which the grammar never
/// allows; end-of-generation tokens are passed to the matcher separately.
#[derive(Debug)]
pub struct TokenTable {
    vocab_size: usize,
    /// Token ids in byte order; tokens with no bytes (control tokens) are left out.
    order: Vec<u32>,
    bytes: Vec<u8>,
    /// `start[i] .. start[i+1]` is `order[i]`'s span in `bytes`.
    start: Vec<u32>,
    lcp: Vec<u32>,
    max_len: usize,
    /// By token id: its index in `order`, or `u32::MAX`.
    span: Vec<u32>,
}

impl TokenTable {
    /// One entry per token id: its bytes, empty for a token that has none.
    pub fn new<T: AsRef<[u8]>>(token_bytes: &[T]) -> TokenTable {
        let tb = |i: usize| token_bytes[i].as_ref();
        let mut ids: Vec<usize> = (0..token_bytes.len()).filter(|&i| !tb(i).is_empty()).collect();
        ids.sort_by(|&p, &q| tb(p).cmp(tb(q)).then(p.cmp(&q)));
        let total: usize = ids.iter().map(|&i| tb(i).len()).sum();
        let mut t = TokenTable {
            vocab_size: token_bytes.len(),
            order: ids.iter().map(|&i| i as u32).collect(),
            bytes: Vec::with_capacity(total),
            start: Vec::with_capacity(ids.len() + 1),
            lcp: vec![0; ids.len()],
            max_len: 0,
            span: vec![u32::MAX; token_bytes.len()],
        };
        for (i, &id) in ids.iter().enumerate() {
            let tok = tb(id);
            t.start.push(t.bytes.len() as u32);
            t.bytes.extend_from_slice(tok);
            t.span[id] = i as u32;
            t.max_len = t.max_len.max(tok.len());
            if i > 0 {
                let prev = tb(ids[i - 1]);
                t.lcp[i] = prev.iter().zip(tok).take_while(|(a, b)| a == b).count() as u32;
            }
        }
        t.start.push(t.bytes.len() as u32);
        t
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The longest token, in bytes.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// A token's bytes, or `None` for one that has none (or is out of range).
    pub fn of(&self, id: u32) -> Option<&[u8]> {
        let i = *self.span.get(id as usize)?;
        if i == u32::MAX {
            return None;
        }
        Some(&self.bytes[self.start[i as usize] as usize..self.start[i as usize + 1] as usize])
    }
}

// ── Matching ────────────────────────────────────────────────────────────────

const DEAD: i32 = -1;
const UNKNOWN: i32 = -2;
/// The empty stack (returned from the root rule).
const EMPTY: u32 = u32::MAX;
/// No rule at a position.
const NO_RULE: u32 = u32::MAX;
/// Stacks a matcher may meet before it gives up: what its kept work may cost in memory.
const NODE_LIMIT: usize = 1 << 22;
/// What a matcher's stacks and states may take in memory, about, before it
/// gives up (the masks are bounded on their own by [`MASKS_KEPT`]).
const MEMORY_LIMIT: usize = 256 << 20;
/// About what one stack costs: its position, its parent, its entry in the index.
const NODE_BYTES: usize = 32;
/// About what one state costs besides its stacks: its 256 transitions and index entry.
const SET_BYTES: usize = 256 * 4 + 64;
/// Masks kept per matcher before the cache starts again.
const MASKS_KEPT: usize = 256;

/// A small fast hash (FxHash) for the matcher's integer keys: they come from
/// the matcher itself, not from outside, so a keyed hash buys nothing.
#[derive(Default, Clone, Copy)]
struct Fx(u64);

impl Fx {
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        for &b in chunks.remainder() {
            self.add(b as u64);
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type FxSet<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// Where a matcher stands, to put back with [`GrammarMatcher::restore`] (a
/// draft walked ahead and then taken back).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatcherState {
    state: u32,
    finished: bool,
}

/// One generation's position in a grammar.
///
/// A position is a set of stacks: each stack is where one way of reading the
/// output so far stands, the rule it is in and the rules to return to. Stacks
/// are shared and numbered (the same stack is the same number), so a set of
/// them is a list of numbers and can itself be numbered. Each numbered set
/// remembers where every byte leads, so the grammar is worked out once per
/// state and byte, and the token mask of a state is worked out once.
pub struct GrammarMatcher {
    table: Arc<TokenTable>,
    stop_ids: Vec<u32>,
    // Grammar, flattened: one position per symbol, plus one at each alternative's end.
    pos_set: Vec<ByteSet>,
    pos_rule: Vec<u32>,
    pos_end: Vec<bool>,
    /// rule -> first position of each alternative
    rule_alts: Vec<Vec<u32>>,
    // Stacks: (position, parent stack).
    node_pos: Vec<u32>,
    node_parent: Vec<u32>,
    node_id: FxMap<u64, u32>,
    // Sets of stacks.
    set_nodes: Vec<Box<[u32]>>,
    set_accept: Vec<bool>,
    set_trans: Vec<[i32; 256]>,
    set_id: FxMap<(bool, Box<[u32]>), u32>,
    masks: FxMap<u32, Box<[u32]>>,
    depth: Vec<u32>,
    state: u32,
    start: u32,
    finished: bool,
    /// About what the stacks and states take in memory, against [`MEMORY_LIMIT`].
    bytes: usize,
}

impl GrammarMatcher {
    /// A matcher at the start of `grammar`. `stop_ids` are the
    /// end-of-generation tokens, allowed exactly when the output is complete.
    pub fn new(grammar: &Grammar, table: Arc<TokenTable>, stop_ids: &[u32]) -> Result<GrammarMatcher, GrammarError> {
        let n_rules = grammar.rules.len();
        if grammar.root >= n_rules {
            return Err(GrammarError(format!("the grammar's root {} is not one of its {n_rules} rules", grammar.root)));
        }
        for &id in stop_ids {
            if id as usize >= table.vocab_size() {
                return Err(GrammarError(format!("stop token {id} is outside the vocabulary of {}", table.vocab_size())));
            }
        }
        let mut m = GrammarMatcher {
            stop_ids: stop_ids.to_vec(),
            pos_set: Vec::new(),
            pos_rule: Vec::new(),
            pos_end: Vec::new(),
            rule_alts: Vec::with_capacity(n_rules),
            node_pos: Vec::new(),
            node_parent: Vec::new(),
            node_id: FxMap::default(),
            set_nodes: Vec::new(),
            set_accept: Vec::new(),
            set_trans: Vec::new(),
            set_id: FxMap::default(),
            masks: FxMap::default(),
            depth: vec![0; table.max_len() + 1],
            table,
            state: 0,
            start: 0,
            finished: false,
            bytes: 0,
        };
        for alts in &grammar.rules {
            let mut starts = Vec::with_capacity(alts.len());
            for alt in alts {
                starts.push(m.pos_set.len() as u32);
                for s in alt {
                    match *s {
                        Sym::Set(set) => {
                            m.pos_set.push(set);
                            m.pos_rule.push(NO_RULE);
                        }
                        Sym::Rule(r) => {
                            if r >= n_rules {
                                return Err(GrammarError(format!("a grammar rule refers to rule {r}, which does not exist")));
                            }
                            m.pos_set.push(ByteSet::EMPTY);
                            m.pos_rule.push(r as u32);
                        }
                    }
                    m.pos_end.push(false);
                }
                m.pos_set.push(ByteSet::EMPTY);
                m.pos_rule.push(NO_RULE);
                m.pos_end.push(true);
            }
            m.rule_alts.push(starts);
        }
        let mut first = Vec::new();
        for k in 0..m.rule_alts[grammar.root].len() {
            let p = m.rule_alts[grammar.root][k];
            first.push(m.node(p, EMPTY)?);
        }
        let s = m.close(first)?;
        if s == DEAD {
            return Err(GrammarError("the grammar accepts nothing".into()));
        }
        m.state = s as u32;
        m.start = m.state;
        Ok(m)
    }

    /// Back to the start, for a new output of the same grammar. What was
    /// worked out stays: the states met, where their bytes lead, their masks.
    pub fn reset(&mut self) {
        self.state = self.start;
        self.finished = false;
    }

    /// Where the output stands, to put back with [`GrammarMatcher::restore`].
    pub fn save(&self) -> MatcherState {
        MatcherState { state: self.state, finished: self.finished }
    }

    pub fn restore(&mut self, saved: MatcherState) {
        self.state = saved.state;
        self.finished = saved.finished;
    }

    /// How many stacks have been met: what the kept work costs in memory.
    pub fn size(&self) -> usize {
        self.node_pos.len()
    }

    /// The vocabulary the masks cover.
    pub fn table(&self) -> &Arc<TokenTable> {
        &self.table
    }

    fn node(&mut self, pos: u32, parent: u32) -> Result<u32, GrammarError> {
        let key = ((pos as u64) << 32) | parent.wrapping_add(1) as u64;
        if let Some(&id) = self.node_id.get(&key) {
            return Ok(id);
        }
        let id = self.node_pos.len();
        self.bytes += NODE_BYTES;
        if id >= NODE_LIMIT - 1 || self.bytes > MEMORY_LIMIT {
            return Err(GrammarError("grammar state grew past its limit".into()));
        }
        self.node_pos.push(pos);
        self.node_parent.push(parent);
        self.node_id.insert(key, id as u32);
        Ok(id as u32)
    }

    /// The set of stacks waiting on a byte that `start` leads to, numbered.
    /// [`DEAD`] if there is none and the output is not complete.
    fn close(&mut self, mut work: Vec<u32>) -> Result<i32, GrammarError> {
        let mut out = Vec::new();
        let mut visited = FxSet::default();
        let mut accept = false;
        while let Some(n) = work.pop() {
            if n == EMPTY {
                accept = true; // returned from the root rule
                continue;
            }
            if !visited.insert(n) {
                continue;
            }
            let (pos, parent) = (self.node_pos[n as usize], self.node_parent[n as usize]);
            if self.pos_end[pos as usize] {
                work.push(parent);
                continue;
            }
            let rule = self.pos_rule[pos as usize];
            if rule == NO_RULE {
                out.push(n);
                continue;
            }
            // Into the rule, to come back to the symbol after it. When nothing
            // follows it, come back to the caller's caller instead: a rule that
            // ends by calling itself then keeps one stack however long it runs,
            // and the state inside a long string is the same state throughout.
            let ret = if self.pos_end[pos as usize + 1] { parent } else { self.node(pos + 1, parent)? };
            for k in 0..self.rule_alts[rule as usize].len() {
                let p = self.rule_alts[rule as usize][k];
                work.push(self.node(p, ret)?);
            }
        }
        if out.is_empty() && !accept {
            return Ok(DEAD);
        }
        out.sort_unstable();
        let key = (accept, out.into_boxed_slice());
        if let Some(&id) = self.set_id.get(&key) {
            return Ok(id as i32);
        }
        self.bytes += SET_BYTES + 2 * 4 * key.1.len();
        if self.bytes > MEMORY_LIMIT {
            return Err(GrammarError("grammar state grew past its limit".into()));
        }
        let id = self.set_nodes.len() as u32;
        self.set_nodes.push(key.1.clone());
        self.set_accept.push(accept);
        self.set_trans.push([UNKNOWN; 256]);
        self.set_id.insert(key, id);
        Ok(id as i32)
    }

    fn step(&mut self, set: u32, byte: u8) -> Result<i32, GrammarError> {
        let to = self.set_trans[set as usize][byte as usize];
        if to != UNKNOWN {
            return Ok(to);
        }
        let mut next = Vec::new();
        for k in 0..self.set_nodes[set as usize].len() {
            let n = self.set_nodes[set as usize][k] as usize;
            let pos = self.node_pos[n];
            if self.pos_set[pos as usize].contains(byte) {
                next.push(self.node(pos + 1, self.node_parent[n])?);
            }
        }
        let to = if next.is_empty() { DEAD } else { self.close(next)? };
        self.set_trans[set as usize][byte as usize] = to;
        Ok(to)
    }

    /// True when the output so far is a whole value (more may still be allowed).
    pub fn complete(&self) -> bool {
        self.finished || self.set_accept[self.state as usize]
    }

    /// The tokens allowed next: bit `id & 31` of word `id >> 5`, the
    /// `allowed` of [`crate::sample::Sampler::pick`]. Stop tokens are allowed
    /// when the output is complete.
    ///
    /// `None` when the output is complete and nothing can follow, or after a
    /// stop token: generation ends there (the caller stops rather than
    /// sampling unconstrained). An error when no token of the vocabulary can
    /// continue an incomplete output.
    #[allow(clippy::should_implement_trait)] // PWL's name; this is not an iterator
    pub fn next(&mut self) -> Result<Option<&[u32]>, GrammarError> {
        if self.finished || self.set_nodes[self.state as usize].is_empty() {
            return Ok(None);
        }
        if !self.masks.contains_key(&self.state) {
            if self.masks.len() >= MASKS_KEPT {
                self.masks.clear();
            }
            match self.mask_of(self.state)? {
                Some(mask) => {
                    self.masks.insert(self.state, mask);
                }
                None => {
                    // Complete, and no token continues it: the end.
                    if self.set_accept[self.state as usize] {
                        self.finished = true;
                        return Ok(None);
                    }
                    return Err(GrammarError(
                        "structured output: no token in the vocabulary can continue the output here".into(),
                    ));
                }
            }
        }
        Ok(self.masks.get(&self.state).map(|m| &m[..]))
    }

    fn mask_of(&mut self, set: u32) -> Result<Option<Box<[u32]>>, GrammarError> {
        let table = Arc::clone(&self.table);
        let mut depth = std::mem::take(&mut self.depth);
        let mut mask = vec![0u32; table.vocab_size.div_ceil(32)].into_boxed_slice();
        let walked = self.walk_tokens(&table, &mut depth, set, &mut mask);
        self.depth = depth;
        let mut any = walked?;
        if self.set_accept[set as usize] {
            for &id in &self.stop_ids {
                mask[id as usize >> 5] |= 1 << (id & 31);
                any = true;
            }
        }
        Ok(any.then_some(mask))
    }

    /// Every token's bytes from state `set`, in table order, setting the bits
    /// of those the grammar takes whole. Stop tokens are left to the caller,
    /// so that one with bytes is still allowed only at the end.
    fn walk_tokens(&mut self, t: &TokenTable, depth: &mut [u32], set: u32, mask: &mut [u32]) -> Result<bool, GrammarError> {
        depth[0] = set;
        let mut alive = 0usize; // depth[0..=alive] are the states along the previous token's bytes, none dead
        let mut any = false;
        for i in 0..t.order.len() {
            let lcp = t.lcp[i] as usize;
            if lcp > alive {
                continue; // shares the byte the previous token died on
            }
            let from = t.start[i] as usize;
            let len = t.start[i + 1] as usize - from;
            let mut d = lcp;
            let mut s = depth[d];
            while d < len {
                let to = self.step(s, t.bytes[from + d])?;
                if to == DEAD {
                    break;
                }
                s = to as u32;
                d += 1;
                depth[d] = s;
            }
            alive = d;
            if d == len {
                let id = t.order[i];
                if !self.stop_ids.contains(&id) {
                    mask[id as usize >> 5] |= 1 << (id & 31);
                    any = true;
                }
            }
        }
        Ok(any)
    }

    /// Whether token `id` may come next, walked on its own (`next()` gives
    /// all of them at once). A matcher past its state limit allows nothing.
    pub fn allows(&mut self, id: u32) -> bool {
        if self.finished {
            return false;
        }
        if self.stop_ids.contains(&id) {
            return self.set_accept[self.state as usize];
        }
        let table = Arc::clone(&self.table);
        let Some(bytes) = table.of(id) else { return false };
        let mut s = self.state;
        for &b in bytes {
            match self.step(s, b) {
                Ok(to) if to != DEAD => s = to as u32,
                _ => return false,
            }
        }
        true
    }

    /// Advance by the token chosen.
    pub fn accept(&mut self, id: u32) -> Result<(), GrammarError> {
        if self.finished {
            return Err(GrammarError("structured output: a token after the end".into()));
        }
        if self.stop_ids.contains(&id) {
            if !self.set_accept[self.state as usize] {
                return Err(GrammarError(format!("structured output: stop token {id} before the output was complete")));
            }
            self.finished = true;
            return Ok(());
        }
        let table = Arc::clone(&self.table);
        let outside = || GrammarError(format!("structured output: token {id} is outside the grammar (the mask was not applied)"));
        let bytes = table.of(id).ok_or_else(outside)?;
        let mut s = self.state;
        for &b in bytes {
            let to = self.step(s, b)?;
            if to == DEAD {
                return Err(outside());
            }
            s = to as u32;
        }
        self.state = s;
        Ok(())
    }
}

impl fmt::Debug for GrammarMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrammarMatcher")
            .field("state", &self.state)
            .field("finished", &self.finished)
            .field("states", &self.set_nodes.len())
            .field("stacks", &self.node_pos.len())
            .finish()
    }
}

/// A test of whole outputs, one byte at a time: one matcher over a vocabulary
/// of the 256 single bytes, kept between calls so its work is shared.
#[derive(Debug)]
pub struct Acceptor {
    m: GrammarMatcher,
}

impl Acceptor {
    pub fn new(grammar: &Grammar) -> Result<Acceptor, GrammarError> {
        let singles: Vec<[u8; 1]> = (0..=255u8).map(|b| [b]).collect();
        Ok(Acceptor { m: GrammarMatcher::new(grammar, Arc::new(TokenTable::new(&singles)), &[])? })
    }

    /// Whether `text` is a whole output of the grammar.
    pub fn accepts(&mut self, text: &[u8]) -> bool {
        self.m.reset();
        for &b in text {
            if !self.m.allows(b as u32) || self.m.accept(b as u32).is_err() {
                return false;
            }
        }
        self.m.complete()
    }
}

/// True if `text` is a whole output of the grammar.
pub fn grammar_accepts(grammar: &Grammar, text: &[u8]) -> bool {
    Acceptor::new(grammar).is_ok_and(|mut a| a.accepts(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> Json {
        Json::parse(src).unwrap_or_else(|e| panic!("{src}: {e}"))
    }

    fn grammar(src: &str) -> Grammar {
        json_schema_grammar(&parse(src)).unwrap_or_else(|e| panic!("{src}: {e}"))
    }

    fn acceptor(src: &str) -> Acceptor {
        Acceptor::new(&grammar(src)).unwrap()
    }

    fn accepts(src: &str, text: &str) -> bool {
        grammar_accepts(&grammar(src), text.as_bytes())
    }

    /// The error a schema compiles to.
    fn refusal(src: &str) -> String {
        match json_schema_grammar(&parse(src)) {
            Ok(_) => panic!("{src} compiled"),
            Err(e) => e.0,
        }
    }

    /// A string schema with this pattern (built as a value, so the pattern's
    /// backslashes need no second escaping).
    fn pattern(re: &str) -> Json {
        Json::Object(vec![("type".into(), Json::String("string".into())), ("pattern".into(), Json::String(re.into()))])
    }

    fn check(schema: &Json, cases: &[(&str, bool)]) {
        let g = json_schema_grammar(schema).unwrap_or_else(|e| panic!("{schema}: {e}"));
        let mut a = Acceptor::new(&g).unwrap();
        for &(text, want) in cases {
            assert_eq!(a.accepts(text.as_bytes()), want, "{schema} on {text}");
        }
    }

    fn checks(src: &str, cases: &[(&str, bool)]) {
        check(&parse(src), cases);
    }

    #[test]
    fn any_json_value_for_an_empty_schema() {
        let mut a = acceptor("{}");
        for t in ["1", "-0.5e+10", r#""a\né é 日本""#, "true", "null", "[]", r#"[1, "a",[{}]]"#, r#"{"a": {"b":[null]}}"#] {
            assert!(a.accepts(t.as_bytes()), "{t}");
        }
        for t in [
            "", "01", "1.", "\"a", "\"\n\"", r#""\x""#, "[1,]", r#"{"a"}"#, "{a:1}", " 1", "1 ", r#"{"a":  1}"#, "[1 ,2]", "tru", "nulll",
        ] {
            assert!(!a.accepts(t.as_bytes()), "{t}");
        }
        // `true` as a schema is any value too.
        assert!(grammar_accepts(&json_schema_grammar(&Json::Bool(true)).unwrap(), b"[1]"));
    }

    #[test]
    fn strings_are_well_formed_utf8() {
        let g = grammar(r#"{"type": "string"}"#);
        let singles: Vec<[u8; 1]> = (0..=255u8).map(|b| [b]).collect();
        let table = Arc::new(TokenTable::new(&singles));
        let run = |bytes: &[u8]| {
            let mut m = GrammarMatcher::new(&g, table.clone(), &[]).unwrap();
            for &b in bytes {
                match m.next().unwrap() {
                    Some(mask) if (mask[b as usize >> 5] >> (b & 31)) & 1 == 1 => {}
                    _ => return false,
                }
                m.accept(b as u32).unwrap();
            }
            m.complete()
        };
        assert!(run(&[0x22, 0xC3, 0xA9, 0x22])); // "é"
        assert!(!run(&[0x22, 0xC3, 0x22])); // a lead byte alone
        assert!(!run(&[0x22, 0xA9, 0x22])); // a continuation byte alone
        assert!(run(&[0x22, 0xF0, 0x9F, 0x98, 0x80, 0x22])); // an emoji
        assert!(run(&[0x22, 0xED, 0x9F, 0xBF, 0x22])); // U+D7FF
        assert!(run(&[0x22, 0xF4, 0x8F, 0xBF, 0xBF, 0x22])); // U+10FFFF
        assert!(!run(&[0x22, 0xC0, 0xAF, 0x22])); // overlong
        assert!(!run(&[0x22, 0xE0, 0x80, 0xAF, 0x22])); // overlong
        assert!(!run(&[0x22, 0xED, 0xA0, 0x80, 0x22])); // a surrogate
        assert!(!run(&[0x22, 0xF4, 0x90, 0x80, 0x80, 0x22])); // above U+10FFFF
    }

    #[test]
    fn objects_take_listed_keys_in_order_and_may_leave_optional_ones_out() {
        checks(
            r#"{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}, "d": {"type": "null"}}, "required": ["b"]}"#,
            &[
                (r#"{"b":""}"#, true),
                (r#"{"a":1,"b":"x"}"#, true),
                (r#"{"a": 1, "b": "x", "c": true, "d": null}"#, true),
                (r#"{"b":"x","d":null}"#, true),
                ("{}", false),
                (r#"{"a":1}"#, false),
                (r#"{"b":"x","a":1}"#, false),
                (r#"{"b":"x","e":1}"#, false),
                (r#"{"b":"x",}"#, false),
                (r#"{"a":1.5,"b":"x"}"#, false),
                (r#"{"b":"x","b":"y"}"#, false),
            ],
        );
        assert!(accepts(r#"{"type": "object", "properties": {"a": {}}}"#, "{}"));
        assert!(!accepts(r#"{"type": "object", "properties": {"a": {}}, "required": ["a"]}"#, "{}"));
        // Two required keys around an optional one.
        checks(
            r#"{"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}, "z": {"type": "integer"}}, "required": ["x", "z"]}"#,
            &[(r#"{"x":1,"z":3}"#, true), (r#"{"x":1,"y":2,"z":3}"#, true), (r#"{"x":1,"y":2}"#, false), (r#"{"z":3}"#, false)],
        );
        // A key that needs escaping is written escaped.
        assert!(accepts(r#"{"type": "object", "properties": {"a\"b": {"type": "null"}}, "required": ["a\"b"]}"#, r#"{"a\"b":null}"#));
    }

    #[test]
    fn objects_without_properties_take_additional_properties_as_the_value_schema() {
        assert!(accepts(r#"{"type": "object"}"#, r#"{"x": [1]}"#));
        assert!(accepts(r#"{"type": "object", "additionalProperties": false}"#, "{}"));
        assert!(!accepts(r#"{"type": "object", "additionalProperties": false}"#, r#"{"x":1}"#));
        let m = r#"{"type": "object", "additionalProperties": {"type": "integer"}}"#;
        assert!(accepts(m, r#"{"x":1,"y":2}"#));
        assert!(!accepts(m, r#"{"x":"1"}"#));
    }

    #[test]
    fn arrays_with_item_bounds() {
        checks(
            r#"{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}"#,
            &[("[1,2]", true), ("[1, 2, 3]", true), ("[1]", false), ("[]", false), ("[1,2,3,4]", false), (r#"[1,"2"]"#, false)],
        );
        checks(r#"{"type": "array", "maxItems": 0}"#, &[("[]", true), ("[1]", false)]);
        checks(r#"{"type": "array", "maxItems": 1}"#, &[("[1]", true), ("[1,2]", false)]);
        checks(r#"{"type": "array", "minItems": 3}"#, &[("[1,2]", false), ("[1,2,3]", true), ("[1,2,3,4,5,6,7]", true)]);
        // Nested, each level with its own bounds.
        checks(
            r#"{"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 2}}"#,
            &[
                ("[[true,false]]", true),
                ("[[true,false], [false,false]]", true),
                ("[]", false),
                ("[[true]]", false),
                ("[[true,false,true]]", false),
                ("[[true,true],[true,true],[true,true]]", false),
                ("[[1,2]]", false),
            ],
        );
    }

    #[test]
    fn string_lengths_count_characters_not_bytes() {
        checks(
            r#"{"type": "string", "minLength": 1, "maxLength": 3}"#,
            &[("\"\"", false), ("\"a\"", true), ("\"日本語\"", true), (r#""\nAb""#, true), ("\"abcd\"", false)],
        );
    }

    #[test]
    fn numbers_and_integers() {
        let mut i = acceptor(r#"{"type": "integer"}"#);
        for t in ["0", "-7", "12", "1234567890123456"] {
            assert!(i.accepts(t.as_bytes()), "{t}");
        }
        for t in ["1.0", "007", "-", "12345678901234567", "1e3"] {
            assert!(!i.accepts(t.as_bytes()), "{t}");
        }
        let mut n = acceptor(r#"{"type": "number"}"#);
        for t in ["0", "-7.25", "1e3", "1.5E-10"] {
            assert!(n.accepts(t.as_bytes()), "{t}");
        }
        for t in [".5", "1.", "1e", "1e1234", "NaN"] {
            assert!(!n.accepts(t.as_bytes()), "{t}");
        }
    }

    #[test]
    fn enum_const_type_lists_any_of() {
        checks(
            r#"{"enum": ["red", "green", 3, null, {"a": 1}]}"#,
            &[
                ("\"red\"", true),
                ("\"green\"", true),
                ("3", true),
                ("null", true),
                (r#"{"a":1}"#, true),
                ("\"blue\"", false),
                ("red", false),
                ("4", false),
                ("\"re\"", false),
            ],
        );
        assert!(accepts(r#"{"const": "x\"y"}"#, r#""x\"y""#));
        assert!(accepts(r#"{"enum": [1.0, 2.50]}"#, "1"));
        assert!(accepts(r#"{"enum": [1.0, 2.50]}"#, "2.5"));
        assert!(!accepts(r#"{"enum": [1.0, 2.50]}"#, "1.0"));
        checks(r#"{"type": ["string", "null"]}"#, &[("null", true), ("\"a\"", true), ("1", false)]);
        checks(
            r#"{"anyOf": [{"type": "integer"}, {"type": "array", "items": {"type": "boolean"}}]}"#,
            &[("5", true), ("[true, false]", true), ("\"5\"", false)],
        );
        checks(r#"{"oneOf": [{"type": "null"}, {"type": "boolean"}]}"#, &[("null", true), ("false", true), ("0", false)]);
    }

    #[test]
    fn refs_into_defs_and_to_the_schema_itself() {
        let tree = r##"{"type": "object", "properties": {"name": {"type": "string"}, "kids": {"type": "array", "items": {"$ref": "#"}}}, "required": ["name"]}"##;
        assert!(accepts(tree, r#"{"name":"a","kids":[{"name":"b"},{"name":"c","kids":[]}]}"#));
        assert!(accepts(tree, r#"{"name":"a","kids":[{"name":"b","kids":[{"name":"c","kids":[{"name":"d"}]}]}]}"#));
        assert!(!accepts(tree, r#"{"name":"a","kids":[{"kids":[]}]}"#));
        let d = r##"{"$defs": {"p": {"type": "integer"}}, "type": "array", "items": {"$ref": "#/$defs/p"}}"##;
        assert!(accepts(d, "[1,2]"));
        assert!(!accepts(d, r#"["1"]"#));
        // Two definitions that refer to each other, and a pointer with an escaped key.
        let mutual = r##"{"$defs": {"a/b": {"type": "array", "items": {"$ref": "#/$defs/c"}, "maxItems": 1}, "c": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/a~1b"}]}}, "$ref": "#/$defs/c"}"##;
        checks(mutual, &[("null", true), ("[]", true), ("[[null]]", true), ("[[[[]]]]", true), ("[null,null]", false), ("[1]", false)]);
        assert!(refusal(r##"{"$ref": "#/$defs/missing"}"##).contains(r##"$ref "#/$defs/missing" not found"##));
    }

    #[test]
    fn patterns_anchored_or_not_written_as_json_writes_each_character() {
        let p = pattern;
        check(
            &p(r"^[A-Z]{2}-\d{3}$"),
            &[("\"AB-123\"", true), ("\"ab-123\"", false), ("\"AB-12\"", false), ("\"AB-1234\"", false), ("\"xAB-123\"", false), ("AB-123", false)],
        );
        // Unanchored: anywhere in the string.
        check(&p("cat"), &[("\"a cat sat\"", true), ("\"cat\"", true), ("\"a dog\"", false)]);
        check(&p("^cat"), &[("\"cats\"", true), ("\"a cat\"", false)]);
        check(&p("cat$"), &[("\"a cat\"", true), ("\"cats\"", false)]);
        // Groups, alternation, quantifiers.
        check(
            &p("^(ab|c)+d?(?:e{2,3})$"),
            &[("\"abee\"", true), ("\"cabcdeee\"", true), ("\"cee\"", true), ("\"ee\"", false), ("\"abe\"", false), ("\"abeeee\"", false), ("\"abddee\"", false)],
        );
        check(&p("^a|b$"), &[("\"axx\"", true), ("\"xxb\"", true), ("\"xax\"", false)]);
        check(&p("^a+?b*?$"), &[("\"aab\"", true), ("\"b\"", false)]);
        check(&p("^a{2,}$"), &[("\"a\"", false), ("\"aa\"", true), ("\"aaaaa\"", true)]);
        check(&p("^a{,2}$"), &[("\"a{,2}\"", true), ("\"aa\"", false)]); // not a quantifier: literal
        // A quote, a backslash and a line break in the pattern are escaped in the output.
        check(&p("^say \"hi\"$"), &[(r#""say \"hi\"""#, true), (r#""say "hi"""#, false)]);
        check(&p(r"^a\\b$"), &[(r#""a\\b""#, true)]);
        check(&p(r"^a\nb$"), &[(r#""a\nb""#, true)]);
        check(&p(r"^a\x41B$"), &[("\"aAB\"", true)]);
        check(&p("^a.b$"), &[(r#""a\nb""#, false), (r#""a\"b""#, true), ("\"aéb\"", true)]);
        check(&p("^[^a-z]+$"), &[("\"ÀB1\"", true), ("\"Ab\"", false)]);
        check(&p(r"^[\d_-]+$"), &[("\"1_-2\"", true), ("\"1a\"", false)]);
        check(&p(r"^\w+@\w+\.com$"), &[("\"ada@example.com\"", true), ("\"ada@example,com\"", false)]);
        check(&p(r"^é+é$"), &[("\"ééé\"", true)]);
        check(&p(r"^😀$"), &[("\"😀\"", true)]);
        // Each accepted string is one the real regular expression matches
        // (the expectations are what JavaScript's RegExp says).
        check(&p(r"(ab|c)+d"), &[("\"xxabd\"", true), ("\"cd\"", true), ("\"d\"", false)]);
        check(&p(r"^\s*-?\d+(\.\d+)?\s*$"), &[("\" -1.5 \"", true), ("\"1.\"", false), ("\"12\"", true)]);
        for bad in [
            "(a", "a)", "[a", r"\1", "(?=a)", r"a\b", "^a^", "*a", "a{3,1}", "[é]", "a{9999}", "{3}a", "a**", r"\ud83d", "a++", r"\q",
            "[z-a]", r"[a-\d]", r"\x4", "(?<n>a)",
        ] {
            match json_schema_grammar(&p(bad)) {
                Ok(_) => panic!("{bad} compiled"),
                Err(e) => assert!(e.0.contains("pattern"), "{bad}: {e}"),
            }
        }
        let deep = format!("{}a{}", "(".repeat(200), ")".repeat(200));
        assert!(json_schema_grammar(&p(&deep)).unwrap_err().0.contains("nested deeper"));
    }

    #[test]
    fn formats() {
        let f = |format: &str| parse(&format!(r#"{{"type": "string", "format": "{format}"}}"#));
        check(
            &f("date"),
            &[("\"2026-11-15\"", true), ("\"2026-13-01\"", false), ("\"2026-1-01\"", false), ("\"2026-11-32\"", false), ("\"20261115\"", false)],
        );
        check(
            &f("time"),
            &[("\"23:59:59Z\"", true), ("\"09:30:00.250+03:00\"", true), ("\"24:00:00Z\"", false), ("\"09:30:00\"", false)],
        );
        check(&f("date-time"), &[("\"1815-12-10T08:00:00Z\"", true), ("\"1815-12-10 08:00:00Z\"", false)]);
        check(
            &f("uuid"),
            &[("\"123e4567-e89b-12d3-a456-426614174000\"", true), ("\"123e4567e89b12d3a456426614174000\"", false)],
        );
        let e = refusal(r#"{"type": "string", "format": "email"}"#);
        assert!(e.contains(r#"format "email" is not supported (date, time, date-time, uuid are)"#), "{e}");
    }

    #[test]
    fn integer_ranges_checked_against_every_integer_near_the_bounds() {
        type Want = fn(i64) -> bool;
        let cases: [(&str, Want); 12] = [
            (r#""minimum": 0"#, |n| n >= 0),
            (r#""maximum": 0"#, |n| n <= 0),
            (r#""minimum": 1, "maximum": 5"#, |n| (1..=5).contains(&n)),
            (r#""minimum": 18, "maximum": 120"#, |n| (18..=120).contains(&n)),
            (r#""minimum": -7, "maximum": 12"#, |n| (-7..=12).contains(&n)),
            (r#""minimum": -250, "maximum": -99"#, |n| (-250..=-99).contains(&n)),
            (r#""minimum": 995"#, |n| n >= 995),
            (r#""maximum": -42"#, |n| n <= -42),
            (r#""exclusiveMinimum": 0, "exclusiveMaximum": 100"#, |n| n > 0 && n < 100),
            (r#""minimum": 1900, "maximum": 2026"#, |n| (1900..=2026).contains(&n)),
            (r#""minimum": 7, "maximum": 7"#, |n| n == 7),
            (r#""minimum": 0.5, "maximum": 3.5"#, |n| (1..=3).contains(&n)),
        ];
        for (range, want) in cases {
            let src = format!(r#"{{"type": "integer", {range}}}"#);
            let mut ok = acceptor(&src);
            for n in -1300..=2300i64 {
                assert_eq!(ok.accepts(n.to_string().as_bytes()), want(n), "{range}: {n}");
            }
            for t in ["01", "+1", "1.0", "-0", "", "1e2"] {
                assert!(!ok.accepts(t.as_bytes()), "{range}: {t}");
            }
        }
        assert!(accepts(r#"{"type": "integer", "minimum": 0}"#, "9999999999999999"));
        assert!(accepts(r#"{"type": "integer", "minimum": -1000000000000000}"#, "-1000000000000000"));
        assert!(!accepts(r#"{"type": "integer", "minimum": -1000000000000000}"#, "-1000000000000001"));
        assert!(refusal(r#"{"type": "integer", "minimum": 5, "maximum": 4}"#).contains("range is empty"));
        assert!(refusal(r#"{"type": "integer", "minimum": 1e16}"#).contains("minimum is beyond 1e15"));
        assert!(refusal(r#"{"type": "integer", "maximum": "3"}"#).contains("maximum must be a number"));
    }

    #[test]
    fn number_ranges_with_whole_number_bounds() {
        checks(
            r#"{"type": "number", "minimum": 0, "maximum": 1}"#,
            &[
                ("0", true),
                ("1", true),
                ("0.5", true),
                ("0.0", true),
                ("1.0", true),
                ("1.000", true),
                ("0.999", true),
                ("1.5", false),
                ("1.001", false),
                ("2", false),
                ("-0.5", false),
                ("-1", false),
                ("1e0", false),
                (".5", false),
                ("00.5", false),
            ],
        );
        checks(
            r#"{"type": "number", "minimum": -2, "maximum": 10}"#,
            &[
                ("-2", true),
                ("-2.0", true),
                ("-1.99", true),
                ("-0.5", true),
                ("0", true),
                ("9.99", true),
                ("10", true),
                ("10.0", true),
                ("-2.01", false),
                ("-3", false),
                ("10.5", false),
                ("11", false),
                ("100", false),
            ],
        );
        assert!(accepts(r#"{"type": "number", "minimum": 0}"#, "123456.75"));
        assert!(!accepts(r#"{"type": "number", "minimum": 0}"#, "-0.1"));
        assert!(accepts(r#"{"type": "number", "maximum": -1}"#, "-1.5"));
        assert!(!accepts(r#"{"type": "number", "maximum": -1}"#, "-0.5"));
        assert!(refusal(r#"{"type": "number", "minimum": 0.5}"#).contains("whole number (0.5 is not supported)"));
        assert!(refusal(r#"{"type": "number", "exclusiveMinimum": 0}"#).contains(r#""exclusiveMinimum" is not supported"#));
    }

    #[test]
    fn all_of_joins_objects() {
        let s = r##"{"$defs": {"base": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}, "allOf": [{"$ref": "#/$defs/base"}, {"properties": {"name": {"type": "string"}}, "required": ["name"]}]}"##;
        checks(s, &[(r#"{"id":1,"name":"a"}"#, true), (r#"{"name":"a"}"#, false), (r#"{"id":1}"#, false)]);
        assert!(accepts(r#"{"allOf": [{"type": "integer"}]}"#, "5"));
        assert!(accepts(r#"{"type": "integer", "allOf": [{"title": "n"}]}"#, "5"));
        assert!(refusal(r#"{"allOf": [{"type": "integer"}, {"type": "string"}]}"#).contains("allOf joins objects only"));
        assert!(refusal(r#"{"allOf": [{"properties": {"a": {}}}, {"properties": {"a": {}}}]}"#).contains("in two members"));
        assert!(refusal(r#"{"allOf": []}"#).contains("allOf must be a non-empty array"));
        // An allOf that takes in itself is refused, not followed for ever.
        assert!(refusal(r##"{"allOf": [{"$ref": "#"}]}"##).contains("nests deeper"));
    }

    #[test]
    fn refuses_what_it_would_not_enforce_by_name() {
        let has = |src: &str, want: &str| {
            let e = refusal(src);
            assert!(e.contains(want), "{src}: {e}");
        };
        has(r#"{"type": "integer", "multipleOf": 5}"#, r#"JSON Schema #: "multipleOf" is not supported here (with type)"#);
        has(r#"{"type": "array", "uniqueItems": true}"#, r#""uniqueItems""#);
        has(
            r#"{"type": "object", "properties": {"a": {"type": "string", "contentEncoding": "base64"}}}"#,
            r#"JSON Schema /properties/a: "contentEncoding" is not supported"#,
        );
        has(r#"{"type": "string", "pattern": "^a", "maxLength": 3}"#, "beside pattern");
        has(r#"{"type": "string", "pattern": "^a", "format": "date"}"#, "pattern beside format");
        has(r#"{"type": "object", "properties": {"a": {}}, "additionalProperties": true}"#, "additionalProperties");
        has(r#"{"type": "object", "properties": {}, "required": ["x"]}"#, r#"required key "x""#);
        has(r#"{"type": "text"}"#, r#"type "text" is not a JSON Schema type"#);
        has(r#"{"type": []}"#, "type must not be an empty list");
        has(r#"{"$ref": "https://example.com/s.json"}"#, "does not point into this schema");
        has(r#"{"not": {}}"#, r#""not" without a type is not supported"#);
        has(r#"{"enum": []}"#, "enum must be a non-empty array");
        has(r#"{"type": "string", "maxLength": 1e6}"#, "maxLength 1000000 is above the limit of 4096");
        has(r#"{"type": "string", "minLength": 2, "maxLength": 1}"#, "maxLength is below minLength");
        has(r#"{"type": "array", "minItems": -1}"#, "minItems must be a non-negative integer");
        has(r#"{"type": "array", "items": 5}"#, "JSON Schema /items: a schema must be an object or true");
        assert!(json_schema_grammar(&Json::Bool(false)).is_err());
        assert!(json_schema_grammar(&Json::Null).is_err());
    }

    #[test]
    fn a_matcher_reset_starts_again_and_keeps_its_masks() {
        let singles: Vec<[u8; 1]> = (0..=255u8).map(|b| [b]).collect();
        let table = Arc::new(TokenTable::new(&singles));
        let mut m = GrammarMatcher::new(&grammar(r#"{"type": "boolean"}"#), table, &[]).unwrap();
        let first = m.next().unwrap().unwrap().as_ptr();
        for c in b"true" {
            m.accept(*c as u32).unwrap();
        }
        assert!(m.next().unwrap().is_none());
        let size = m.size();
        m.reset();
        assert!(!m.complete());
        assert_eq!(m.next().unwrap().unwrap().as_ptr(), first);
        for c in b"false" {
            m.accept(*c as u32).unwrap();
        }
        assert!(m.complete());
        let after = m.size();
        m.reset();
        for c in b"true" {
            m.accept(*c as u32).unwrap();
        }
        for _ in b"false" {
            m.reset();
            m.accept(b'f' as u32).unwrap();
        }
        assert_eq!(m.size(), after);
        assert!(after >= size);
        // save and restore.
        m.reset();
        m.accept(b't' as u32).unwrap();
        let at = m.save();
        m.accept(b'r' as u32).unwrap();
        m.restore(at);
        assert!(!m.allows(b'u' as u32));
        assert!(m.allows(b'r' as u32));
    }

    #[test]
    fn gbnf_names_the_root_and_writes_every_rule() {
        let g = grammar(r#"{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}"#);
        let text = to_gbnf(&g);
        assert!(text.lines().any(|l| l.starts_with("root ::= ")), "{text}");
        assert_eq!(text.trim().lines().count(), g.rules.len());
        assert!(text.contains("[\\x80-\\U0010FFFF]"));
        assert!(text.contains("[\\x22]"));
    }

    // The tool calls of a reply.

    fn tools_schema() -> Json {
        parse(r#"{"type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f"]}}, "required": ["city"]}"#)
    }

    fn form(kind: ToolCallKind, marker: Option<&str>, close: Option<&str>, args_key: &str) -> ToolCallForm {
        ToolCallForm { kind, marker: marker.map(str::to_string), close: close.map(str::to_string), args_key: args_key.into() }
    }

    #[test]
    fn tool_calls_in_blocks_a_list_or_the_reply_itself() {
        let params = tools_schema();
        let tools = [Tool { name: "get_weather", parameters: Some(&params) }, Tool { name: "now", parameters: None }];
        let blocks = form(ToolCallKind::Blocks, Some("<tool_call>"), Some("</tool_call>"), "arguments");
        let mut ok = Acceptor::new(&tool_call_grammar(&tools, &blocks, true).unwrap()).unwrap();
        for (t, want) in [
            ("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", true),
            ("{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"unit\":\"c\"}}</tool_call>", true),
            ("\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>", true),
            ("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n", false),
            ("\n{\"name\": \"get_wether\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", false),
            ("\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>", false),
            ("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": 5}}\n</tool_call>", false),
            ("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": \"k\"}}\n</tool_call>", false),
            ("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"day\": 1}}\n</tool_call>", false),
            ("\n{\"name\": \"now\", \"arguments\": {\"x\": 1}}\n</tool_call>", false),
        ] {
            assert_eq!(ok.accepts(t.as_bytes()), want, "{t}");
        }

        let list = form(ToolCallKind::List, Some("[TOOL_CALLS]"), None, "arguments");
        let mut ok = Acceptor::new(&tool_call_grammar(&tools, &list, true).unwrap()).unwrap();
        assert!(ok.accepts(br#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#));
        assert!(ok.accepts(br#"[{"name": "now", "arguments": {}}, {"name": "get_weather", "arguments": {"city": "Oslo"}}]"#));
        assert!(!ok.accepts(b"[]"));
        assert!(!ok.accepts(br#"{"name": "now", "arguments": {}}"#));
        let mut maybe = Acceptor::new(&tool_call_grammar(&tools, &list, false).unwrap()).unwrap();
        assert!(maybe.accepts(b"[]"));
        assert!(maybe.accepts(br#"[{"name": "now", "arguments": {}}]"#));

        let object = form(ToolCallKind::Object, None, None, "parameters");
        let mut ok = Acceptor::new(&tool_call_grammar(&tools, &object, true).unwrap()).unwrap();
        assert!(ok.accepts(br#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#));
        assert!(!ok.accepts(br#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#));
    }

    #[test]
    fn a_tool_schema_that_cannot_be_enforced_is_refused_naming_the_tool() {
        let bad = parse(r#"{"type": "object", "properties": {"n": {"type": "number", "multipleOf": 3}}}"#);
        let blocks = form(ToolCallKind::Blocks, Some("<tool_call>"), Some("</tool_call>"), "arguments");
        let e = tool_call_grammar(&[Tool { name: "f", parameters: Some(&bad) }], &blocks, true).unwrap_err();
        assert!(e.0.contains("tool f/properties/n") && e.0.contains("multipleOf"), "{e}");
        assert!(tool_call_grammar(&[], &blocks, true).unwrap_err().0.contains("no tools"));
    }

    // The matcher over a vocabulary of multi-byte tokens.

    fn bit(mask: &[u32], id: usize) -> bool {
        (mask[id >> 5] >> (id & 31)) & 1 == 1
    }

    /// The tokens a mask allows, by id.
    fn allowed(mask: &[u32], n: usize) -> Vec<usize> {
        (0..n).filter(|&i| bit(mask, i)).collect()
    }

    #[test]
    fn a_tiny_vocabulary_allows_exactly_the_tokens_that_keep_the_output_valid() {
        // 0..8 are text, 9 is the end of generation (a control token: no bytes).
        let vocab: [&[u8]; 10] = [b"{", b"\"", b"a", b"\"a\"", b":", b"1", b"12", b"}", b" ", b""];
        let (open, quote, a, qaq, colon, one, twelve, close, space, stop) = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9);
        let table = Arc::new(TokenTable::new(&vocab));
        let g = grammar(r#"{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}"#);
        let mut m = GrammarMatcher::new(&g, table.clone(), &[stop as u32]).unwrap();
        let step = |m: &mut GrammarMatcher, want: &[usize], take: usize| {
            let mask = m.next().unwrap().expect("a mask");
            assert_eq!(allowed(mask, vocab.len()), want);
            for id in 0..vocab.len() {
                assert_eq!(m.allows(id as u32), want.contains(&id), "token {id}");
            }
            m.accept(take as u32).unwrap();
        };
        step(&mut m, &[open], open);
        // The key may come as one token or as its pieces; the required key may not be skipped.
        step(&mut m, &[quote, qaq], qaq);
        step(&mut m, &[colon], colon);
        step(&mut m, &[one, twelve, space], space);
        step(&mut m, &[one, twelve], twelve); // one space at most
        step(&mut m, &[one, twelve, close], close);
        // A closed object: complete, and nothing can follow, so there is no mask;
        // the stop token is still accepted.
        assert!(m.complete());
        assert!(m.next().unwrap().is_none());
        assert!(m.allows(stop as u32));
        m.accept(stop as u32).unwrap();
        assert!(m.accept(close as u32).is_err());

        // The same key in pieces.
        let mut m = GrammarMatcher::new(&g, table.clone(), &[stop as u32]).unwrap();
        for t in [open, quote, a, quote, colon, one] {
            assert!(bit(m.next().unwrap().unwrap(), t), "token {t}");
            m.accept(t as u32).unwrap();
        }
        assert!(!m.complete());
        assert!(!bit(m.next().unwrap().unwrap(), stop));

        // A number at the top level may stop or go on: the stop token is
        // allowed once the value is whole, and not before.
        let int = grammar(r#"{"type": "integer"}"#);
        let mut m = GrammarMatcher::new(&int, table.clone(), &[stop as u32]).unwrap();
        assert_eq!(allowed(m.next().unwrap().unwrap(), vocab.len()), [one, twelve]);
        assert!(m.accept(stop as u32).unwrap_err().0.contains("before the output was complete"));
        m.accept(one as u32).unwrap();
        assert_eq!(allowed(m.next().unwrap().unwrap(), vocab.len()), [one, twelve, stop]);
        m.accept(stop as u32).unwrap();
        assert!(m.next().unwrap().is_none());
        assert!(m.accept(one as u32).unwrap_err().0.contains("after the end"));
    }

    /// A small vocabulary of multi-byte tokens, some of which cross the
    /// borders between values (PWL's matcher test vocabulary).
    const VOCAB: [&str; 49] = [
        "{", "}", "{\"", "\"", "\":", "\": ", "\",", "\", \"", "\"}", "name", "age", "na", "me", "\"name", "\"age\":", " ", ",", ", ", "1", "23",
        "0", "-", ".5", "e", "true", "false", "null", "tr", "ue", "[", "]", "[]", "],", "A", "da", " Lovelace", "é", "\\", "\\n", "n", "\n",
        "<eos>", "<ctl>", "日", "{\"name\": \"", "}}", "\"}]", ":", "<pad>",
    ];

    struct Vocab {
        bytes: Vec<Vec<u8>>,
        table: Arc<TokenTable>,
        eos: usize,
        ctl: usize,
        e1: usize,
        e2: usize,
    }

    fn vocab() -> Vocab {
        let eos = VOCAB.iter().position(|t| *t == "<eos>").unwrap();
        let ctl = VOCAB.iter().position(|t| *t == "<ctl>").unwrap();
        let mut bytes: Vec<Vec<u8>> =
            VOCAB.iter().enumerate().map(|(i, t)| if i == eos || i == ctl { Vec::new() } else { t.as_bytes().to_vec() }).collect();
        // 'é' split across two tokens, as byte-level vocabularies do.
        bytes.push(vec![0xC3]);
        bytes.push(vec![0xA9]);
        let (e1, e2) = (bytes.len() - 2, bytes.len() - 1);
        let table = Arc::new(TokenTable::new(&bytes));
        Vocab { bytes, table, eos, ctl, e1, e2 }
    }

    fn id(t: &str) -> usize {
        VOCAB.iter().position(|v| *v == t).unwrap()
    }

    const PERSON: &str = r#"{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "boolean"}}}, "required": ["name", "age"]}"#;

    #[test]
    fn the_mask_equals_a_walk_of_every_token_on_its_own_along_random_outputs() {
        let v = vocab();
        let array = format!(r#"{{"type": "array", "items": {PERSON}, "maxItems": 2}}"#);
        for schema in [PERSON, "{}", array.as_str(), r#"{"type": "number"}"#] {
            let g = grammar(schema);
            let mut seed: u32 = 7;
            let mut rnd = |n: usize| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
                (seed >> 8) as usize % n
            };
            let (mut dead_ends, mut whole) = (0, 0);
            for _ in 0..40 {
                let mut m = GrammarMatcher::new(&g, v.table.clone(), &[v.eos as u32]).unwrap();
                let mut out: Vec<u8> = Vec::new();
                for _ in 0..60 {
                    // This vocabulary is not closed: after the token 'n' nothing
                    // spells "ull". A real one has every single byte.
                    let mask = match m.next() {
                        Err(e) => {
                            assert!(e.0.contains("no token in the vocabulary"), "{e}");
                            dead_ends += 1;
                            break;
                        }
                        Ok(None) => break,
                        Ok(Some(mask)) => mask.to_vec(),
                    };
                    let mut ok = Vec::new();
                    for t in 0..v.bytes.len() {
                        let want = m.allows(t as u32);
                        if t == v.eos {
                            assert_eq!(want, m.complete(), "a stop token allowed before the end, or refused at it");
                        }
                        if t == v.ctl {
                            assert!(!want, "a control token allowed");
                        }
                        assert_eq!(bit(&mask, t), want, "token {t} after {:?}", String::from_utf8_lossy(&out));
                        if want {
                            ok.push(t);
                        }
                    }
                    let pick = ok[rnd(ok.len())];
                    m.accept(pick as u32).unwrap();
                    if pick == v.eos {
                        break;
                    }
                    out.extend_from_slice(&v.bytes[pick]);
                }
                if m.complete() {
                    whole += 1;
                    let text = std::str::from_utf8(&out).expect("valid UTF-8");
                    assert!(Json::parse(text).is_ok(), "{text}");
                }
            }
            assert!(whole > 0, "{schema}: no output reached the end");
            assert!(dead_ends < 40, "{schema}");
        }
    }

    #[test]
    fn ends_when_the_value_is_whole_and_allows_a_stop_token_only_then() {
        let v = vocab();
        let mut m = GrammarMatcher::new(&grammar(PERSON), v.table.clone(), &[v.eos as u32]).unwrap();
        let mask = m.next().unwrap().unwrap().to_vec();
        assert!(!bit(&mask, v.eos));
        assert!(!bit(&mask, v.ctl));
        assert!(bit(&mask, id("{\"name\": \"")));
        assert!(bit(&mask, id("{\"")));
        assert!(!bit(&mask, id("}")));
        let feed = |m: &mut GrammarMatcher, toks: &[&str]| {
            for t in toks {
                assert!(bit(m.next().unwrap().unwrap(), id(t)), "{t}");
                m.accept(id(t) as u32).unwrap();
            }
        };
        feed(&mut m, &["{\"name\": \"", "A", "da", " Lovelace"]);
        // Half a character: only its other half may follow.
        m.accept(v.e1 as u32).unwrap();
        let mask = m.next().unwrap().unwrap().to_vec();
        assert!(bit(&mask, v.e2));
        assert!(!bit(&mask, id("\"")));
        assert!(!bit(&mask, id("A")));
        assert!(!bit(&mask, id("é")));
        m.accept(v.e2 as u32).unwrap();
        feed(&mut m, &["\", \"", "age", "\": ", "23"]);
        assert!(!m.complete());
        assert!(!bit(m.next().unwrap().unwrap(), id("}}")));
        feed(&mut m, &["}"]);
        assert!(m.complete());
        assert!(m.next().unwrap().is_none());
    }

    #[test]
    fn refuses_a_token_outside_the_grammar_and_a_stop_token_too_early() {
        let v = vocab();
        let mut m = GrammarMatcher::new(&grammar(PERSON), v.table.clone(), &[v.eos as u32]).unwrap();
        assert!(m.accept(v.eos as u32).unwrap_err().0.contains("before the output was complete"));
        assert!(m.accept(id("}") as u32).unwrap_err().0.contains("outside the grammar"));
        assert!(m.accept(v.ctl as u32).unwrap_err().0.contains("outside the grammar"));
        assert!(m.accept(9999).unwrap_err().0.contains("outside the grammar"));
        assert!(GrammarMatcher::new(&grammar(PERSON), v.table.clone(), &[9999]).is_err());
    }

    #[test]
    fn a_stop_token_with_bytes_is_still_allowed_only_at_the_end() {
        // A stop token spelled "1": allowed by its bytes inside an integer, but
        // as a stop token only once the value is whole.
        let table = Arc::new(TokenTable::new(&[b"1".as_slice(), b"2", b"1"]));
        let int = grammar(r#"{"type": "integer"}"#);
        let mut m = GrammarMatcher::new(&int, table, &[2]).unwrap();
        assert_eq!(allowed(m.next().unwrap().unwrap(), 3), [0, 1]);
        assert!(!m.allows(2));
        m.accept(0).unwrap();
        assert_eq!(allowed(m.next().unwrap().unwrap(), 3), [0, 1, 2]);
    }

    #[test]
    fn a_long_string_stays_in_one_state_so_its_mask_is_computed_once() {
        let v = vocab();
        let mut m = GrammarMatcher::new(&grammar(r#"{"type": "string"}"#), v.table.clone(), &[v.eos as u32]).unwrap();
        m.accept(id("\"") as u32).unwrap();
        let first = m.next().unwrap().unwrap().as_ptr();
        let size = m.size();
        for _ in 0..500 {
            m.accept(id("da") as u32).unwrap();
            assert_eq!(m.next().unwrap().unwrap().as_ptr(), first);
        }
        assert_eq!(m.size(), size);
    }

    #[test]
    fn the_token_table_sorts_and_shares_prefixes() {
        let t = TokenTable::new(&[b"ab".as_slice(), b"", b"a", b"abc", b"b"]);
        assert_eq!(t.vocab_size(), 5);
        assert_eq!(t.max_len(), 3);
        assert_eq!(t.order, [2, 0, 3, 4]);
        assert_eq!(t.lcp, [0, 1, 2, 0]);
        assert_eq!(t.of(3), Some(b"abc".as_slice()));
        assert_eq!(t.of(1), None);
        assert_eq!(t.of(99), None);
    }

    #[test]
    fn nested_repeats_in_a_pattern_are_refused_at_once() {
        for re in ["((a{4096}){4096}){4096}", "(a{0,4096}){0,4096}", "((ab){4096}){17}", "(a|b{4096}){0,4096}"] {
            let t = std::time::Instant::now();
            let e = json_schema_grammar(&pattern(re)).unwrap_err().0;
            assert!(e.contains("repeats multiplied out"), "{re}: {e}");
            assert!(t.elapsed().as_millis() < 500, "{re}: {:?}", t.elapsed());
        }
        // Up to the limit it compiles, without copying the repeated group.
        let g = json_schema_grammar(&pattern("^((ab){128}){256}$")).unwrap();
        let syms: usize = g.rules.iter().flatten().map(Vec::len).sum();
        assert!(syms < 10_000, "{syms}");
        check(&pattern("^(ab){2,3}c$"), &[(r#""ababc""#, true), (r#""abababc""#, true), (r#""abc""#, false), (r#""ababababc""#, false)]);
    }

    #[test]
    fn many_optional_properties_grow_in_line_with_their_count() {
        let props = |n: usize, len: usize| -> String {
            let p: Vec<String> = (0..n).map(|i| format!(r#""{i:0>len$}": {{"type": "integer"}}"#)).collect();
            format!(r#"{{"type": "object", "properties": {{{}}}}}"#, p.join(","))
        };
        let t = std::time::Instant::now();
        let g = json_schema_grammar(&parse(&props(3000, 100))).unwrap();
        let syms: usize = g.rules.iter().flatten().map(Vec::len).sum();
        assert!(syms <= MAX_SYMBOLS, "{syms}");
        assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
        let e = json_schema_grammar(&parse(&props(5000, 1))).unwrap_err().0;
        assert!(e.contains("more than 4096 properties"), "{e}");
        // Past the symbol limit: refused, not built.
        let e = json_schema_grammar(&parse(&props(4000, 200))).unwrap_err().0;
        assert!(e.contains("past its limit"), "{e}");
        // Optional keys may still be left out, required ones not.
        let src = r#"{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}, "c": {"type": "integer"}, "d": {"type": "integer"}}, "required": ["c"]}"#;
        checks(
            src,
            &[
                (r#"{"c":1}"#, true),
                (r#"{"a":1,"c":2,"d":3}"#, true),
                (r#"{"b":1,"c":2}"#, true),
                (r#"{"a":1,"b":2,"c":3,"d":4}"#, true),
                (r#"{"a":1}"#, false),
                (r#"{"a":1,"d":2}"#, false),
                (r#"{"c":1,"a":2}"#, false),
                (r#"{}"#, false),
            ],
        );
        checks(r#"{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}"#, &[("{}", true), (r#"{"b":1}"#, true), (r#"{"a":1,"b":1}"#, true), (r#"{,"b":1}"#, false)]);
    }

    #[test]
    fn many_long_strings_stop_at_the_grammar_limit() {
        // Every distinct length bound is a chain of its own rules.
        let p: Vec<String> = (0..200).map(|i| format!(r#""k{i}": {{"type": "string", "maxLength": {}}}"#, 4000 + i)).collect();
        let src = format!(r#"{{"type": "object", "properties": {{{}}}}}"#, p.join(","));
        let t = std::time::Instant::now();
        let e = json_schema_grammar(&parse(&src)).unwrap_err().0;
        assert!(e.contains("past its limit"), "{e}");
        assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
    }

    #[test]
    fn a_hand_made_grammar_and_its_errors() {
        // root ::= "a" root | "b"
        let g = Grammar {
            rules: vec![vec![vec![Sym::Set(ByteSet::range(b'a', b'a')), Sym::Rule(0)], vec![Sym::Set(ByteSet::range(b'b', b'b'))]]],
            names: vec!["root".into()],
            root: 0,
            utf8_rule: None,
        };
        let mut a = Acceptor::new(&g).unwrap();
        assert!(a.accepts(b"aaab"));
        assert!(!a.accepts(b"aaa"));
        let bad = Grammar { rules: vec![vec![vec![Sym::Rule(3)]]], names: vec!["root".into()], root: 0, utf8_rule: None };
        assert!(Acceptor::new(&bad).is_err());
        let nothing = Grammar { rules: vec![vec![]], names: vec!["root".into()], root: 0, utf8_rule: None };
        assert!(Acceptor::new(&nothing).unwrap_err().0.contains("accepts nothing"));
    }
}
