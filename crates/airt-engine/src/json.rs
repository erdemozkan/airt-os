//! A small JSON parser and writer, for the schemas of structured output.
//!
//! The engine has no dependencies, and a JSON Schema has to be read before
//! its grammar can be built ([`crate::grammar`]). This is strict RFC 8259 JSON:
//! no comments, no trailing commas, no leading zeros, no raw control
//! characters inside strings.
//!
//! Objects keep their keys in the order written, because the grammar writes an
//! object's properties in that order. A key written twice keeps its first
//! place and its last value, as JavaScript's `JSON.parse` does.
//!
//! [`Json`]'s `Display` writes compact JSON the way JavaScript's
//! `JSON.stringify` does (numbers included: `3`, not `3.0`; `1e+21`), so an
//! `enum` or `const` value is spelled out exactly as PWL spells it.

use std::fmt::{self, Write};

/// Arrays and objects nested deeper than this are refused: the parser (and
/// whatever walks the value afterwards) recurses once per level, and a schema
/// may come from the network.
pub const MAX_DEPTH: usize = 256;

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    /// Keys in the order written, each once.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Parses one JSON value; whitespace may surround it, nothing else may follow.
    pub fn parse(src: &str) -> Result<Json, String> {
        let mut p = Parser { s: src.as_bytes(), i: 0, depth: 0 };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.i < p.s.len() {
            return Err(p.err("more after the value"));
        }
        Ok(v)
    }

    /// The value under `key`, for an object that has it.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        write_json(self, &mut out);
        f.write_str(&out)
    }
}

fn write_json(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Number(n) => write_number(*n, out),
        Json::String(s) => write_string(s, out),
        Json::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(x, out);
            }
            out.push(']');
        }
        Json::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(k, out);
                out.push(':');
                write_json(x, out);
            }
            out.push('}');
        }
    }
}

/// A string as `JSON.stringify` writes it: `"` and `\` escaped, the control
/// characters as `\b \t \n \f \r` or `\u00XX`, everything else as it is.
pub fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number as JavaScript writes it (`Number.prototype.toString`): the
/// shortest digits that read back to the same value, plain between 1e-7 and
/// 1e21 and with an exponent outside. `JSON.stringify` writes a number that
/// is not finite as `null`, and so does this.
pub fn write_number(v: f64, out: &mut String) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    if v == 0.0 {
        out.push('0'); // -0 too
        return;
    }
    if v < 0.0 {
        out.push('-');
    }
    // Rust's `{:e}` gives the shortest round-trip digits: "1.2345e3", "5e-7".
    let e = format!("{:e}", v.abs());
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let k = digits.len() as i32;
    let n = exp + 1; // the value is 0.digits times 10^n
    if k <= n && n <= 21 {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', (n - k) as usize));
    } else if 0 < n && n <= 21 {
        out.push_str(&digits[..n as usize]);
        out.push('.');
        out.push_str(&digits[n as usize..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-n) as usize));
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{}", if n >= 1 { '+' } else { '-' }, (n - 1).abs());
    }
}

/// [`write_number`] into a new string.
pub fn number_string(v: f64) -> String {
    let mut s = String::new();
    write_number(v, &mut s);
    s
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> String {
        match self.s.get(self.i) {
            Some(&b) if b.is_ascii_graphic() => format!("JSON: {what} at byte {} ('{}')", self.i, b as char),
            Some(&b) => format!("JSON: {what} at byte {} (0x{b:02x})", self.i),
            None => format!("JSON: {what} at the end"),
        }
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.s.get(self.i) {
            self.i += 1;
        }
    }

    fn word(&mut self, w: &str, v: Json) -> Result<Json, String> {
        if self.s[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(v)
        } else {
            Err(self.err("an unexpected character"))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.s.get(self.i) {
            None => Err(self.err("a value expected")),
            Some(b'n') => self.word("null", Json::Null),
            Some(b't') => self.word("true", Json::Bool(true)),
            Some(b'f') => self.word("false", Json::Bool(false)),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[') => {
                self.enter()?;
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        a.push(self.value()?);
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(self.err("',' or ']' expected")),
                        }
                    }
                }
                self.depth -= 1;
                Ok(Json::Array(a))
            }
            Some(b'{') => {
                self.enter()?;
                self.i += 1;
                let mut o: Vec<(String, Json)> = Vec::new();
                let mut index: Option<std::collections::HashMap<String, usize>> = None;
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        if self.s.get(self.i) != Some(&b'"') {
                            return Err(self.err("a key expected"));
                        }
                        let k = self.string()?;
                        self.ws();
                        if self.s.get(self.i) != Some(&b':') {
                            return Err(self.err("':' expected"));
                        }
                        self.i += 1;
                        self.ws();
                        let v = self.value()?;
                        // A repeated key keeps its first place and takes the
                        // last value. Past a few keys they are found by hash.
                        let at = match &index {
                            Some(ix) => ix.get(&k).copied(),
                            None => o.iter().position(|(x, _)| *x == k),
                        };
                        match at {
                            Some(i) => o[i].1 = v,
                            None => {
                                if let Some(ix) = &mut index {
                                    ix.insert(k.clone(), o.len());
                                }
                                o.push((k, v));
                                if index.is_none() && o.len() >= 16 {
                                    index = Some(o.iter().enumerate().map(|(i, (x, _))| (x.clone(), i)).collect());
                                }
                            }
                        }
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(self.err("',' or '}' expected")),
                        }
                    }
                }
                self.depth -= 1;
                Ok(Json::Object(o))
            }
            Some(_) => Err(self.err("an unexpected character")),
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err(&format!("nested deeper than {MAX_DEPTH}")));
        }
        Ok(())
    }

    fn digits(&mut self) -> usize {
        let from = self.i;
        while let Some(b'0'..=b'9') = self.s.get(self.i) {
            self.i += 1;
        }
        self.i - from
    }

    fn number(&mut self) -> Result<Json, String> {
        let from = self.i;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.err("a digit expected")),
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if self.digits() == 0 {
                return Err(self.err("a digit expected"));
            }
        }
        if let Some(b'e' | b'E') = self.s.get(self.i) {
            self.i += 1;
            if let Some(b'+' | b'-') = self.s.get(self.i) {
                self.i += 1;
            }
            if self.digits() == 0 {
                return Err(self.err("a digit expected"));
            }
        }
        // ASCII by construction. A number too large for a double reads as
        // infinity, as JavaScript reads it.
        let text = std::str::from_utf8(&self.s[from..self.i]).map_err(|_| self.err("a bad number"))?;
        text.parse::<f64>().map(Json::Number).map_err(|_| self.err("a bad number"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0;
        for _ in 0..4 {
            let d = match self.s.get(self.i) {
                Some(&b) if b.is_ascii_hexdigit() => (b as char).to_digit(16).unwrap_or(0),
                _ => return Err(self.err("four hex digits expected after \\u")),
            };
            v = v * 16 + d;
            self.i += 1;
        }
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // the opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&b) = self.s.get(self.i) else { return Err(self.err("a string without its closing quote")) };
            match b {
                b'"' => {
                    self.i += 1;
                    break;
                }
                b'\\' => {
                    self.i += 1;
                    let Some(&e) = self.s.get(self.i) else { return Err(self.err("a string without its closing quote")) };
                    self.i += 1;
                    let c = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) {
                                // A surrogate pair: the low half must follow.
                                if self.s.get(self.i) != Some(&b'\\') || self.s.get(self.i + 1) != Some(&b'u') {
                                    return Err(self.err("a lone surrogate"));
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.err("a lone surrogate"));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(self.err("a lone surrogate"));
                            } else {
                                hi
                            };
                            char::from_u32(cp).ok_or_else(|| self.err("a bad \\u escape"))?
                        }
                        _ => {
                            self.i -= 1;
                            return Err(self.err("a bad escape"));
                        }
                    };
                    let mut buf = [0; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
                0..=0x1F => return Err(self.err("a control character inside a string")),
                _ => {
                    out.push(b);
                    self.i += 1;
                }
            }
        }
        // The input is a &str and only whole escapes were added, so this holds.
        String::from_utf8(out).map_err(|_| self.err("a string that is not UTF-8"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(src: &str) -> String {
        Json::parse(src).unwrap_or_else(|e| panic!("{src}: {e}")).to_string()
    }

    #[test]
    fn values_round_trip() {
        for (src, want) in [
            ("null", "null"),
            ("true", "true"),
            (" false ", "false"),
            ("0", "0"),
            ("-0", "0"),
            ("12", "12"),
            ("-7.25", "-7.25"),
            ("3.0", "3"),
            ("1e2", "100"),
            ("1.5E-10", "1.5e-10"),
            ("1e21", "1e+21"),
            ("123456789012345678901", "123456789012345680000"),
            ("0.000001", "0.000001"),
            ("0.0000001", "1e-7"),
            ("1e400", "null"),
            (r#""a\n\u00e9 é 日本 \ud83d\ude00 \/ \"q\" \\""#, "\"a\\né é 日本 😀 / \\\"q\\\" \\\\\""),
            ("\"\\u0001\\b\\f\\r\\t\"", "\"\\u0001\\b\\f\\r\\t\""),
            ("[]", "[]"),
            ("{}", "{}"),
            ("[1, [2, [3]], {\"a\": null}]", "[1,[2,[3]],{\"a\":null}]"),
            ("{\"b\": 1, \"a\": {\"z\": [true], \"y\": \"\"}}", "{\"b\":1,\"a\":{\"z\":[true],\"y\":\"\"}}"),
        ] {
            assert_eq!(round(src), want, "{src}");
            // What is written reads back as the same value (but for a number
            // too large for a double, which JavaScript also writes as null).
            if src == "1e400" {
                continue;
            }
            assert_eq!(Json::parse(want).unwrap(), Json::parse(src).unwrap(), "{src}");
        }
    }

    #[test]
    fn keys_keep_their_order_and_a_repeated_key_its_place() {
        let v = Json::parse(r#"{"z": 1, "a": 2, "m": 3, "a": 4}"#).unwrap();
        let keys: Vec<&str> = v.as_object().unwrap().iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["z", "a", "m"]);
        assert_eq!(v.get("a"), Some(&Json::Number(4.0)));
        assert_eq!(v.get("q"), None);
    }

    #[test]
    fn many_keys_parse_in_linear_time_and_repeats_keep_their_place() {
        let n = 200_000;
        let mut src = String::from("{");
        for i in 0..n {
            src.push_str(&format!("\"k{i}\": {i},"));
        }
        src.push_str("\"k3\": -1, \"k100000\": -2}");
        let t = std::time::Instant::now();
        let v = Json::parse(&src).unwrap();
        assert!(t.elapsed().as_secs() < 10, "{:?}", t.elapsed());
        let o = v.as_object().unwrap();
        assert_eq!(o.len(), n);
        assert_eq!(o[3], ("k3".to_string(), Json::Number(-1.0)));
        assert_eq!(o[100_000], ("k100000".to_string(), Json::Number(-2.0)));
        assert_eq!(o[n - 1].0, format!("k{}", n - 1));
    }

    #[test]
    fn accessors() {
        let v = Json::parse(r#"{"s": "x", "n": 1.5, "b": true, "a": [null], "o": {}}"#).unwrap();
        assert_eq!(v.get("s").and_then(Json::as_str), Some("x"));
        assert_eq!(v.get("n").and_then(Json::as_f64), Some(1.5));
        assert_eq!(v.get("b").and_then(Json::as_bool), Some(true));
        assert!(v.get("a").and_then(Json::as_array).unwrap()[0].is_null());
        assert_eq!(v.get("o").and_then(Json::as_object).map(<[_]>::len), Some(0));
        assert_eq!(v.get("s").and_then(Json::as_f64), None);
    }

    #[test]
    fn errors() {
        for bad in [
            "", " ", "nul", "nulll", "True", "01", "-", "1.", ".5", "1e", "1e+", "+1", "0x10", "NaN", "Infinity",
            "\"abc", "\"a\nb\"", "\"\\x\"", "\"\\u12\"", "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"",
            "[1,]", "[1 2]", "[", "{\"a\"}", "{\"a\":}", "{a:1}", "{\"a\":1,}", "{,}", "1 2", "[]]", "// c\n1", "'a'",
        ] {
            assert!(Json::parse(bad).is_err(), "{bad:?} parsed");
        }
        let e = Json::parse("[1, 2,, 3]").unwrap_err();
        assert!(e.contains("byte 6"), "{e}");
        assert!(Json::parse("[1, 2").unwrap_err().contains("at the end"));
    }

    #[test]
    fn depth_is_bounded() {
        let ok = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(Json::parse(&ok).is_ok());
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(Json::parse(&deep).unwrap_err().contains("nested deeper"));
        let deep = "{\"a\":".repeat(100_000);
        assert!(Json::parse(&deep).is_err());
    }

    #[test]
    fn numbers_as_javascript_writes_them() {
        for (v, want) in [
            (1.0, "1"),
            (-1.5, "-1.5"),
            (0.1 + 0.2, "0.30000000000000004"),
            (1e15, "1000000000000000"),
            (1e20, "100000000000000000000"),
            (1.5e21, "1.5e+21"),
            (2e-7, "2e-7"),
            (1.234e-7, "1.234e-7"),
            (0.00012, "0.00012"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (f64::NAN, "null"),
        ] {
            assert_eq!(number_string(v), want, "{v}");
        }
    }
}
