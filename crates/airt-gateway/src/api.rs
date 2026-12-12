//! The OpenAI chat API's JSON, mapped to and from `airt_protocol`.

use airt_protocol::{ChatMessage, Request};
use serde_json::{json, Map, Value};

/// The JSON Schema `{"type":"json_object"}` asks for: any object.
pub const ANY_OBJECT: &str = r#"{"type":"object"}"#;

/// An error as the OpenAI API writes it: the status, and the body's fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub kind: &'static str,
    pub param: Option<String>,
    pub code: Option<&'static str>,
    /// Seconds for a `Retry-After` header.
    pub retry_after: Option<u64>,
}

impl ApiError {
    pub fn new(status: u16, kind: &'static str, code: Option<&'static str>, message: impl Into<String>) -> Self {
        Self { status, message: message.into(), kind, param: None, code, retry_after: None }
    }

    /// A 400 about the request's field `param`.
    pub fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self { status: 400, message: message.into(), kind: "invalid_request_error", param: Some(param.into()), code: None, retry_after: None }
    }

    pub fn body(&self) -> Vec<u8> {
        json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}).to_string().into_bytes()
    }
}

/// A chat completion request as the daemon's request and how to answer it.
#[derive(Debug, Clone)]
pub struct ChatCall {
    /// A `Request::ChatMessages`.
    pub request: Request,
    pub stream: bool,
    /// `stream_options.include_usage`: a last chunk with the token counts.
    pub include_usage: bool,
}

/// Fields refused unless they are absent, null, or the value that means "off".
fn refuse_unsupported(obj: &Map<String, Value>) -> Result<(), ApiError> {
    let off = |k: &str, v: &Value| match k {
        "n" => v.as_u64() == Some(1),
        "tools" | "functions" => v.as_array().is_some_and(Vec::is_empty),
        "tool_choice" | "function_call" => v.as_str() == Some("none"),
        "logprobs" => v == &Value::Bool(false),
        "logit_bias" => v.as_object().is_some_and(Map::is_empty),
        "presence_penalty" | "frequency_penalty" => v.as_f64() == Some(0.0),
        "modalities" => v.as_array().is_some_and(|m| m.iter().all(|x| x == "text")),
        _ => false,
    };
    let why = |k: &str| match k {
        "n" => "only n=1 is supported",
        "tools" | "functions" | "tool_choice" | "function_call" => "tools and function calls are not supported",
        "logprobs" | "top_logprobs" => "logprobs are not supported",
        "presence_penalty" | "frequency_penalty" => "presence_penalty and frequency_penalty are not supported (repeat_penalty is)",
        _ => "this field is not supported",
    };
    let keys = ["n", "tools", "functions", "tool_choice", "function_call", "logprobs", "top_logprobs", "logit_bias", "presence_penalty", "frequency_penalty", "audio", "modalities", "prediction"];
    for k in keys {
        if let Some(v) = obj.get(k).filter(|v| !v.is_null()) {
            if !off(k, v) {
                return Err(ApiError::invalid(k, why(k)));
            }
        }
    }
    Ok(())
}

/// A message's content: a string, or text parts (`{"type":"text","text":...}`) joined by
/// line breaks.
fn content(i: usize, v: Option<&Value>) -> Result<String, ApiError> {
    match v {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::with_capacity(parts.len());
            for (j, part) in parts.iter().enumerate() {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => texts.push(t),
                    _ => return Err(ApiError::invalid("messages", format!("messages[{i}].content[{j}]: only text parts are supported"))),
                }
            }
            Ok(texts.join("\n"))
        }
        None | Some(Value::Null) => Err(ApiError::invalid("messages", format!("messages[{i}].content is missing"))),
        Some(_) => Err(ApiError::invalid("messages", format!("messages[{i}].content must be a string or an array of text parts"))),
    }
}

fn messages(v: Option<&Value>) -> Result<Vec<ChatMessage>, ApiError> {
    let list = v.and_then(Value::as_array).ok_or_else(|| ApiError::invalid("messages", "messages must be an array"))?;
    let mut out = Vec::with_capacity(list.len());
    for (i, m) in list.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).ok_or_else(|| ApiError::invalid("messages", format!("messages[{i}].role must be a string")))?;
        let role = match role {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => {
                if m.get("tool_calls").is_some_and(|t| !t.is_null() && t.as_array().is_none_or(|a| !a.is_empty())) {
                    return Err(ApiError::invalid("messages", format!("messages[{i}]: tool calls are not supported")));
                }
                "assistant"
            }
            "tool" | "function" => return Err(ApiError::invalid("messages", format!("messages[{i}]: tool messages are not supported"))),
            other => return Err(ApiError::invalid("messages", format!("messages[{i}]: unknown role {other:?}"))),
        };
        out.push(ChatMessage { role: role.into(), content: content(i, m.get("content"))? });
    }
    Ok(out)
}

fn number(obj: &Map<String, Value>, k: &str, min: f64, max: f64) -> Result<Option<f32>, ApiError> {
    match obj.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if (min..=max).contains(&x) => Ok(Some(x as f32)),
            _ => Err(ApiError::invalid(k, format!("{k} must be a number from {min} to {max}"))),
        },
    }
}

fn whole(obj: &Map<String, Value>, k: &str, min: u64) -> Result<Option<u64>, ApiError> {
    match obj.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => match v.as_u64() {
            Some(x) if x >= min => Ok(Some(x)),
            _ => Err(ApiError::invalid(k, format!("{k} must be a whole number of at least {min}"))),
        },
    }
}

/// A `POST /v1/chat/completions` body as the daemon's request. `model` must be a string (any
/// name: the loaded model answers). Missing sampling fields: greedy decoding (temperature 0),
/// top_p 1, and `max_tokens_cap` tokens at most. `max_tokens_cap` (`AIRT_GATEWAY_MAX_TOKENS`)
/// is also the cap: a request asking for more is clamped to it, without an error (OpenAI-style
/// clients often ask for a large number and take what comes; `finish_reason` then says
/// `length`). Unknown fields are ignored.
pub fn parse_chat(body: &[u8], max_tokens_cap: u32) -> Result<ChatCall, ApiError> {
    let v: Value = serde_json::from_slice(body).map_err(|e| ApiError::new(400, "invalid_request_error", None, format!("the body is not valid JSON: {e}")))?;
    let obj = v.as_object().ok_or_else(|| ApiError::new(400, "invalid_request_error", None, "the body must be a JSON object"))?;
    if !obj.get("model").is_some_and(Value::is_string) {
        return Err(ApiError::invalid("model", "model must be a string (any name: the loaded model answers)"));
    }
    refuse_unsupported(obj)?;
    let messages = messages(obj.get("messages"))?;
    let max_tokens = match whole(obj, "max_completion_tokens", 1)? {
        Some(n) => Some(n),
        None => whole(obj, "max_tokens", 1)?,
    };
    let max_tokens = max_tokens.map_or(max_tokens_cap, |n| n.min(u64::from(max_tokens_cap)) as u32);
    let seed = match obj.get("seed").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v.as_i64().map(|s| s as u64).or_else(|| v.as_u64()).ok_or_else(|| ApiError::invalid("seed", "seed must be a whole number"))?,
    };
    let stop = match obj.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        Some(_) => return Err(ApiError::invalid("stop", "stop must be a string or an array of strings")),
    };
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("stream", "stream must be true or false")),
    };
    let include_usage = obj.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let json_schema = match obj.get("response_format").filter(|v| !v.is_null()) {
        None => None,
        Some(rf) => match rf.get("type").and_then(Value::as_str) {
            Some("text") => None,
            Some("json_object") => Some(ANY_OBJECT.to_string()),
            Some("json_schema") => {
                if rf.get("json_schema").and_then(|j| j.get("schema")).is_none_or(Value::is_null) {
                    return Err(ApiError::invalid("response_format", "response_format.json_schema.schema is missing"));
                }
                // The schema as written: its properties' order is the reply's order.
                let raw = std::str::from_utf8(body).ok().and_then(|t| raw_member(t, &["response_format", "json_schema", "schema"]));
                Some(raw.map_or_else(|| rf["json_schema"]["schema"].to_string(), str::to_string))
            }
            _ => return Err(ApiError::invalid("response_format", "response_format.type must be text, json_object or json_schema")),
        },
    };
    let request = Request::ChatMessages {
        messages,
        max_tokens,
        temperature: number(obj, "temperature", 0.0, 2.0)?.unwrap_or(0.0),
        top_p: number(obj, "top_p", 0.0, 1.0)?.unwrap_or(1.0),
        seed,
        top_k: whole(obj, "top_k", 0)?.map_or(0, |k| k.min(u64::from(u32::MAX)) as u32),
        min_p: number(obj, "min_p", 0.0, 1.0)?.unwrap_or(0.0),
        repeat_penalty: number(obj, "repeat_penalty", 0.0, f64::from(f32::MAX))?.unwrap_or(1.0),
        stop,
        json_schema,
    };
    Ok(ChatCall { request, stream, include_usage })
}

/// The text of the value at `path` (member names, from the top object down) in a JSON text
/// already known to be valid, as written; the last member of a name wins, as in serde_json.
pub fn raw_member<'a>(text: &'a str, path: &[&str]) -> Option<&'a str> {
    let b = text.as_bytes();
    let mut i = skip_ws(b, 0);
    let mut span = (i, value_end(b, i)?);
    for name in path {
        i = span.0;
        if b.get(i) != Some(&b'{') {
            return None;
        }
        i = skip_ws(b, i + 1);
        let mut found = None;
        while b.get(i) == Some(&b'"') {
            let key_end = value_end(b, i)?;
            let key: String = serde_json::from_str(&text[i..key_end]).ok()?;
            i = skip_ws(b, key_end);
            if b.get(i) != Some(&b':') {
                return None;
            }
            i = skip_ws(b, i + 1);
            let end = value_end(b, i)?;
            if key == *name {
                found = Some((i, end));
            }
            i = skip_ws(b, end);
            if b.get(i) == Some(&b',') {
                i = skip_ws(b, i + 1);
            }
        }
        span = found?;
    }
    Some(&text[span.0..span.1])
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while b.get(i).is_some_and(|c| c.is_ascii_whitespace()) {
        i += 1;
    }
    i
}

/// Where the JSON value starting at `i` ends.
fn value_end(b: &[u8], i: usize) -> Option<usize> {
    match *b.get(i)? {
        b'"' => {
            let mut j = i + 1;
            loop {
                match *b.get(j)? {
                    b'\\' => j += 2,
                    b'"' => return Some(j + 1),
                    _ => j += 1,
                }
            }
        }
        b'{' | b'[' => {
            let (mut depth, mut j) = (0usize, i);
            loop {
                match *b.get(j)? {
                    b'"' => {
                        j = value_end(b, j)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
        }
        _ => {
            let mut j = i;
            while b.get(j).is_some_and(|c| !matches!(c, b',' | b'}' | b']') && !c.is_ascii_whitespace()) {
                j += 1;
            }
            (j > i).then_some(j)
        }
    }
}

/// OpenAI's finish_reason for the daemon's stop reason.
pub fn finish_reason(stop: &str) -> &'static str {
    match stop {
        "max_tokens" | "context" => "length",
        _ => "stop",
    }
}

/// The ids and names every answer to one request carries.
pub struct Reply<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
}

pub fn usage(prompt: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
}

/// A whole (not streamed) answer.
pub fn completion(r: &Reply, text: &str, finish: &str, usage: Value) -> Value {
    json!({
        "id": r.id,
        "object": "chat.completion",
        "created": r.created,
        "model": r.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "logprobs": null, "finish_reason": finish}],
        "usage": usage,
    })
}

/// One streamed chunk; with `include_usage`, it carries `"usage": null` as OpenAI's do.
pub fn chunk(r: &Reply, delta: Value, finish: Option<&str>, include_usage: bool) -> Value {
    let mut c = json!({
        "id": r.id,
        "object": "chat.completion.chunk",
        "created": r.created,
        "model": r.model,
        "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
    });
    if include_usage {
        c["usage"] = Value::Null;
    }
    c
}

/// The last streamed chunk when usage was asked for: no choices, the token counts.
pub fn usage_chunk(r: &Reply, usage: Value) -> Value {
    json!({"id": r.id, "object": "chat.completion.chunk", "created": r.created, "model": r.model, "choices": [], "usage": usage})
}

pub fn model(name: &str) -> Value {
    json!({"id": name, "object": "model", "created": 0, "owned_by": "airt"})
}

pub fn models(name: &str) -> Value {
    json!({"object": "list", "data": [model(name)]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: Value) -> Result<ChatCall, ApiError> {
        parse_chat(body.to_string().as_bytes(), 1024)
    }

    fn msgs(call: &ChatCall) -> Vec<(String, String)> {
        match &call.request {
            Request::ChatMessages { messages, .. } => messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_request_maps_to_chat_messages() {
        let call = parse(json!({
            "model": "anything",
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "there"}], "name": "ann"},
                {"role": "assistant", "content": "Hello.", "tool_calls": []},
                {"role": "user", "content": "And?"}
            ],
            "max_tokens": 9, "max_completion_tokens": 7, "temperature": 0.5, "top_p": 0.9, "seed": -1,
            "stop": "END", "stream": true, "stream_options": {"include_usage": true},
            "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1,
            "n": 1, "logprobs": false, "presence_penalty": 0, "tool_choice": "none", "user": "u-1", "store": false
        }))
        .unwrap();
        assert!(call.stream && call.include_usage);
        assert_eq!(msgs(&call), [("system", "Be brief."), ("user", "Hi\nthere"), ("assistant", "Hello."), ("user", "And?")].map(|(a, b)| (a.to_string(), b.to_string())));
        match call.request {
            Request::ChatMessages { max_tokens, temperature, top_p, seed, top_k, min_p, repeat_penalty, stop, json_schema, .. } => {
                assert_eq!((max_tokens, temperature, top_p, seed, top_k), (7, 0.5, 0.9, u64::MAX, 40));
                assert_eq!((min_p, repeat_penalty), (0.05, 1.1));
                assert_eq!(stop, ["END"]);
                assert!(json_schema.is_none());
            }
            other => panic!("{other:?}"),
        }
        // Defaults: greedy, top_p 1, the gateway's max_tokens, no stop, no stream.
        let call = parse(json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "stop": ["a", "b"]})).unwrap();
        assert!(!call.stream && !call.include_usage);
        match call.request {
            Request::ChatMessages { max_tokens, temperature, top_p, stop, .. } => assert_eq!((max_tokens, temperature, top_p, stop), (1024, 0.0, 1.0, vec!["a".to_string(), "b".to_string()])),
            other => panic!("{other:?}"),
        }
        // AIRT_GATEWAY_MAX_TOKENS is a cap too: more is clamped to it, less is kept.
        for (asked, got) in [(json!(5000), 1024), (json!(u64::MAX), 1024), (json!(1024), 1024), (json!(3), 3)] {
            for field in ["max_tokens", "max_completion_tokens"] {
                match parse(json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], field: asked})).unwrap().request {
                    Request::ChatMessages { max_tokens, .. } => assert_eq!(max_tokens, got, "{field}: {asked}"),
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    #[test]
    fn response_formats_become_schemas_in_their_written_order() {
        let schema_of = |body: &str| match parse_chat(body.as_bytes(), 16).unwrap().request {
            Request::ChatMessages { json_schema, .. } => json_schema,
            other => panic!("{other:?}"),
        };
        let m = r#""model":"m","messages":[{"role":"user","content":"Hi"}]"#;
        assert_eq!(schema_of(&format!(r#"{{{m},"response_format":{{"type":"json_object"}}}}"#)).as_deref(), Some(ANY_OBJECT));
        assert_eq!(schema_of(&format!(r#"{{{m},"response_format":{{"type":"text"}}}}"#)), None);
        let body = format!(
            r#"{{{m}, "response_format": {{"type": "json_schema", "json_schema": {{"name": "x", "schema": {{"type":"object","properties":{{"zeta":{{"type":"string","pattern":"^[a-z\"]+$"}},"alpha":{{"type":"integer"}}}},"required":["zeta","alpha"]}}, "strict": true}}}}}}"#
        );
        let schema = schema_of(&body).unwrap();
        assert_eq!(schema, r#"{"type":"object","properties":{"zeta":{"type":"string","pattern":"^[a-z\"]+$"},"alpha":{"type":"integer"}},"required":["zeta","alpha"]}"#);
        assert!(schema.find("zeta") < schema.find("alpha"));
        let e = parse(json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "x"}}})).unwrap_err();
        assert_eq!(e.param.as_deref(), Some("response_format"));
        assert!(parse(json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "yaml"}})).is_err());
    }

    #[test]
    fn a_raw_member_is_found_as_written() {
        let text = r#" { "a" : [1, {"b": "}"}], "c": {"d": {"e" : 1.5e3 }, "d": "last"}, "s": "x\\\"y" } "#;
        assert_eq!(raw_member(text, &["a"]), Some(r#"[1, {"b": "}"}]"#));
        assert_eq!(raw_member(text, &["c", "d"]), Some(r#""last""#));
        assert_eq!(raw_member(text, &["s"]), Some(r#""x\\\"y""#));
        assert_eq!(raw_member(text, &["c", "x"]), None);
        assert_eq!(raw_member(text, &["a", "b"]), None);
        assert_eq!(raw_member(r#"{"ka":true}"#, &["ka"]), Some("true"));
    }

    #[test]
    fn unsupported_requests_are_refused_with_their_field() {
        let base = || json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}]});
        for (field, value) in [
            ("n", json!(2)),
            ("tools", json!([{"type": "function", "function": {"name": "f"}}])),
            ("tool_choice", json!("auto")),
            ("functions", json!([{"name": "f"}])),
            ("logprobs", json!(true)),
            ("top_logprobs", json!(2)),
            ("logit_bias", json!({"50256": -100})),
            ("frequency_penalty", json!(0.5)),
            ("audio", json!({"voice": "x"})),
            ("modalities", json!(["text", "audio"])),
            ("max_tokens", json!(0)),
            ("max_tokens", json!("5")),
            ("temperature", json!(3)),
            ("top_p", json!(-0.1)),
            ("seed", json!(1.5)),
            ("stop", json!([1])),
            ("stream", json!("yes")),
            ("model", json!(5)),
        ] {
            let mut b = base();
            b[field] = value.clone();
            let e = parse(b).unwrap_err();
            assert_eq!((e.status, e.param.as_deref(), e.kind), (400, Some(field), "invalid_request_error"), "{field}: {value}");
        }
        for messages in [
            json!("Hi"),
            json!([{"role": "user"}]),
            json!([{"role": "user", "content": 5}]),
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]),
            json!([{"role": "tool", "content": "x", "tool_call_id": "1"}]),
            json!([{"role": "assistant", "content": null, "tool_calls": [{"id": "1"}]}, {"role": "user", "content": "x"}]),
            json!([{"role": "robot", "content": "x"}]),
            json!([{"content": "x"}]),
        ] {
            let mut b = base();
            b["messages"] = messages.clone();
            assert_eq!(parse(b).unwrap_err().param.as_deref(), Some("messages"), "{messages}");
        }
        let e = parse_chat(b"{not json", 16).unwrap_err();
        assert_eq!((e.status, e.param), (400, None));
        assert!(parse_chat(b"[1]", 16).is_err());
        let mut b = base();
        b.as_object_mut().unwrap().remove("model");
        assert_eq!(parse(b).unwrap_err().param.as_deref(), Some("model"));
    }

    #[test]
    fn answers_have_the_openai_shapes() {
        let r = Reply { id: "chatcmpl-1", created: 7, model: "SmolLM2" };
        let e: Value = serde_json::from_slice(&ApiError::invalid("n", "only n=1").body()).unwrap();
        assert_eq!(e, json!({"error": {"message": "only n=1", "type": "invalid_request_error", "param": "n", "code": null}}));
        let c = completion(&r, "Paris.", finish_reason("eos"), usage(20, 3));
        assert_eq!(
            c,
            json!({"id": "chatcmpl-1", "object": "chat.completion", "created": 7, "model": "SmolLM2",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris."}, "logprobs": null, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}})
        );
        assert_eq!(chunk(&r, json!({"content": "Pa"}), None, false)["choices"][0], json!({"index": 0, "delta": {"content": "Pa"}, "logprobs": null, "finish_reason": null}));
        assert!(chunk(&r, json!({}), Some("length"), true)["usage"].is_null());
        assert!(chunk(&r, json!({}), None, false).get("usage").is_none());
        assert_eq!(usage_chunk(&r, usage(1, 2))["choices"], json!([]));
        assert_eq!([finish_reason("max_tokens"), finish_reason("context"), finish_reason("stop"), finish_reason("grammar")], ["length", "length", "stop", "stop"]);
        assert_eq!(models("m")["data"][0]["id"], "m");
    }
}
