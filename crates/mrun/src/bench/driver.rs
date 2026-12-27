//! One timed request against a system under test, in any of the three API styles:
//! the request is streamed and every timing is taken client-side from the bytes as they arrive.
//!
//! Time to first token ends at the first content event: the first `content_block_delta`
//! (Messages), the first chunk with non-empty `content`, `reasoning_content` or `tool_calls`
//! (Chat Completions), the first `response.output_text.delta` or
//! `response.function_call_arguments.delta` (Responses). Pings, SSE comments, keepalives and
//! role-only chunks never count. Time to first useful token ends at the first visible text or
//! completed tool call. Token counts come from the usage fields, completed by mrun's `: mrun`
//! comment (or `x-mrun-cache-*` headers), which also carry the miss cause and message index.

use crate::api::model::ApiKind;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

/// How a system is told to ignore end-of-sequence.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IgnoreEos {
    /// Not supported: replies may end early (counted).
    #[default]
    None,
    /// mrun's `x-mrun-ignore-eos: on` request header.
    MrunHeader,
    /// `"ignore_eos": true` in the body (llama.cpp).
    Body,
}

/// Why generation ended.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Finish {
    #[default]
    Unknown,
    /// The output limit.
    Length,
    /// End of sequence, a stop sequence or a tool call.
    Stop,
}

/// What one request measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub first_byte_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub tfut_ms: Option<f64>,
    /// Arrival of each content event, from request send.
    pub token_times_ms: Vec<f64>,
    pub prompt_tokens: Option<u32>,
    pub cached_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    /// mrun's miss cause (`new`, `diverged`, `evicted`, `gap`, `disabled`) and the API
    /// message it points at, with its role.
    pub cause: Option<String>,
    pub message_index: Option<u32>,
    pub message_role: Option<String>,
    /// Tokens between a restored checkpoint and the match, processed again (`gap`).
    pub gap: Option<u32>,
    /// Tokens shared with a stored or dropped path that were not reused (`unreused`).
    pub unreused: Option<u32>,
    /// Tokens of an earlier reply mrun spliced into this prompt.
    pub spliced: Option<u32>,
    pub finish: Finish,
    /// `(name, raw arguments)` of each tool call.
    pub tool_calls: Vec<(String, String)>,
    /// The reply as history items in the API's own shape: one assistant message (Chat, Messages)
    /// or the output items (Responses). Empty without a reply, or when a call's arguments are not
    /// a JSON object, because no client could send that back.
    pub reply: Vec<Value>,
}

impl Outcome {
    /// Send → last content event (TTFT + fixed-length decode).
    pub fn total_ms(&self) -> Option<f64> {
        self.token_times_ms.last().copied()
    }

    /// Decode rate between the first and last content event.
    pub fn decode_tok_s(&self) -> Option<f64> {
        let (first, last) = (self.token_times_ms.first()?, self.token_times_ms.last()?);
        let tokens = self
            .output_tokens
            .unwrap_or(self.token_times_ms.len() as u32);
        (last > first && tokens > 1).then(|| f64::from(tokens - 1) * 1000.0 / (last - first))
    }

    /// Timing pass: ended before `max_tokens` although the forced length was the goal (the
    /// system cannot ignore end-of-sequence), so its decode is shorter.
    pub fn stopped_short(&self, max_tokens: u32) -> bool {
        self.finish != Finish::Length && self.output_tokens() < max_tokens
    }

    /// More than 10 % short of the forced length. Such a turn invalidates its session
    /// for timing; a smaller shortfall is only counted.
    pub fn ended_early(&self, max_tokens: u32) -> bool {
        self.stopped_short(max_tokens)
            && u64::from(self.output_tokens()) * 10 < u64::from(max_tokens) * 9
    }

    /// Output tokens as reported, else the content events seen.
    pub fn output_tokens(&self) -> u32 {
        self.output_tokens
            .unwrap_or(self.token_times_ms.len() as u32)
    }

    /// Natural-stop pass: ended at end-of-sequence with neither visible text nor a tool call
    /// (the quality signal "early EOS").
    pub fn empty_reply(&self) -> bool {
        self.finish != Finish::Length && self.tfut_ms.is_none() && self.tool_calls.is_empty()
    }
}

/// Output limit of a natural-stop request whose recorded body names none.
pub const NATURAL_MAX_TOKENS: u32 = 4_096;

pub fn path(api: ApiKind) -> &'static str {
    match api {
        ApiKind::Chat => "/v1/chat/completions",
        ApiKind::Messages => "/v1/messages",
        ApiKind::Responses => "/v1/responses",
    }
}

/// The request as sent: streamed, with the system's model name, the output limit and usage
/// reporting; everything else unchanged.
pub fn prepare(
    api: ApiKind,
    body: &Value,
    model: Option<&str>,
    max_tokens: u32,
    ignore_eos: IgnoreEos,
) -> Value {
    let mut body = body.clone();
    if let Some(model) = model.filter(|m| !m.is_empty()) {
        body["model"] = model.into();
    }
    body["stream"] = true.into();
    match api {
        ApiKind::Chat => {
            body["max_tokens"] = max_tokens.into();
            if body.get("max_completion_tokens").is_some() {
                body["max_completion_tokens"] = max_tokens.into();
            }
            body["stream_options"] = json!({"include_usage": true});
        }
        ApiKind::Messages => body["max_tokens"] = max_tokens.into(),
        ApiKind::Responses => body["max_output_tokens"] = max_tokens.into(),
    }
    if ignore_eos == IgnoreEos::Body {
        body["ignore_eos"] = true.into();
    }
    body
}

/// The request of the natural-stop pass: streamed with the system's model name and usage
/// reporting, the client's own output limit (or [`NATURAL_MAX_TOKENS`] when it set none) and no
/// ignore-EOS, so the model stops where it would for the client.
pub fn prepare_natural(api: ApiKind, body: &Value, model: Option<&str>) -> Value {
    let mut body = body.clone();
    if let Some(model) = model.filter(|m| !m.is_empty()) {
        body["model"] = model.into();
    }
    body["stream"] = true.into();
    if let Some(object) = body.as_object_mut() {
        object.remove("ignore_eos");
    }
    let limits: &[&str] = match api {
        ApiKind::Chat => &["max_tokens", "max_completion_tokens"],
        ApiKind::Messages => &["max_tokens"],
        ApiKind::Responses => &["max_output_tokens"],
    };
    if limits
        .iter()
        .all(|k| body.get(k).is_none_or(Value::is_null))
    {
        body[limits[0]] = NATURAL_MAX_TOKENS.into();
    }
    if api == ApiKind::Chat {
        body["stream_options"] = json!({"include_usage": true});
    }
    body
}

/// An HTTP client that talks to the given systems only: no proxy.
pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap_or_default()
}

/// Sends `body` (already [`prepare`]d) and reads the stream to its end, or until `stop_after`
/// content events, when the connection is dropped (cancellation).
pub async fn send(
    client: &reqwest::Client,
    base_url: &str,
    api: ApiKind,
    body: &Value,
    ignore_eos: IgnoreEos,
    stop_after: Option<usize>,
) -> Result<Outcome, String> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path(api));
    let mut request = client
        .post(&url)
        .header("content-type", "application/json")
        .body(body.to_string());
    if api == ApiKind::Messages {
        request = request.header("anthropic-version", "2023-06-01");
    }
    if ignore_eos == IgnoreEos::MrunHeader {
        request = request.header("x-mrun-ignore-eos", "on");
    }
    let start = Instant::now();
    let mut response = request
        .send()
        .await
        .map_err(|e| format!("unreachable: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(format!("HTTP {}: {}", status.as_u16(), excerpt(&text)));
    }
    let mut reader = Reader::new(api);
    reader.headers(response.headers());
    if stop_after == Some(0) {
        return Ok(reader.finish(start.elapsed().as_secs_f64() * 1000.0));
    }
    let mut buffer = String::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
        let at = start.elapsed().as_secs_f64() * 1000.0;
        if chunk.is_empty() {
            continue;
        }
        reader.out.first_byte_ms.get_or_insert(at);
        buffer.push_str(&String::from_utf8_lossy(&chunk).replace("\r\n", "\n"));
        while let Some(end) = buffer.find("\n\n") {
            let block: String = buffer.drain(..end + 2).collect();
            reader.block(&block, at)?;
        }
        if stop_after.is_some_and(|n| reader.out.token_times_ms.len() >= n) {
            return Ok(reader.finish(at));
        }
    }
    let at = start.elapsed().as_secs_f64() * 1000.0;
    Ok(reader.finish(at))
}

fn excerpt(text: &str) -> String {
    text.chars().take(200).collect()
}

/// Folds SSE blocks into an [`Outcome`].
#[derive(Debug)]
struct Reader {
    api: ApiKind,
    out: Outcome,
    /// Chat: the index of the call being streamed, by index → (name, arguments).
    open_call: Option<u64>,
    calls: BTreeMap<u64, (String, String)>,
    /// Messages: the open `tool_use` block.
    block_call: Option<(String, String)>,
    /// The reply so far: the assistant message (Chat), content blocks (Messages) or output items
    /// (Responses).
    reply: Vec<Value>,
    /// Chat: call ids by index.
    call_ids: BTreeMap<u64, String>,
}

impl Reader {
    fn new(api: ApiKind) -> Self {
        Self {
            api,
            out: Outcome::default(),
            open_call: None,
            calls: BTreeMap::new(),
            block_call: None,
            reply: Vec::new(),
            call_ids: BTreeMap::new(),
        }
    }

    /// Appends streamed text to `key` of the reply item being received.
    fn append(&mut self, key: &str, more: Option<&str>) {
        let (Some(item), Some(more)) = (self.reply.last_mut(), more) else {
            return;
        };
        match item.get_mut(key) {
            Some(Value::String(text)) => text.push_str(more),
            _ => item[key] = more.into(),
        }
    }

    /// `x-mrun-cache-*` headers of non-streamed replies.
    fn headers(&mut self, headers: &reqwest::header::HeaderMap) {
        let get = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
        let num = |name: &str| get(name).and_then(|v| v.parse::<u32>().ok());
        if let (Some(cached), Some(processed)) =
            (num("x-mrun-cache-cached"), num("x-mrun-cache-processed"))
        {
            self.out.cached_tokens = Some(cached);
            self.out.prompt_tokens = Some(cached + processed);
        }
        self.out.cause = get("x-mrun-cache-cause").map(Into::into);
        let message = get("x-mrun-cache-message").map(|m| m.split_once(':').unwrap_or((m, "")));
        self.out.message_index = message.and_then(|(i, _)| i.parse().ok());
        self.out.message_role = message
            .map(|(_, role)| role.to_string())
            .filter(|role| !role.is_empty());
        self.out.gap = num("x-mrun-cache-gap");
        self.out.unreused = num("x-mrun-cache-unreused");
        self.out.spliced = num("x-mrun-spliced");
    }

    fn block(&mut self, block: &str, at: f64) -> Result<(), String> {
        let mut name = None;
        let mut data = String::new();
        for line in block.lines() {
            if let Some(comment) = line.strip_prefix(':') {
                self.comment(comment.trim_start());
            } else if let Some(n) = line.strip_prefix("event:") {
                name = Some(n.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(d.strip_prefix(' ').unwrap_or(d));
            }
        }
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(value) = serde_json::from_str::<Value>(&data) else {
            return Ok(());
        };
        let name = name.or_else(|| value["type"].as_str().map(Into::into));
        match self.api {
            ApiKind::Chat => self.chat(&value, at),
            ApiKind::Messages => self.messages(name.as_deref().unwrap_or(""), &value, at),
            ApiKind::Responses => self.responses(name.as_deref().unwrap_or(""), &value, at),
        }
    }

    /// `: mrun {json}`: reuse and the miss report; the usage fields take precedence.
    fn comment(&mut self, text: &str) {
        let Some(meta) = text
            .strip_prefix("mrun ")
            .and_then(|j| serde_json::from_str::<Value>(j).ok())
        else {
            return;
        };
        let num = |key: &str| meta[key].as_u64().map(|n| n as u32);
        if let (Some(cached), Some(processed)) = (num("cached"), num("processed")) {
            self.out.cached_tokens.get_or_insert(cached);
            self.out.prompt_tokens.get_or_insert(cached + processed);
        }
        if let Some(cause) = meta["cause"].as_str() {
            self.out.cause = Some(cause.into());
        }
        if let Some(index) = meta["message"]["index"].as_u64() {
            self.out.message_index = Some(index as u32);
        }
        if let Some(role) = meta["message"]["role"].as_str() {
            self.out.message_role = Some(role.into());
        }
        // 003 reports `gap` and `unreused` always; 0 is "nothing to say".
        if let Some(gap) = num("gap").filter(|&n| n > 0) {
            self.out.gap = Some(gap);
        }
        if let Some(unreused) = num("unreused").filter(|&n| n > 0) {
            self.out.unreused = Some(unreused);
        }
        if let Some(spliced) = num("spliced") {
            self.out.spliced = Some(spliced);
        }
    }

    fn content(&mut self, at: f64) {
        self.out.ttft_ms.get_or_insert(at);
        self.out.token_times_ms.push(at);
    }

    fn useful(&mut self, at: f64) {
        self.out.tfut_ms.get_or_insert(at);
    }

    /// Usage reported by the system wins over the `: mrun` estimate.
    fn usage(&mut self, prompt: Option<u64>, cached: Option<u64>, output: Option<u64>) {
        if let Some(p) = prompt {
            self.out.prompt_tokens = Some(p as u32);
        }
        if let Some(c) = cached {
            self.out.cached_tokens = Some(c as u32);
        }
        if let Some(o) = output {
            self.out.output_tokens = Some(o as u32);
        }
    }

    fn actionable(call: &(String, String)) -> bool {
        !call.0.trim().is_empty()
            && serde_json::from_str::<Value>(&call.1).is_ok_and(|v| v.is_object())
    }

    fn close_chat_call(&mut self, at: f64) {
        if self
            .open_call
            .take()
            .and_then(|i| self.calls.get(&i))
            .is_some_and(Self::actionable)
        {
            self.useful(at);
        }
    }

    fn chat(&mut self, v: &Value, at: f64) -> Result<(), String> {
        if let Some(error) = v.get("error") {
            return Err(error_text(error));
        }
        let usage = &v["usage"];
        if usage.is_object() {
            self.usage(
                usage["prompt_tokens"].as_u64(),
                usage["prompt_tokens_details"]["cached_tokens"].as_u64(),
                usage["completion_tokens"].as_u64(),
            );
        }
        let Some(choice) = v["choices"].get(0) else {
            return Ok(());
        };
        let delta = &choice["delta"];
        let non_empty = |key: &str| delta[key].as_str().is_some_and(|s| !s.is_empty());
        let calls = delta["tool_calls"].as_array().filter(|c| !c.is_empty());
        if non_empty("content") || non_empty("reasoning_content") || non_empty("reasoning") {
            self.content(at);
        }
        if self.reply.is_empty() {
            self.reply.push(json!({"role": "assistant", "content": ""}));
        }
        for key in ["content", "reasoning_content", "reasoning"] {
            if non_empty(key) {
                self.append(key, delta[key].as_str());
            }
        }
        if non_empty("content") {
            self.close_chat_call(at);
            self.useful(at);
        }
        if let Some(calls) = calls {
            self.content(at);
            for call in calls {
                let index = call["index"].as_u64().unwrap_or(0);
                if self.open_call.is_some_and(|open| open != index) {
                    self.close_chat_call(at);
                }
                self.open_call = Some(index);
                if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) {
                    self.call_ids.insert(index, id.into());
                }
                let entry = self.calls.entry(index).or_default();
                if let Some(name) = call["function"]["name"].as_str() {
                    entry.0.push_str(name);
                }
                if let Some(args) = call["function"]["arguments"].as_str() {
                    entry.1.push_str(args);
                }
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.close_chat_call(at);
            self.out.finish = if reason == "length" {
                Finish::Length
            } else {
                Finish::Stop
            };
        }
        Ok(())
    }

    fn messages(&mut self, name: &str, v: &Value, at: f64) -> Result<(), String> {
        match name {
            "error" => return Err(error_text(&v["error"])),
            "message_start" => {
                let u = &v["message"]["usage"];
                let cached = u["cache_read_input_tokens"].as_u64().unwrap_or(0);
                let prompt = u["input_tokens"].as_u64().map(|input| {
                    input + cached + u["cache_creation_input_tokens"].as_u64().unwrap_or(0)
                });
                self.usage(prompt, Some(cached), None);
            }
            "content_block_start" => {
                let block = &v["content_block"];
                self.reply.push(block.clone());
                if block["type"] == "tool_use" {
                    let name = block["name"].as_str().unwrap_or_default();
                    self.block_call = Some((name.into(), String::new()));
                }
            }
            "content_block_delta" => {
                self.content(at);
                let delta = &v["delta"];
                for key in ["text", "thinking", "signature"] {
                    self.append(key, delta[key].as_str());
                }
                match delta["type"].as_str() {
                    Some("text_delta") if delta["text"].as_str().is_some_and(|s| !s.is_empty()) => {
                        self.useful(at)
                    }
                    Some("input_json_delta") => {
                        if let Some((_, args)) = &mut self.block_call {
                            args.push_str(delta["partial_json"].as_str().unwrap_or_default());
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(call) = self.block_call.take() {
                    if Self::actionable(&call) {
                        self.useful(at);
                    }
                    if let Some(block) = self.reply.last_mut() {
                        block["input"] = arguments(&call.1).unwrap_or(Value::Null);
                    }
                    self.out.tool_calls.push(call);
                }
            }
            "message_delta" => {
                self.usage(None, None, v["usage"]["output_tokens"].as_u64());
                if let Some(reason) = v["delta"]["stop_reason"].as_str() {
                    self.out.finish = if reason == "max_tokens" {
                        Finish::Length
                    } else {
                        Finish::Stop
                    };
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn responses(&mut self, name: &str, v: &Value, at: f64) -> Result<(), String> {
        match name {
            "response.output_text.delta" if v["delta"].as_str().is_some_and(|s| !s.is_empty()) => {
                self.content(at);
                self.useful(at);
            }
            "response.function_call_arguments.delta" => self.content(at),
            "response.output_item.done" => {
                let item = &v["item"];
                self.reply.push(item.clone());
                if item["type"] != "function_call" {
                    return Ok(());
                }
                self.out.tool_calls.push((
                    item["name"].as_str().unwrap_or_default().into(),
                    item["arguments"].as_str().unwrap_or_default().into(),
                ));
                if self.out.tool_calls.last().is_some_and(Self::actionable) {
                    self.useful(at);
                }
            }
            "response.completed" | "response.incomplete" => {
                let r = &v["response"];
                let u = &r["usage"];
                self.usage(
                    u["input_tokens"].as_u64(),
                    u["input_tokens_details"]["cached_tokens"].as_u64(),
                    u["output_tokens"].as_u64(),
                );
                self.out.finish = if r["incomplete_details"]["reason"] == "max_output_tokens" {
                    Finish::Length
                } else {
                    Finish::Stop
                };
            }
            "response.failed" | "error" => {
                return Err(error_text(
                    v["response"].get("error").unwrap_or(&v["error"]),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(mut self, _at: f64) -> Outcome {
        let calls = std::mem::take(&mut self.calls);
        if let (ApiKind::Chat, Some(message), false) =
            (self.api, self.reply.last_mut(), calls.is_empty())
        {
            let call = |(index, (name, args)): (&u64, &(String, String))| {
                let args = if args.trim().is_empty() { "{}" } else { args };
                json!({"id": self.call_ids.get(index), "type": "function",
                    "function": {"name": name, "arguments": args}})
            };
            message["tool_calls"] = calls.iter().map(call).collect();
        }
        self.out.tool_calls.extend(calls.into_values());
        if self.api == ApiKind::Messages {
            self.reply
                .retain(|block| block["type"] != "text" || block["text"] != "");
            if !self.reply.is_empty() {
                self.reply = vec![json!({"role": "assistant", "content": self.reply})];
            }
        }
        let sendable = |(_, args): &(String, String)| arguments(args).is_some();
        if self.out.tool_calls.iter().all(sendable) {
            self.out.reply = self.reply;
        }
        self.out
    }
}

/// A call's arguments as an object; none at all are an empty one.
fn arguments(raw: &str) -> Option<Value> {
    if raw.trim().is_empty() {
        return Some(json!({}));
    }
    serde_json::from_str(raw).ok().filter(Value::is_object)
}

fn error_text(error: &Value) -> String {
    error["message"]
        .as_str()
        .map_or_else(|| error.to_string(), Into::into)
}

/// Tool calls that are malformed against the request's tools: arguments that are not
/// valid JSON, an undeclared tool name, or arguments that fail the tool's schema.
pub fn malformed_calls(api: ApiKind, request: &Value, calls: &[(String, String)]) -> u32 {
    let tools: Vec<(&str, &Value)> = request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| match api {
            ApiKind::Chat => Some((
                t["function"]["name"].as_str()?,
                &t["function"]["parameters"],
            )),
            ApiKind::Messages => Some((t["name"].as_str()?, &t["input_schema"])),
            ApiKind::Responses => Some((t["name"].as_str()?, &t["parameters"])),
        })
        .collect();
    calls
        .iter()
        .filter(|(name, args)| {
            let args = if args.trim().is_empty() { "{}" } else { args };
            let Ok(value) = serde_json::from_str::<Value>(args) else {
                return true;
            };
            match tools.iter().find(|(n, _)| n == name) {
                Some((_, schema)) => !schema_ok(schema, &value),
                None => true,
            }
        })
        .count() as u32
}

/// The JSON Schema keywords tool definitions use: `type`, `enum`, `required`, `properties`,
/// `additionalProperties: false` and `items`. Unknown keywords pass.
fn schema_ok(schema: &Value, value: &Value) -> bool {
    let types: Vec<&str> = match &schema["type"] {
        Value::String(t) => vec![t.as_str()],
        Value::Array(ts) => ts.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let type_ok = types.is_empty()
        || types.iter().any(|t| match *t {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.is_i64() || value.is_u64(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => true,
        });
    if !type_ok {
        return false;
    }
    if let Some(options) = schema["enum"].as_array()
        && !options.contains(value)
    {
        return false;
    }
    if let Some(object) = value.as_object() {
        let props = schema["properties"].as_object();
        let required = schema["required"].as_array().into_iter().flatten();
        if required
            .filter_map(Value::as_str)
            .any(|k| !object.contains_key(k))
        {
            return false;
        }
        for (key, v) in object {
            match props.and_then(|p| p.get(key)) {
                Some(sub) if !schema_ok(sub, v) => return false,
                None if schema["additionalProperties"] == false => return false,
                _ => {}
            }
        }
    }
    if let (Some(items), Some(array)) = (schema.get("items"), value.as_array()) {
        return array.iter().all(|v| schema_ok(items, v));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(api: ApiKind, frames: &[&str]) -> Outcome {
        let mut reader = Reader::new(api);
        for (i, frame) in frames.iter().enumerate() {
            reader.block(frame, i as f64 * 10.0).unwrap();
        }
        reader.finish(frames.len() as f64 * 10.0)
    }

    #[test]
    fn chat_ttft_ignores_role_only_chunks_and_comments() {
        let out = read(
            ApiKind::Chat,
            &[
                ": keepalive\n\n",
                ": mrun {\"cached\":3,\"processed\":7,\"max_tokens\":5,\"cause\":\"diverged\",\"message\":{\"index\":2,\"role\":\"user\"}}\n\n",
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n\n",
                "data: [DONE]\n\n",
            ],
        );
        assert_eq!(out.ttft_ms, Some(30.0));
        assert_eq!(out.tfut_ms, Some(40.0));
        assert_eq!(
            (out.prompt_tokens, out.cached_tokens, out.output_tokens),
            (Some(10), Some(3), Some(2))
        );
        assert_eq!(out.cause.as_deref(), Some("diverged"));
        assert_eq!(out.message_index, Some(2));
        assert_eq!(out.message_role.as_deref(), Some("user"));
        assert_eq!(out.finish, Finish::Length);
        assert!(!out.stopped_short(2));
        assert!(!out.empty_reply());
    }

    #[test]
    fn the_reply_is_kept_in_the_shape_of_its_api() {
        let chat = read(
            ApiKind::Chat,
            &[
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"h\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"m\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"p\\\"\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":1}\"}}]}}]}\n\n",
            ],
        );
        assert_eq!(
            chat.reply,
            [
                json!({"role": "assistant", "content": "", "reasoning_content": "hm",
                "tool_calls": [{"id": "a", "type": "function",
                    "function": {"name": "read", "arguments": "{\"p\":1}"}}]})
            ]
        );
        let messages = read(
            ApiKind::Messages,
            &[
                "event: content_block_start\ndata: {\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
                "event: content_block_delta\ndata: {\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n",
                "event: content_block_delta\ndata: {\"delta\":{\"type\":\"signature_delta\",\"signature\":\"s\"}}\n\n",
                "event: content_block_stop\ndata: {}\n\n",
                "event: content_block_start\ndata: {\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_stop\ndata: {}\n\n",
                "event: content_block_start\ndata: {\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"ls\",\"input\":{}}}\n\n",
                "event: content_block_stop\ndata: {}\n\n",
            ],
        );
        assert_eq!(
            messages.reply,
            [json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "s"},
                {"type": "tool_use", "id": "t", "name": "ls", "input": {}}]})]
        );
        let item =
            "{\"type\":\"function_call\",\"call_id\":\"c\",\"name\":\"ls\",\"arguments\":\"ARGS\"}";
        let frame = format!("event: response.output_item.done\ndata: {{\"item\":{item}}}\n\n");
        let valid = read(ApiKind::Responses, &[&frame.replace("ARGS", "{}")]);
        assert_eq!(valid.reply[0]["call_id"], "c");
        // No client could send this call back.
        assert!(read(ApiKind::Responses, &[&frame]).reply.is_empty());
    }

    /// `gap` and `unreused` from the comment, and the 10 % rule for "ended early".
    #[test]
    fn gap_unreused_and_ended_early() {
        let out = read(
            ApiKind::Chat,
            &[
                ": mrun {\"cached\":100,\"processed\":300,\"cause\":\"gap\",\"gap\":300,\"unreused\":300,\"spliced\":12}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":400,\"completion_tokens\":91}}\n\n",
            ],
        );
        assert_eq!(out.cause.as_deref(), Some("gap"));
        assert_eq!(
            (out.gap, out.unreused, out.spliced),
            (Some(300), Some(300), Some(12))
        );
        // 91 of 100: short, but within 10 %.
        assert!(out.stopped_short(100) && !out.ended_early(100));
        // 89 of 100: ended early.
        let early = Outcome {
            output_tokens: Some(89),
            ..out.clone()
        };
        assert!(early.ended_early(100));
        let diverged = read(
            ApiKind::Chat,
            &[
                ": mrun {\"cached\":5,\"processed\":5,\"cause\":\"diverged\",\"gap\":0,\"unreused\":0,\"message\":{\"index\":3,\"role\":\"assistant\"}}\n\n",
            ],
        );
        assert_eq!(
            (
                diverged.cause.as_deref(),
                diverged.message_index,
                diverged.message_role.as_deref()
            ),
            (Some("diverged"), Some(3), Some("assistant"))
        );
        assert_eq!(
            (diverged.gap, diverged.unreused),
            (None, None),
            "0 is not reported"
        );
    }

    #[test]
    fn empty_deltas_and_incomplete_calls_are_not_useful() {
        for (api, frame) in [
            (
                ApiKind::Messages,
                "event: content_block_delta\ndata: {\"delta\":{\"type\":\"text_delta\",\"text\":\"\"}}\n\n",
            ),
            (
                ApiKind::Responses,
                "event: response.output_text.delta\ndata: {\"delta\":\"\"}\n\n",
            ),
            (
                ApiKind::Chat,
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]}}]}\n\n",
            ),
        ] {
            assert_eq!(read(api, &[frame]).tfut_ms, None);
        }
    }

    #[test]
    fn messages_and_responses_tool_calls() {
        let out = read(
            ApiKind::Messages,
            &[
                "event: ping\ndata: {\"type\":\"ping\"}\n\n",
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":4,\"cache_read_input_tokens\":6}}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"name\":\"read\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"p\\\":1}\"}}\n\n",
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":3}}\n\n",
            ],
        );
        assert_eq!((out.ttft_ms, out.tfut_ms), (Some(30.0), Some(40.0)));
        assert_eq!((out.prompt_tokens, out.cached_tokens), (Some(10), Some(6)));
        assert_eq!(out.tool_calls, vec![("read".into(), "{\"p\":1}".into())]);
        assert!(out.stopped_short(8));
        assert!(!out.empty_reply(), "a tool call is a reply");

        let out = read(
            ApiKind::Responses,
            &[
                "event: response.created\ndata: {\"type\":\"response.created\"}\n\n",
                "event: response.reasoning_text.delta\ndata: {\"delta\":\"hm\"}\n\n",
                "event: response.function_call_arguments.delta\ndata: {\"delta\":\"{\"}\n\n",
                "event: response.output_item.done\ndata: {\"item\":{\"type\":\"function_call\",\"name\":\"x\",\"arguments\":\"{\"}}\n\n",
                "event: response.incomplete\ndata: {\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":9,\"input_tokens_details\":{\"cached_tokens\":1},\"output_tokens\":4}}}\n\n",
            ],
        );
        assert_eq!((out.ttft_ms, out.tfut_ms), (Some(20.0), None));
        assert_eq!(out.finish, Finish::Length);
        assert_eq!(out.prompt_tokens, Some(9));
    }

    #[test]
    fn malformed_tool_calls_are_counted() {
        let request = json!({"tools": [{"type": "function", "function": {"name": "read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                "required": ["path"], "additionalProperties": false}}}]});
        let calls = |c: &[(&str, &str)]| -> Vec<(String, String)> {
            c.iter()
                .map(|(n, a)| (n.to_string(), a.to_string()))
                .collect()
        };
        let count = |c: &[(&str, &str)]| malformed_calls(ApiKind::Chat, &request, &calls(c));
        assert_eq!(count(&[("read", r#"{"path": "a"}"#)]), 0);
        assert_eq!(count(&[("read", r#"{"path": "a""#)]), 1, "invalid JSON");
        assert_eq!(count(&[("write", r#"{"path": "a"}"#)]), 1, "undeclared");
        assert_eq!(count(&[("read", r#"{"path": 3}"#)]), 1, "wrong type");
        assert_eq!(count(&[("read", r#"{}"#)]), 1, "missing required");
        assert_eq!(count(&[("read", r#"{"path": "a", "x": 1}"#)]), 1, "extra");
    }

    #[test]
    fn natural_requests_keep_the_clients_limit_and_never_ignore_eos() {
        let body = json!({"model": "a", "messages": [], "max_tokens": 900, "ignore_eos": true});
        let chat = prepare_natural(ApiKind::Chat, &body, Some("b"));
        assert_eq!(
            (chat["model"].as_str(), chat["max_tokens"].as_u64()),
            (Some("b"), Some(900))
        );
        assert!(chat.get("ignore_eos").is_none());
        assert_eq!(chat["stream_options"]["include_usage"], true);
        let open = prepare_natural(ApiKind::Messages, &json!({"messages": []}), None);
        assert_eq!(open["max_tokens"], NATURAL_MAX_TOKENS);
        let resp = prepare_natural(ApiKind::Responses, &json!({"input": "x"}), None);
        assert_eq!(resp["max_output_tokens"], NATURAL_MAX_TOKENS);
        let completion = json!({"messages": [], "max_completion_tokens": 7});
        let chat = prepare_natural(ApiKind::Chat, &completion, None);
        assert!(chat.get("max_tokens").is_none());
        let empty = Outcome {
            finish: Finish::Stop,
            ..Outcome::default()
        };
        assert!(empty.empty_reply());
    }

    #[test]
    fn prepare_sets_stream_limit_model_and_ignore_eos() {
        let body = json!({"model": "a", "messages": [], "max_completion_tokens": 9});
        let chat = prepare(ApiKind::Chat, &body, Some("b"), 64, IgnoreEos::Body);
        assert_eq!(chat["model"], "b");
        assert_eq!(chat["max_tokens"], 64);
        assert_eq!(chat["max_completion_tokens"], 64);
        assert_eq!(chat["stream_options"]["include_usage"], true);
        assert_eq!(chat["ignore_eos"], true);
        let resp = prepare(ApiKind::Responses, &body, None, 8, IgnoreEos::MrunHeader);
        assert_eq!(resp["model"], "a");
        assert_eq!(resp["max_output_tokens"], 8);
        assert!(resp.get("ignore_eos").is_none());
    }
}
