//! Responses request decoding: input items into turns, tools (functions, namespaces, Codex's
//! client-executed tool search) and options.

use super::naming::TOOL_SEARCH;
use crate::api::chat_completions::openai_effort;
use crate::api::decode::{
    Content, DecodeOptions, arr, check_counts, check_tool, function_tool, join_text_parts, obj,
    openai_tool_choice, openai_tool_content, openai_user_content, opt_bool, opt_f32, opt_str,
    opt_u32, raw_args, response_format, str_field, text_part,
};
use crate::api::model::{
    ApiError, ApiKind, AssistantPart, ChatRequest, Message, NAMESPACE_SEP, ToolChoice, ToolDef,
};
use crate::chat::reasoning;
use serde_json::{Map, Value, json};

/// Top-level fields mrun reads, rejects or knowingly ignores (Codex's included); any
/// other is logged `ignored-field`.
pub const KNOWN: &[&str] = &[
    "model",
    "input",
    "instructions",
    "max_output_tokens",
    "parallel_tool_calls",
    "repetition_penalty",
    "stream",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "reasoning",
    "text",
    "previous_response_id",
    "conversation",
    "prompt_cache_key",
    "client_metadata",
    "stream_options",
    "service_tier",
    "include",
    "store",
    "metadata",
    "user",
];

pub fn decode(body: &Value, options: DecodeOptions) -> Result<ChatRequest, ApiError> {
    obj(body, "body")?;
    crate::api::decode::ignore_unknown(body, KNOWN, "");
    check_counts(body, "input")?;
    let mut request = ChatRequest::new(ApiKind::Responses);
    request.model = opt_str(body, "model", "body")?
        .unwrap_or_default()
        .to_string();
    for key in ["previous_response_id", "conversation"] {
        if !body[key].is_null() {
            return Err(ApiError::invalid(
                format!("{key} needs stored state; mrun serves stateless requests only"),
                key,
            ));
        }
    }
    if let Some(instructions) = opt_str(body, "instructions", "body")?
        && !instructions.is_empty()
    {
        request.system.push(instructions.to_string());
    }

    let mut offered = Vec::new();
    if let Some(tools) = body.get("tools").filter(|t| !t.is_null()) {
        for (i, tool) in arr(tools, "tools")?.iter().enumerate() {
            let path = format!("tools[{i}]");
            obj(tool, &path)?;
            match str_field(tool, "type", &path)? {
                "function" => request
                    .tools
                    .push(function_tool(tool, &path, "parameters", None)?),
                // MCP and sub-agent tools: flattened to `<namespace>__<tool>`.
                "namespace" => {
                    let namespace = str_field(tool, "name", &path)?;
                    for (j, inner) in arr(&tool["tools"], &format!("{path}.tools"))?
                        .iter()
                        .enumerate()
                    {
                        let ipath = format!("{path}.tools[{j}]");
                        request.tools.push(function_tool(
                            inner,
                            &ipath,
                            "parameters",
                            Some(namespace),
                        )?);
                    }
                }
                // Codex's client-executed tool search: the model calls it like a function; the
                // call goes back as a `tool_search_call` item.
                "tool_search" => request.tools.push(ToolDef {
                    name: TOOL_SEARCH.into(),
                    description: tool["description"]
                        .as_str()
                        .unwrap_or("Search the available tools by keyword; matching tool definitions are returned and can be called afterwards.")
                        .to_string(),
                    schema: match &tool["parameters"] {
                        Value::Null => json!({"type": "object",
                            "properties": {"query": {"type": "string"}}, "required": ["query"]}),
                        schema => schema.clone(),
                    },
                    ..Default::default()
                }),
                // Codex's `apply_patch`: the model writes free text, passed on as it is.
                "custom" => request.tools.push(custom_tool(tool, &path)?),
                // Hosted tools Codex offers by default and mrun cannot run: dropped so the
                // request still works.
                hosted if hosted.starts_with("web_search") || hosted == "image_generation" => {
                    eprintln!("mrun: tool-dropped ({hosted})");
                    continue;
                }
                other => {
                    return Err(ApiError::invalid(
                        format!("tool type '{other}' is not supported; only function, custom, namespace and tool_search tools are"),
                        format!("{path}.type"),
                    ));
                }
            }
            offered.push(echoed_tool(tool));
        }
    }

    match &body["input"] {
        Value::String(text) => request.messages.push(Message::user_text(text.clone())),
        Value::Array(items) => decode_items(items, options, &mut request)?,
        Value::Null => {}
        _ => {
            return Err(ApiError::invalid(
                "input must be a string or an array",
                "input",
            ));
        }
    }
    if request.messages.is_empty() && request.system.is_empty() {
        return Err(ApiError::invalid("input must not be empty", "input"));
    }

    request.tool_choice = openai_tool_choice(&request, &body["tool_choice"])?;
    request.parallel_tool_calls = opt_bool(body, "parallel_tool_calls")?.unwrap_or(true);
    let format = &body["text"]["format"];
    request.response_format = response_format(format, format, "text.format")?;
    request.max_output_tokens = opt_u32(body, "max_output_tokens")?;
    request.sampling.temperature = opt_f32(body, "temperature")?;
    request.sampling.top_p = opt_f32(body, "top_p")?;
    request.sampling.repetition_penalty = opt_f32(body, "repetition_penalty")?;
    // Codex always sends `reasoning` (without an effort for unknown models): no effort means the
    // model's default, thinking on; `none`/`minimal` turn it off.
    request.reasoning = match &body["reasoning"] {
        Value::Null => openai_effort(None),
        reasoning => {
            obj(reasoning, "reasoning")?;
            openai_effort(opt_str(reasoning, "effort", "reasoning")?)
        }
    };
    request.stream = opt_bool(body, "stream")?.unwrap_or(false);
    let choice = &body["tool_choice"];
    let choice = match &request.tool_choice {
        ToolChoice::Named(name) => json!({"type": choice["type"], "name": name}),
        _ if choice.is_null() => "auto".into(),
        _ => choice.clone(),
    };
    request.echo = Map::from_iter([
        ("tools".into(), Value::Array(offered)),
        ("tool_choice".into(), choice),
        (
            "parallel_tool_calls".into(),
            request.parallel_tool_calls.into(),
        ),
        ("metadata".into(), metadata(&body["metadata"])?),
    ]);
    Ok(request)
}

/// A tool as the response object repeats it: as sent, a function with the fields the API always
/// has (`parameters`, `strict`, `description`) at what mrun uses without them.
fn echoed_tool(tool: &Value) -> Value {
    let mut tool = tool.clone();
    if tool["type"] == "namespace" {
        if let Some(tools) = tool["tools"].as_array_mut() {
            for inner in tools {
                *inner = echoed_tool(inner);
            }
        }
    } else if tool["type"] == "function" {
        if tool["parameters"].is_null() {
            tool["parameters"] = json!({"type": "object", "properties": {}});
        }
        if !tool["strict"].is_boolean() {
            tool["strict"] = false.into();
        }
        if tool["description"].is_null() {
            tool["description"] = Value::Null;
        }
    }
    tool
}

/// `metadata` within the API's limits: 16 pairs of strings, keys to 64 characters, values to 512.
fn metadata(value: &Value) -> Result<Value, ApiError> {
    if value.is_null() {
        return Ok(json!({}));
    }
    let map = obj(value, "metadata")?;
    if map.len() > 16 || map.keys().any(|k| k.chars().count() > 64) {
        return Err(ApiError::invalid(
            "metadata holds at most 16 keys of at most 64 characters",
            "metadata",
        ));
    }
    for (key, value) in map {
        if value.as_str().is_none_or(|v| v.chars().count() > 512) {
            return Err(ApiError::invalid(
                "a metadata value is a string of at most 512 characters",
                format!("metadata.{key}"),
            ));
        }
    }
    Ok(value.clone())
}

/// A `custom` tool as a function of one string, `input`. The grammar its input must follow is
/// shown to the model, not enforced.
fn custom_tool(tool: &Value, path: &str) -> Result<ToolDef, ApiError> {
    let mut description = opt_str(tool, "description", path)?
        .unwrap_or_default()
        .to_string();
    if let Some(definition) = tool["format"]["definition"].as_str() {
        let syntax = tool["format"]["syntax"].as_str().unwrap_or("grammar");
        description.push_str(&format!(
            "\n\n`input` must match this {syntax} grammar:\n{definition}"
        ));
    }
    let def = ToolDef {
        name: str_field(tool, "name", path)?.to_string(),
        description,
        schema: json!({"type": "object", "properties": {"input": {"type": "string"}},
            "required": ["input"], "additionalProperties": false}),
        custom: true,
        ..Default::default()
    };
    check_tool(&def, path)?;
    Ok(def)
}

/// Input items in order; consecutive assistant output (reasoning, messages, function calls)
/// forms one assistant turn.
fn decode_items(
    items: &[Value],
    options: DecodeOptions,
    request: &mut ChatRequest,
) -> Result<(), ApiError> {
    let mut assistant: Vec<AssistantPart> = Vec::new();
    let mut assistant_start = 0u32;
    let flush = |assistant: &mut Vec<AssistantPart>, messages: &mut Vec<Message>| {
        // Reasoning alone is no turn: there is nothing to attach it to.
        if assistant
            .iter()
            .any(|p| !matches!(p, AssistantPart::Reasoning(_)))
        {
            messages.push(Message::Assistant(std::mem::take(assistant)));
        }
        assistant.clear();
    };
    for (i, item) in items.iter().enumerate() {
        label(request, i.saturating_sub(1) as u32, assistant_start);
        let assistant_was_empty = assistant.is_empty();
        let path = format!("input[{i}]");
        obj(item, &path)?;
        let kind = match opt_str(item, "type", &path)? {
            Some(kind) => kind,
            None if !item["role"].is_null() => "message",
            None => return Err(ApiError::invalid("input item has no type", path)),
        };
        match kind {
            "message" => {
                let role = str_field(item, "role", &path)?;
                match role {
                    "assistant" => {
                        let text = content_text(&item["content"], &path, false)?;
                        if !text.is_empty() {
                            assistant.push(AssistantPart::Text(text));
                        }
                    }
                    "user" | "system" | "developer" => {
                        flush(&mut assistant, &mut request.messages);
                        if role == "user" {
                            openai_user_content(
                                &item["content"],
                                &path,
                                options,
                                &["input_text", "output_text", "text"],
                            )?
                            .push_user(request);
                            continue;
                        }
                        let text = content_text(&item["content"], &path, false)?;
                        if text.trim().is_empty() {
                            // An empty system message says nothing; some templates refuse it.
                        } else if request.messages.is_empty() {
                            request.system.push(text);
                        } else {
                            request.messages.push(Message::System(text));
                        }
                    }
                    other => {
                        return Err(ApiError::invalid(
                            format!("unsupported role '{other}'"),
                            format!("{path}.role"),
                        ));
                    }
                }
            }
            "function_call" => {
                let raw_args = raw_args(&item["arguments"]);
                let name = str_field(item, "name", &path)?;
                let name = match opt_str(item, "namespace", &path)? {
                    Some(namespace) => format!("{namespace}{NAMESPACE_SEP}{name}"),
                    None => name.to_string(),
                };
                assistant.push(AssistantPart::ToolCall {
                    id: str_field(item, "call_id", &path)?.to_string(),
                    name,
                    raw_args,
                });
            }
            "custom_tool_call" => {
                assistant.push(AssistantPart::ToolCall {
                    id: str_field(item, "call_id", &path)?.to_string(),
                    name: str_field(item, "name", &path)?.to_string(),
                    raw_args: json!({"input": item["input"]}).to_string(),
                });
            }
            "tool_search_call" => {
                let raw_args = raw_args(&item["arguments"]);
                assistant.push(AssistantPart::ToolCall {
                    id: str_field(item, "call_id", &path)?.to_string(),
                    name: TOOL_SEARCH.to_string(),
                    raw_args,
                });
            }
            // The tools a search returned: their definitions are rendered here, in the tool
            // result, and they are callable from now on without entering the tools region.
            "tool_search_output" => {
                flush(&mut assistant, &mut request.messages);
                let call_id = str_field(item, "call_id", &path)?.to_string();
                let mut found = Vec::new();
                for (j, tool) in arr(&item["tools"], &format!("{path}.tools"))?
                    .iter()
                    .enumerate()
                {
                    let tpath = format!("{path}.tools[{j}]");
                    match tool["type"].as_str() {
                        Some("namespace") => {
                            let namespace = str_field(tool, "name", &tpath)?;
                            for (k, inner) in arr(&tool["tools"], &format!("{tpath}.tools"))?
                                .iter()
                                .enumerate()
                            {
                                found.push(function_tool(
                                    inner,
                                    &format!("{tpath}.tools[{k}]"),
                                    "parameters",
                                    Some(namespace),
                                )?);
                            }
                        }
                        _ => found.push(function_tool(tool, &tpath, "parameters", None)?),
                    }
                }
                let mut content = String::new();
                for mut tool in found {
                    tool.deferred = true;
                    content.push_str(&tool.definition().to_string());
                    content.push('\n');
                    if !request.tools.iter().any(|t| t.name == tool.name) {
                        request.tools.push(tool);
                    }
                }
                Content::of(content.trim_end()).push_result(request, call_id, false);
            }
            "reasoning" => {
                if let Some(text) = reasoning_text(item) {
                    assistant.push(AssistantPart::Reasoning(text));
                }
            }
            "function_call_output" | "custom_tool_call_output" => {
                flush(&mut assistant, &mut request.messages);
                let call_id = str_field(item, "call_id", &path)?.to_string();
                openai_tool_content(&item["output"], &format!("{path}.output"), options)?
                    .push_result(request, call_id, false);
            }
            "item_reference" => {
                return Err(ApiError::invalid(
                    "item_reference needs stored state; send the item itself",
                    path,
                ));
            }
            // What another server ran or stored (`web_search_call`, `compaction`): a session
            // that moved here goes on without it.
            _ => crate::api::log::ignored_field(&path),
        }
        if assistant_was_empty && !assistant.is_empty() {
            assistant_start = i as u32;
        }
    }
    flush(&mut assistant, &mut request.messages);
    label(
        request,
        items.len().saturating_sub(1) as u32,
        assistant_start,
    );
    Ok(())
}

/// API indices for messages added since the last call: an assistant turn takes the index of
/// its first item, everything else `index`.
fn label(request: &mut ChatRequest, index: u32, assistant_start: u32) {
    for k in request.api_index.len()..request.messages.len() {
        let i = match request.messages[k] {
            Message::Assistant(_) => assistant_start,
            _ => index,
        };
        request.api_index.push(i);
    }
}

/// Reasoning text of a replayed item: from mrun's `encrypted_content`, else from
/// `reasoning_text` content; another provider's blob is dropped.
fn reasoning_text(item: &Value) -> Option<String> {
    if let Some(text) = item["encrypted_content"]
        .as_str()
        .and_then(reasoning::decode_content)
    {
        return Some(text);
    }
    let text: String = item["content"]
        .as_array()?
        .iter()
        .filter(|p| p["type"] == "reasoning_text")
        .filter_map(|p| p["text"].as_str())
        .collect();
    (!text.is_empty()).then_some(text)
}

/// Message content: a string, or text parts joined. Media in user content is refused with its
/// path.
fn content_text(content: &Value, path: &str, user: bool) -> Result<String, ApiError> {
    join_text_parts(
        content,
        path,
        |part| match part["type"].as_str() {
            Some("refusal") if !user => Some(part["refusal"].as_str().unwrap_or_default()),
            _ => text_part(part, &["input_text", "output_text", "text"]),
        },
        "only text content is supported here (images go in user messages)",
    )
}
