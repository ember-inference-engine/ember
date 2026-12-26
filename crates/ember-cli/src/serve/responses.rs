//! The Responses and Messages reply surfaces; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// The buffered answer and stop fields for one Messages request.
pub(crate) fn messages_answer(
    tokenizer: &ember_core::Tokenizer,
    stop_sequences: &[String],
    out: &[u32],
    stopped_by_id: bool,
) -> Result<(String, &'static str, Option<String>)> {
    let (_, visible) = split_answer(tokenizer, out)?;
    if let Some((cut, stop)) = cut_at_stop_string(stop_sequences, &visible) {
        return Ok((
            visible[..cut].to_string(),
            "stop_sequence",
            Some(stop.to_string()),
        ));
    }
    let reason = if stopped_by_id {
        "end_turn"
    } else {
        "max_tokens"
    };
    Ok((visible, reason, None))
}

/// Messages reply state. The validated history belongs only to the canonical
/// prompt, never to the plan cloned across reply lanes.
#[derive(Clone)]
pub(crate) struct MessagesPlan {
    pub(crate) id: String,
    pub(crate) stop_sequences: Vec<String>,
}

#[cfg(test)]
pub(crate) fn messages_plan(
    body: &serde_json::Value,
) -> Result<(serde_json::Value, MessagesPlan), ProtocolError> {
    messages_plan_stamped(body, &RequestStamp::now(), false)
}

pub(crate) fn messages_plan_stamped(
    body: &serde_json::Value,
    stamp: &RequestStamp,
    deepseek_surface: bool,
) -> Result<(serde_json::Value, MessagesPlan), ProtocolError> {
    if let Err(message) = parse_cache_salt_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_prefix_requirement_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_priority_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    let (mut canonical, stop_sequences) =
        protocols::parse_messages_to_chat_body(body, true, deepseek_surface)?;
    let (id, _) = stamp.request_id("msg");
    let plan = MessagesPlan { id, stop_sequences };
    TestControls::carry(body, &mut canonical);
    carry_cache_salt(body, &mut canonical);
    carry_prefix_requirement(body, &mut canonical);
    carry_priority(body, &mut canonical);
    Ok((canonical, plan))
}

/// Buffered Anthropic `message` object.
#[cfg(test)]
pub(crate) fn messages_reply(
    plan: &MessagesPlan,
    model: &str,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    cached: usize,
    stopped_by_id: bool,
) -> Result<serde_json::Value> {
    let (answer, stop_reason, stop_sequence) =
        messages_answer(tokenizer, &plan.stop_sequences, out, stopped_by_id)?;
    let usage = protocols::messages_usage(ids.len() as u64, out.len() as u64, cached as u64);
    Ok(protocols::messages_response(
        &plan.id,
        model,
        &answer,
        stop_reason,
        stop_sequence.as_deref(),
        &usage,
    ))
}

/// Request keys outside the parsed `ResponsesRequest` that this serving slice
/// would otherwise drop. A dropped control looks accepted to a client, so each
/// one is a 400 rather than a silent no-op.
pub(crate) fn responses_body_control_errors(body: &serde_json::Value) -> Result<(), ProtocolError> {
    let present = |key: &str| body.get(key).is_some_and(|value| !value.is_null());
    if present("prompt") {
        return Err(ProtocolError::bad_request(
            "prompt references are not supported: this server stores no prompts",
        ));
    }
    if present("max_tokens") || present("max_completion_tokens") {
        return Err(ProtocolError::bad_request(
            "max_tokens and max_completion_tokens are not supported; use max_output_tokens",
        ));
    }
    if let Some(text) = body.get("text").filter(|value| !value.is_null()) {
        let Some(text) = text.as_object() else {
            return Err(ProtocolError::bad_request("text must be an object"));
        };
        if text.get("verbosity").is_some_and(|value| !value.is_null()) {
            return Err(ProtocolError::bad_request(
                "text.verbosity is not supported",
            ));
        }
    }
    for key in [
        "stop_token_ids",
        "stop_token_sequences",
        "return_token_ids",
        "response_format",
        "prompt_cache_key",
        "stream_options",
    ] {
        if present(key) {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not supported"
            )));
        }
    }
    for key in ["ignore_eos", "continue_final_message"] {
        let Some(value) = body.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        match value.as_bool() {
            Some(true) => {
                return Err(ProtocolError::bad_request(format!(
                    "{key} is not supported"
                )))
            }
            Some(false) => {}
            None => return Err(ProtocolError::bad_request(format!("{key} must be boolean"))),
        }
    }
    if present("reasoning") {
        return Err(ProtocolError::bad_request(
            "reasoning controls are not supported; the package's template decides thinking",
        ));
    }
    Ok(())
}

/// The controls `/v1/responses` cannot honor yet. The parser accepts them for the
/// route's schema; the serving layer refuses them before an SSE header so a client
/// never receives a successful-looking answer that ignored its request.
pub(crate) fn responses_serving_errors(request: &ResponsesRequest) -> Result<(), ProtocolError> {
    if let Some(tool) = request.tools.iter().find(|tool| tool["type"] != "function") {
        return Err(ProtocolError::bad_request(format!(
            "{} is not supported on /v1/responses; only client function tools are supported",
            tool["type"]
        )));
    }
    if let Some(format) = request.text_format.as_ref() {
        if format.get("type").and_then(|v| v.as_str()) != Some("text") {
            return Err(ProtocolError::bad_request(
                "structured text formats are not supported; only text output is served",
            ));
        }
    }
    if !request.include.is_empty() {
        return Err(ProtocolError::bad_request(
            "include is not supported: this server does not emit logprobs or reasoning payloads",
        ));
    }
    if request.top_logprobs.is_some()
        || !request.logprob_token_ids.is_empty()
        || request.return_tokens_as_token_ids
    {
        return Err(ProtocolError::bad_request(
            "logprobs are not served by this runtime",
        ));
    }
    if request.effort.is_some() {
        return Err(ProtocolError::bad_request(
            "reasoning effort is not supported: the package's template decides thinking",
        ));
    }
    if request
        .max_output_tokens
        .is_some_and(|limit| limit == 0 || limit > i64::MAX as u64)
    {
        return Err(ProtocolError::bad_request(
            "output limit must be between 1 and the available context",
        ));
    }
    for item in &request.input {
        match item {
            ResponsesInputItem::Message { role, .. } if role == "tool" => {
                return Err(ProtocolError::bad_request(
                    "use function_call_output with a call_id for Responses tool history",
                ));
            }
            ResponsesInputItem::FunctionCall {
                namespace: Some(_), ..
            } => {
                return Err(ProtocolError::bad_request(
                    "tool namespaces are not supported",
                ));
            }
            ResponsesInputItem::CustomToolCall { .. }
            | ResponsesInputItem::CustomToolOutput { .. } => {
                return Err(ProtocolError::bad_request(
                    "custom tool history is not supported",
                ));
            }
            ResponsesInputItem::Message { .. }
            | ResponsesInputItem::FunctionCall { .. }
            | ResponsesInputItem::ToolOutput { .. } => {}
            ResponsesInputItem::Reasoning { .. } => {
                return Err(ProtocolError::bad_request(
                    "reasoning history is not supported",
                ));
            }
        }
    }
    Ok(())
}

/// The pre-SSE image refusals for Responses. The chat route keeps its documented
/// 422 codes; this client surface gets its OpenAI-shaped 400 envelope instead.
pub(crate) fn responses_image_error(
    serving: &Serving,
    images: &[ember_core::VisionInputs],
) -> Option<String> {
    if images.is_empty() {
        return None;
    }
    if !serving.contract {
        return Some(
            "image requests require contract serving; restart ember serve with --contract"
                .to_string(),
        );
    }
    let strict = images.len() > 1;
    image_support_error(images, VisionLimits::of(&serving.contracts), |patches| {
        crate::contract_stage::vision_coverage(&serving.contracts, patches, strict)
    })
}

/// An image reference the serving path can read. The reference layer keeps image
/// URLs opaque; this runtime decodes data URLs and local paths, so a remote URL is
/// refused instead of being mistaken for a filename.
fn responses_image_source(url: String) -> Result<String, ProtocolError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(ProtocolError::bad_request(
            "remote image URLs are not fetched; send a data URL or a local path",
        ));
    }
    Ok(url)
}

fn responses_content_text(
    content: Vec<ResponsesContent>,
    role: &str,
    images: &mut Vec<serde_json::Value>,
) -> Result<String, ProtocolError> {
    let mut text = String::new();
    for part in content {
        match part {
            ResponsesContent::Text(value) if text.is_empty() => text = value,
            ResponsesContent::Text(value) => text.push_str(&value),
            ResponsesContent::ImageUrl(url) if role == "user" => {
                text.push_str(&ember_core::chat::image_placeholder(images.len()));
                images.push(serde_json::Value::String(responses_image_source(url)?));
            }
            ResponsesContent::ImageUrl(_) => {
                return Err(ProtocolError::bad_request(
                    "images are only supported in user messages",
                ));
            }
        }
    }
    Ok(text)
}

/// Turn the stateless Responses input items into the chat request the existing
/// staging ladder already knows. Text is rendered through the package template;
/// images use the same data-URL/path decoder as chat requests.
pub(crate) fn responses_chat_body(
    request: ResponsesRequest,
    original: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ResponsesPlan), ProtocolError> {
    use serde_json::{json, Value};

    let mut messages: Vec<Value> = Vec::with_capacity(request.input.len());
    let mut images = Vec::new();
    let mut system = request.instructions.unwrap_or_default();
    let mut items = request.input.into_iter().peekable();
    while let Some(item) = items.next() {
        match item {
            ResponsesInputItem::Message { role, content } => {
                let text = responses_content_text(content, &role, &mut images)?;
                if text.is_empty() {
                    continue;
                }
                if matches!(role.as_str(), "system" | "developer") {
                    if !messages.is_empty() {
                        return Err(ProtocolError::bad_request(
                            "system and developer messages must come before other input messages",
                        ));
                    }
                    if system.is_empty() {
                        system = text;
                    } else {
                        system.push_str("\n\n");
                        system.push_str(&text);
                    }
                } else {
                    let mut turn = Value::Object(serde_json::Map::new());
                    turn["role"] = Value::String(role);
                    turn["content"] = Value::String(text);
                    messages.push(turn);
                }
            }
            call @ ResponsesInputItem::FunctionCall { .. } => {
                // Responses has one item per call. The native templates expect
                // one assistant turn for the whole parallel batch, followed
                // by tool result turns carrying their original call IDs.
                let mut calls = Vec::new();
                let mut next = Some(call);
                while let Some(ResponsesInputItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                }) = next
                {
                    let mut call = json!({"type": "function"});
                    call["id"] = Value::String(call_id);
                    call["function"]["name"] = Value::String(name);
                    call["function"]["arguments"] = arguments;
                    calls.push(call);
                    next = items
                        .next_if(|item| matches!(item, ResponsesInputItem::FunctionCall { .. }));
                }
                if let Some(previous) = messages
                    .last_mut()
                    .filter(|m| m["role"] == "assistant" && m.get("tool_calls").is_none())
                {
                    previous["tool_calls"] = Value::Array(calls);
                } else {
                    let mut turn = json!({"role": "assistant", "content": null});
                    turn["tool_calls"] = Value::Array(calls);
                    messages.push(turn);
                }
            }
            ResponsesInputItem::ToolOutput { call_id, output } => {
                let text = responses_content_text(output, "tool", &mut images)?;
                let mut turn = json!({"role": "tool"});
                turn["tool_call_id"] = Value::String(call_id);
                turn["content"] = Value::String(text);
                messages.push(turn);
            }
            ResponsesInputItem::CustomToolCall { .. }
            | ResponsesInputItem::CustomToolOutput { .. } => {
                return Err(ProtocolError::bad_request(
                    "custom tool history is not supported",
                ));
            }
            ResponsesInputItem::Reasoning { .. } => {
                return Err(ProtocolError::bad_request(
                    "reasoning history is not supported",
                ));
            }
        }
    }
    if messages.is_empty() {
        return Err(ProtocolError::bad_request(
            "input must contain at least one text message or function tool item",
        ));
    }
    if !system.is_empty() {
        let mut turn = json!({"role": "system"});
        turn["content"] = Value::String(system);
        messages.insert(0, turn);
    }
    let mut body = json!({"stream": request.stream});
    body["messages"] = Value::Array(messages);
    if original.get("tools").is_some_and(|tools| !tools.is_null()) {
        // Preserve every function member (including unknown keys, which
        // chat's admission rejects), not just the subset the prompt renders.
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                let mut function = tool.as_object().expect("validated function tool").clone();
                let kind = function.remove("type").expect("validated tool type");
                Value::Object(serde_json::Map::from_iter([
                    ("type".into(), kind),
                    ("function".into(), Value::Object(function)),
                ]))
            })
            .collect();
        body["tools"] = Value::Array(tools);
    }
    // Omission allows the legacy one-call grammar and the native parallel
    // default, as on chat. An explicit true/false or folded opt-out must
    // reach admission and the parser.
    if !request.parallel_tool_calls
        || original
            .get("parallel_tool_calls")
            .is_some_and(Value::is_boolean)
    {
        body["parallel_tool_calls"] = Value::Bool(request.parallel_tool_calls);
    }
    if let Some(limit) = request.max_output_tokens {
        body["max_tokens"] = serde_json::json!(limit);
    }
    if !images.is_empty() {
        body["images"] = serde_json::Value::Array(images);
    }
    // Sampling and stop controls live in the same JSON shape on this surface as
    // on chat completions. Copy only the controls chat_input already honors.
    for key in [
        "seed",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "stop",
        "thinking",
    ] {
        let Some(value) = original.get(key) else {
            continue;
        };
        // `seed: null` is a 400 on the OpenAI-shaped surfaces (the official
        // `integer()` does not filter null); every float control treats null
        // as absent. Keep the null so the chat gate can name it.
        if key != "seed" && value.is_null() {
            continue;
        }
        // JSON `1` is a valid number on the wire even though serde keeps it
        // as an integer; chat_input validates sampling controls as floats.
        body[key] = if matches!(
            key,
            "temperature"
                | "top_p"
                | "min_p"
                | "frequency_penalty"
                | "presence_penalty"
                | "repetition_penalty"
        ) {
            value
                .as_f64()
                .map(|number| serde_json::json!(number))
                .unwrap_or_else(|| value.clone())
        } else {
            value.clone()
        };
    }
    // Preserve omitted/null choices as absent in request shape records.
    if original
        .get("tool_choice")
        .is_some_and(|value| !value.is_null())
    {
        body["tool_choice"] = match &request.tool_choice {
            ResponsesToolChoice::Auto => json!("auto"),
            ResponsesToolChoice::None => json!("none"),
            ResponsesToolChoice::Required => json!("required"),
            ResponsesToolChoice::Function(name) => {
                json!({"type": "function", "function": {"name": name}})
            }
            ResponsesToolChoice::Custom(_) => {
                return Err(ProtocolError::bad_request(
                    "custom tool choices are not supported",
                ));
            }
            ResponsesToolChoice::AllowedTools { required, tools } => json!({
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": if *required { "required" } else { "auto" },
                    "tools": tools
                        .iter()
                        .map(|name| json!({"type": "function", "function": {"name": name}}))
                        .collect::<Vec<_>>(),
                }
            }),
        };
    }
    if let Err(message) = parse_cache_salt_json(original) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_prefix_requirement_json(original) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_priority_json(original) {
        return Err(ProtocolError::bad_request(message));
    }
    TestControls::carry(original, &mut body);
    carry_cache_salt(original, &mut body);
    carry_prefix_requirement(original, &mut body);
    carry_priority(original, &mut body);
    let plan = ResponsesPlan {
        id: new_responses_id(stamp),
        created_at: responses_now(stamp),
        metadata: request.metadata,
        tools: (!request.tools.is_empty()).then(|| request.tools.into()),
        parallel_tool_calls: request.parallel_tool_calls,
        tool_choice: request.tool_choice,
    };
    Ok((body, plan))
}

pub(crate) fn new_responses_id(stamp: &RequestStamp) -> String {
    stamp.id("resp")
}

pub(crate) fn responses_now(stamp: &RequestStamp) -> u64 {
    stamp.created()
}

/// Parse and validate a Responses request, then tokenize it through the same
/// template path as chat. Every error returned here can still be answered with a
/// status line, because no SSE header has been committed.
#[cfg(test)]
pub(crate) fn responses_input(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ChatInput, ResponsesPlan), ProtocolError> {
    responses_input_with(serving, tokenizer, body, stamp)
}

fn parse_responses_content_direct(
    value: &serde_json::Value,
    role: &str,
    images: &mut Vec<serde_json::Value>,
) -> Option<String> {
    use serde_json::Value;
    if value.is_null() {
        return Some(String::new());
    }
    if let Some(text) = value.as_str() {
        return Some(text.to_string());
    }
    let parts = value.as_array()?;
    let mut text = String::new();
    for part in parts {
        let obj = part.as_object()?;
        let mut kind: Option<&str> = None;
        let mut part_text: Option<&str> = None;
        let mut part_image: Option<&Value> = None;
        for (k, v) in obj {
            match k.as_str() {
                "type" => kind = v.as_str(),
                "text" => part_text = v.as_str(),
                "image_url" => part_image = Some(v),
                _ => {}
            }
        }
        match kind? {
            "text" | "input_text" | "output_text" => {
                let s = part_text?;
                if text.is_empty() {
                    text = s.to_string();
                } else {
                    text.push_str(s);
                }
            }
            "image_url" => {
                let url = part_image?.get("url")?.as_str()?;
                if role != "user" || url.starts_with("http://") || url.starts_with("https://") {
                    return None;
                }
                text.push_str(&ember_core::chat::image_placeholder(images.len()));
                images.push(Value::String(url.to_string()));
            }
            "input_image" => {
                let url = part_image?.as_str()?;
                if role != "user" || url.starts_with("http://") || url.starts_with("https://") {
                    return None;
                }
                text.push_str(&ember_core::chat::image_placeholder(images.len()));
                images.push(Value::String(url.to_string()));
            }
            _ => return None,
        }
    }
    Some(text)
}

pub(crate) fn responses_chat_tool_from_flat(tool: &serde_json::Value) -> serde_json::Value {
    use serde_json::{Map, Value};
    let mut function = tool.as_object().expect("validated function tool").clone();
    let kind = function.remove("type").expect("validated tool type");
    let mut entry = Map::with_capacity(2);
    entry.insert("type".into(), kind);
    entry.insert("function".into(), Value::Object(function));
    Value::Object(entry)
}

/// Single-pass fused parser + chat-body builder for `/v1/responses`.
///
/// Scans top-level keys once, converts `input` straight into chat `messages`
/// without allocating intermediate `ResponsesInputItem`/`ResponsesContent`
/// trees or shifting `messages` for leading system text, and reuses validated
/// flat tool menus through [`protocols::lookup_or_validate_responses_tools`].
/// Any cold/unsupported control or validation error bails to the exact 4-step
/// reference pipeline so refusal precedence is mathematically preserved.
#[cfg(test)]
pub(crate) fn responses_parse_and_build_chat(
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ResponsesPlan), ProtocolError> {
    if let Some(fast) = try_responses_parse_and_build_chat(body, stamp) {
        return Ok(fast);
    }
    responses_parse_and_build_chat_slow(body, stamp)
}

fn responses_parse_and_build_chat_slow(
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ResponsesPlan), ProtocolError> {
    responses_body_control_errors(body)?;
    let request = protocols::parse_responses(body)?;
    responses_serving_errors(&request)?;
    responses_chat_body(request, body, stamp)
}

const RESPONSES_SAMPLING_KEYS: [&str; 10] = [
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "stop",
    "thinking",
];

/// Validated top-level `/v1/responses` controls shared between full-DOM
/// [`try_responses_parse_and_build_chat`] and the zero-DOM raw-byte prefix
/// cache so both paths enforce identical control semantics.
pub(super) struct ResponsesFastControls<'a> {
    pub(super) instructions: &'a str,
    pub(super) raw_input: Option<&'a serde_json::Value>,
    pub(super) max_output_tokens: Option<u64>,
    pub(super) stream: bool,
    pub(super) raw_metadata: Option<&'a serde_json::Value>,
    pub(super) raw_tool_choice: Option<&'a serde_json::Value>,
    pub(super) tool_choice: ResponsesToolChoice,
    pub(super) raw_parallel_tool_calls: Option<&'a serde_json::Value>,
    pub(super) parallel_tool_calls: bool,
    pub(super) raw_tools: Option<&'a serde_json::Value>,
    pub(super) raw_ember_test: Option<&'a serde_json::Value>,
    pub(super) raw_cache_salt: Option<&'a serde_json::Value>,
    pub(super) raw_require_exact_prefix: Option<&'a serde_json::Value>,
    pub(super) raw_min_cached_tokens: Option<&'a serde_json::Value>,
    pub(super) raw_priority: Option<&'a serde_json::Value>,
    pub(super) sampling: [Option<&'a serde_json::Value>; 10],
}

/// Validate all top-level `/v1/responses` controls in a single scan without
/// inspecting `input` items or `tools` entries. Any unsupported control,
/// `text.format != "text"`, `tool_choice: Custom`, or invalid scalar returns
/// `None` so callers fail closed to the exact slow path.
pub(super) fn parse_responses_fast_controls(
    body: &serde_json::Value,
) -> Option<ResponsesFastControls<'_>> {
    use serde_json::Value;

    let object = body.as_object()?;
    let mut raw_instructions: Option<&Value> = None;
    let mut raw_input: Option<&Value> = None;
    let mut raw_max_output_tokens: Option<&Value> = None;
    let mut raw_stream: Option<&Value> = None;
    let mut raw_metadata: Option<&Value> = None;
    let mut raw_tool_choice: Option<&Value> = None;
    let mut raw_parallel_tool_calls: Option<&Value> = None;
    let mut raw_tools: Option<&Value> = None;
    let mut raw_text: Option<&Value> = None;
    let mut raw_ember_test: Option<&Value> = None;
    let mut raw_cache_salt: Option<&Value> = None;
    let mut raw_require_exact_prefix: Option<&Value> = None;
    let mut raw_min_cached_tokens: Option<&Value> = None;
    let mut raw_priority: Option<&Value> = None;
    let mut sampling: [Option<&Value>; 10] = [None; 10];

    for (k, v) in object {
        match k.as_str() {
            "instructions" => raw_instructions = Some(v),
            "input" => raw_input = Some(v),
            "max_output_tokens" => raw_max_output_tokens = Some(v),
            "stream" => raw_stream = Some(v),
            "metadata" => raw_metadata = Some(v),
            "tool_choice" => raw_tool_choice = Some(v),
            "parallel_tool_calls" => raw_parallel_tool_calls = Some(v),
            "tools" => raw_tools = Some(v),
            "text" => raw_text = Some(v),
            "seed" => sampling[0] = Some(v),
            "temperature" => sampling[1] = Some(v),
            "top_p" => sampling[2] = Some(v),
            "top_k" => sampling[3] = Some(v),
            "min_p" => sampling[4] = Some(v),
            "frequency_penalty" => sampling[5] = Some(v),
            "presence_penalty" => sampling[6] = Some(v),
            "repetition_penalty" => sampling[7] = Some(v),
            "stop" => sampling[8] = Some(v),
            "thinking" => sampling[9] = Some(v),
            "ember_test" => raw_ember_test = Some(v),
            "cache_salt" => {
                if !v.is_null() && !v.is_string() {
                    return None;
                }
                raw_cache_salt = Some(v);
            }
            "require_exact_prefix" => {
                if !v.is_null() && !v.is_boolean() {
                    return None;
                }
                raw_require_exact_prefix = Some(v);
            }
            "min_cached_tokens" => {
                if !v.is_null() && v.as_u64().is_none() {
                    return None;
                }
                raw_min_cached_tokens = Some(v);
            }
            "priority" => {
                if !v.is_null() {
                    let s = v.as_str()?;
                    if qos::parse_priority_str(s).is_err() {
                        return None;
                    }
                }
                raw_priority = Some(v);
            }
            "prompt"
            | "max_tokens"
            | "max_completion_tokens"
            | "stop_token_ids"
            | "stop_token_sequences"
            | "return_token_ids"
            | "response_format"
            | "prompt_cache_key"
            | "stream_options"
            | "reasoning"
            | "logprobs"
            | "prompt_logprobs"
            | "top_logprobs"
            | "context_management" => {
                if !v.is_null() {
                    return None;
                }
            }
            "ignore_eos"
            | "continue_final_message"
            | "return_tokens_as_token_ids"
            | "logit_bias"
            | "guided_json"
            | "previous_response_id"
            | "conversation"
            | "background"
            | "store"
            | "audio"
            | "mcp_servers"
            | "container"
            | "prediction"
            | "max_tool_calls" => {
                if !v.is_null() && *v != Value::Bool(false) {
                    return None;
                }
            }
            "truncation" => {
                if !v.is_null() && v.as_str() != Some("disabled") {
                    return None;
                }
            }
            "service_tier" => {
                if !v.is_null() && !matches!(v.as_str(), Some("auto" | "default")) {
                    return None;
                }
            }
            "include" | "logprob_token_ids" => {
                if !v.is_null() && !matches!(v, Value::Array(arr) if arr.is_empty()) {
                    return None;
                }
            }
            "n" | "best_of" => {
                if !v.is_null() && v.as_u64() != Some(1) {
                    return None;
                }
            }
            _ => {}
        }
    }

    if let Some(text_val) = raw_text.filter(|v| !v.is_null()) {
        let text_obj = text_val.as_object()?;
        if text_obj.get("verbosity").is_some_and(|v| !v.is_null()) {
            return None;
        }
        if let Some(fmt) = text_obj.get("format").filter(|v| !v.is_null()) {
            if fmt.get("type").and_then(Value::as_str) != Some("text") {
                return None;
            }
        }
    }

    let instructions = match raw_instructions.filter(|v| !v.is_null()) {
        None => "",
        Some(v) => v.as_str()?,
    };
    let max_output_tokens = match raw_max_output_tokens.filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let limit = v.as_u64()?;
            if limit == 0 || limit > i32::MAX as u64 {
                return None;
            }
            Some(limit)
        }
    };
    let stream = match raw_stream {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        _ => return None,
    };
    let tool_choice = protocols::parse_responses_tool_choice_fast(raw_tool_choice).ok()?;
    if matches!(tool_choice, ResponsesToolChoice::Custom(_)) {
        return None;
    }
    let ptc = match raw_parallel_tool_calls {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        _ => return None,
    };
    let disable_parallel = protocols::disable_parallel_tool_use_fast(raw_tool_choice).ok()?;
    let parallel_tool_calls = ptc && !disable_parallel;

    Some(ResponsesFastControls {
        instructions,
        raw_input,
        max_output_tokens,
        stream,
        raw_metadata,
        raw_tool_choice,
        tool_choice,
        raw_parallel_tool_calls,
        parallel_tool_calls,
        raw_tools,
        raw_ember_test,
        raw_cache_salt,
        raw_require_exact_prefix,
        raw_min_cached_tokens,
        raw_priority,
        sampling,
    })
}

/// Translate a slice of Responses `input` items directly into canonical chat
/// `messages`.
///
/// When `is_suffix` is true, `items` is an appended tail after an already
/// admitted non-empty prefix: any `system`/`developer` role fails closed, and
/// any `function_call` encountered while `messages` is still empty fails closed
/// when `prefix_absorbs_fc` is true (because the full path would coalesce or
/// attach it onto the prefix's last message).
pub(super) fn translate_responses_input_items(
    items: &[serde_json::Value],
    system: &mut String,
    messages: &mut Vec<serde_json::Value>,
    images: &mut Vec<serde_json::Value>,
    non_system_count: &mut usize,
    prefix_absorbs_fc: bool,
    is_suffix: bool,
) -> Option<()> {
    use serde_json::{Map, Value};

    let flush_system = |system: &mut String, messages: &mut Vec<Value>| {
        if !system.is_empty() {
            let mut turn = Map::with_capacity(2);
            turn.insert("role".into(), Value::String("system".into()));
            turn.insert("content".into(), Value::String(std::mem::take(system)));
            messages.push(Value::Object(turn));
        }
    };

    let mut idx = 0usize;
    while idx < items.len() {
        let obj = items[idx].as_object()?;
        let mut kind: Option<&Value> = None;
        let mut has_namespace = false;
        let mut has_chat_tool_key = false;
        let mut role: Option<&str> = None;
        let mut content: Option<&Value> = None;
        let mut call_id: Option<&str> = None;
        let mut name: Option<&str> = None;
        let mut arguments: Option<&Value> = None;
        let mut output: Option<&Value> = None;

        for (ik, iv) in obj {
            match ik.as_str() {
                "type" => kind = Some(iv),
                "namespace" if !iv.is_null() => has_namespace = true,
                "tool_calls" | "function_call" | "tool_call_id" if !iv.is_null() => {
                    has_chat_tool_key = true;
                }
                "role" => role = iv.as_str(),
                "content" => content = Some(iv),
                "call_id" => call_id = iv.as_str(),
                "name" => name = iv.as_str(),
                "arguments" => arguments = Some(iv),
                "output" => output = Some(iv),
                _ => {}
            }
        }

        let kind_str = match kind {
            None => "message",
            Some(v) => v.as_str()?,
        };
        if has_namespace {
            return None;
        }
        match kind_str {
            "message" => {
                if has_chat_tool_key {
                    return None;
                }
                let role = role?;
                if !matches!(role, "system" | "developer" | "user" | "assistant") {
                    return None;
                }
                if is_suffix && matches!(role, "system" | "developer") {
                    return None;
                }
                let text =
                    parse_responses_content_direct(content.unwrap_or(&Value::Null), role, images)?;
                if !text.is_empty() {
                    if matches!(role, "system" | "developer") {
                        if *non_system_count > 0 {
                            return None;
                        }
                        if system.is_empty() {
                            *system = text;
                        } else {
                            system.push_str("\n\n");
                            system.push_str(&text);
                        }
                    } else {
                        if *non_system_count == 0 {
                            flush_system(system, messages);
                        }
                        let mut turn = Map::with_capacity(2);
                        turn.insert("role".into(), Value::String(role.to_string()));
                        turn.insert("content".into(), Value::String(text));
                        messages.push(Value::Object(turn));
                        *non_system_count += 1;
                    }
                }
                idx += 1;
            }
            "function_call" => {
                if is_suffix && prefix_absorbs_fc && messages.is_empty() {
                    return None;
                }
                let mut calls = Vec::new();
                let push_call = |calls: &mut Vec<Value>,
                                 cid: Option<&str>,
                                 cname: Option<&str>,
                                 cargs: Option<&Value>|
                 -> Option<()> {
                    let cid = cid.filter(|s| !s.is_empty())?;
                    let cname = cname.filter(|s| !s.is_empty())?;
                    let parsed_args =
                        protocols::parse_tool_arguments_fast(cargs.unwrap_or(&Value::Null)).ok()?;
                    let mut func = Map::with_capacity(2);
                    func.insert("name".into(), Value::String(cname.to_string()));
                    func.insert("arguments".into(), parsed_args);
                    let mut call = Map::with_capacity(3);
                    call.insert("type".into(), Value::String("function".into()));
                    call.insert("id".into(), Value::String(cid.to_string()));
                    call.insert("function".into(), Value::Object(func));
                    calls.push(Value::Object(call));
                    Some(())
                };
                push_call(&mut calls, call_id, name, arguments)?;
                idx += 1;
                while idx < items.len() {
                    let next_obj = items[idx].as_object()?;
                    let mut next_kind: Option<&Value> = None;
                    let mut next_ns = false;
                    let mut next_cid: Option<&str> = None;
                    let mut next_name: Option<&str> = None;
                    let mut next_args: Option<&Value> = None;
                    for (ik, iv) in next_obj {
                        match ik.as_str() {
                            "type" => next_kind = Some(iv),
                            "namespace" if !iv.is_null() => next_ns = true,
                            "call_id" => next_cid = iv.as_str(),
                            "name" => next_name = iv.as_str(),
                            "arguments" => next_args = Some(iv),
                            _ => {}
                        }
                    }
                    let is_fc = match next_kind {
                        None => false,
                        Some(v) => v.as_str()? == "function_call",
                    };
                    if !is_fc {
                        break;
                    }
                    if next_ns {
                        return None;
                    }
                    push_call(&mut calls, next_cid, next_name, next_args)?;
                    idx += 1;
                }
                if let Some(previous) = messages
                    .last_mut()
                    .filter(|m| m["role"] == "assistant" && m.get("tool_calls").is_none())
                {
                    previous["tool_calls"] = Value::Array(calls);
                } else {
                    if *non_system_count == 0 {
                        flush_system(system, messages);
                    }
                    let mut turn = Map::with_capacity(3);
                    turn.insert("role".into(), Value::String("assistant".into()));
                    turn.insert("content".into(), Value::Null);
                    turn.insert("tool_calls".into(), Value::Array(calls));
                    messages.push(Value::Object(turn));
                    *non_system_count += 1;
                }
            }
            "function_call_output" => {
                let out_val = output.filter(|v| !v.is_null())?;
                let cid = call_id.filter(|s| !s.is_empty())?;
                let text = parse_responses_content_direct(out_val, "tool", images)?;
                if *non_system_count == 0 {
                    flush_system(system, messages);
                }
                let mut turn = Map::with_capacity(3);
                turn.insert("role".into(), Value::String("tool".into()));
                turn.insert("tool_call_id".into(), Value::String(cid.to_string()));
                turn.insert("content".into(), Value::String(text));
                messages.push(Value::Object(turn));
                *non_system_count += 1;
                idx += 1;
            }
            _ => return None,
        }
    }
    Some(())
}

/// Assemble the canonical chat body and [`ResponsesPlan`] from already
/// validated [`ResponsesFastControls`], messages, images, and cached tools.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_responses_chat_and_plan(
    controls: &ResponsesFastControls<'_>,
    messages: Vec<serde_json::Value>,
    images: Vec<serde_json::Value>,
    cached_tools: Option<Arc<protocols::CachedResponsesTools>>,
    raw_tools_present: bool,
    elide_chat_tools: bool,
    chat_tools_override: Option<&[serde_json::Value]>,
    stamp: &RequestStamp,
) -> Option<(serde_json::Value, ResponsesPlan)> {
    use serde_json::{Map, Number, Value};

    let mut chat = Map::with_capacity(14);
    chat.insert("stream".into(), Value::Bool(controls.stream));
    chat.insert("messages".into(), Value::Array(messages));
    if raw_tools_present && !elide_chat_tools {
        let chat_tools = if let Some(prebuilt) = chat_tools_override {
            prebuilt.to_vec()
        } else {
            match cached_tools.as_ref() {
                Some(cached) => cached
                    .echo_tools
                    .iter()
                    .map(responses_chat_tool_from_flat)
                    .collect(),
                None => Vec::new(),
            }
        };
        chat.insert("tools".into(), Value::Array(chat_tools));
    }
    if !controls.parallel_tool_calls
        || controls
            .raw_parallel_tool_calls
            .is_some_and(Value::is_boolean)
    {
        chat.insert(
            "parallel_tool_calls".into(),
            Value::Bool(controls.parallel_tool_calls),
        );
    }
    if let Some(limit) = controls.max_output_tokens {
        chat.insert("max_tokens".into(), Value::Number(limit.into()));
    }
    if !images.is_empty() {
        chat.insert("images".into(), Value::Array(images));
    }
    for (i, key) in RESPONSES_SAMPLING_KEYS.iter().enumerate() {
        let Some(value) = controls.sampling[i] else {
            continue;
        };
        if i != 0 && value.is_null() {
            continue;
        }
        let mapped = if matches!(i, 1 | 2 | 4 | 5 | 6 | 7) {
            value
                .as_f64()
                .and_then(Number::from_f64)
                .map(Value::Number)
                .unwrap_or_else(|| value.clone())
        } else {
            value.clone()
        };
        chat.insert((*key).into(), mapped);
    }
    if controls.raw_tool_choice.is_some_and(|v| !v.is_null()) {
        let choice_val = match &controls.tool_choice {
            ResponsesToolChoice::Auto => Value::String("auto".into()),
            ResponsesToolChoice::None => Value::String("none".into()),
            ResponsesToolChoice::Required => Value::String("required".into()),
            ResponsesToolChoice::Function(name) => {
                let mut fn_obj = Map::with_capacity(1);
                fn_obj.insert("name".into(), Value::String(name.clone()));
                let mut outer = Map::with_capacity(2);
                outer.insert("type".into(), Value::String("function".into()));
                outer.insert("function".into(), Value::Object(fn_obj));
                Value::Object(outer)
            }
            ResponsesToolChoice::Custom(_) => return None,
            ResponsesToolChoice::AllowedTools { required, tools } => {
                let items: Vec<Value> = tools
                    .iter()
                    .map(|name| {
                        let mut fn_obj = Map::with_capacity(1);
                        fn_obj.insert("name".into(), Value::String(name.clone()));
                        let mut item = Map::with_capacity(2);
                        item.insert("type".into(), Value::String("function".into()));
                        item.insert("function".into(), Value::Object(fn_obj));
                        Value::Object(item)
                    })
                    .collect();
                let mut inner = Map::with_capacity(2);
                inner.insert(
                    "mode".into(),
                    Value::String(if *required { "required" } else { "auto" }.into()),
                );
                inner.insert("tools".into(), Value::Array(items));
                let mut outer = Map::with_capacity(2);
                outer.insert("type".into(), Value::String("allowed_tools".into()));
                outer.insert("allowed_tools".into(), Value::Object(inner));
                Value::Object(outer)
            }
        };
        chat.insert("tool_choice".into(), choice_val);
    }
    if let Some(ember_test) = controls.raw_ember_test {
        chat.insert("ember_test".into(), ember_test.clone());
    }
    if let Some(cache_salt) = controls.raw_cache_salt.filter(|v| !v.is_null()) {
        chat.insert(CACHE_SALT_FIELD.into(), cache_salt.clone());
    }
    if let Some(val) = controls.raw_require_exact_prefix.filter(|v| !v.is_null()) {
        chat.insert(REQUIRE_EXACT_PREFIX_FIELD.into(), val.clone());
    }
    if let Some(val) = controls.raw_min_cached_tokens.filter(|v| !v.is_null()) {
        chat.insert(MIN_CACHED_TOKENS_FIELD.into(), val.clone());
    }
    if let Some(val) = controls.raw_priority.filter(|v| !v.is_null()) {
        chat.insert(qos::PRIORITY_FIELD.into(), val.clone());
    }

    let plan = ResponsesPlan {
        id: new_responses_id(stamp),
        created_at: responses_now(stamp),
        metadata: controls
            .raw_metadata
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new())),
        tools: cached_tools.map(|c| Arc::clone(&c.echo_tools)),
        parallel_tool_calls: controls.parallel_tool_calls,
        tool_choice: controls.tool_choice.clone(),
    };
    Some((Value::Object(chat), plan))
}

fn try_responses_parse_and_build_chat_with_tools(
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Option<(
    serde_json::Value,
    ResponsesPlan,
    Option<Arc<protocols::CachedResponsesTools>>,
)> {
    use serde_json::{Map, Value};

    let controls = parse_responses_fast_controls(body)?;
    let raw_tools_present = controls.raw_tools.is_some_and(|v| !v.is_null());
    let cached_tools = if raw_tools_present {
        let entries = controls.raw_tools?.as_array()?;
        if entries.is_empty() {
            protocols::validate_cached_tool_choice(&controls.tool_choice, None).ok()?;
            None
        } else {
            let cached = protocols::lookup_or_validate_responses_tools(entries).ok()?;
            if !cached.all_functions {
                return None;
            }
            protocols::validate_cached_tool_choice(&controls.tool_choice, Some(&cached)).ok()?;
            Some(cached)
        }
    } else {
        protocols::validate_cached_tool_choice(&controls.tool_choice, None).ok()?;
        None
    };

    let input_val = controls.raw_input.filter(|v| !v.is_null())?;
    let mut system = controls.instructions.to_string();
    let mut images: Vec<Value> = Vec::new();
    let mut messages: Vec<Value>;
    let mut non_system_count = 0usize;

    if let Some(text) = input_val.as_str() {
        messages = Vec::with_capacity(2);
        if !text.is_empty() {
            if !system.is_empty() {
                let mut turn = Map::with_capacity(2);
                turn.insert("role".into(), Value::String("system".into()));
                turn.insert("content".into(), Value::String(std::mem::take(&mut system)));
                messages.push(Value::Object(turn));
            }
            let mut turn = Map::with_capacity(2);
            turn.insert("role".into(), Value::String("user".into()));
            turn.insert("content".into(), Value::String(text.to_string()));
            messages.push(Value::Object(turn));
            non_system_count = 1;
        }
    } else {
        let items = input_val.as_array()?;
        messages = Vec::with_capacity(items.len() + usize::from(!system.is_empty()));
        translate_responses_input_items(
            items,
            &mut system,
            &mut messages,
            &mut images,
            &mut non_system_count,
            false,
            false,
        )?;
    }

    if non_system_count == 0 {
        return None;
    }

    let (chat, plan) = build_responses_chat_and_plan(
        &controls,
        messages,
        images,
        cached_tools.clone(),
        raw_tools_present,
        false,
        None,
        stamp,
    )?;
    Some((chat, plan, cached_tools))
}

#[cfg(test)]
fn try_responses_parse_and_build_chat(
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Option<(serde_json::Value, ResponsesPlan)> {
    try_responses_parse_and_build_chat_with_tools(body, stamp).map(|(chat, plan, _)| (chat, plan))
}

/// Map a `chat_input_with_raw` error on `/v1/responses` into the exact
/// [`ProtocolError`] shape returned by [`responses_input_with`].
pub(super) fn map_responses_chat_error(error: anyhow::Error) -> ProtocolError {
    if let Some(refusal) = error.downcast_ref::<crate::grammar_serve::GrammarRefusal>() {
        return ProtocolError::bad_request_code(refusal.code(), refusal.message());
    }
    protocol_input_refusal(&error)
        .unwrap_or_else(|| ProtocolError::bad_request(safe_request_message(&error)))
}

/// Result of [`responses_input_with_raw`] carrying the optional cache record
/// hints produced on a cold fast-path admission.
pub(crate) struct ResponsesInputWithRaw {
    pub(crate) chat: serde_json::Value,
    pub(crate) input: ChatInput,
    pub(crate) plan: ResponsesPlan,
    pub(crate) hint: Option<super::raw_body_cache::RawRecordHint>,
    pub(crate) cached_tools: Option<Arc<protocols::CachedResponsesTools>>,
    pub(crate) fast_ok: bool,
}

pub(crate) fn responses_input_with_raw<C: super::dp_ep_prep::ChatInputContext>(
    ctx: &C,
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    stamp: &RequestStamp,
    record_raw_hint: bool,
) -> Result<ResponsesInputWithRaw, ProtocolError> {
    let (chat, plan, cached_tools, fast_ok) = if let Some((chat, plan, tools)) =
        try_responses_parse_and_build_chat_with_tools(body, stamp)
    {
        (chat, plan, tools, true)
    } else {
        let (chat, plan) = responses_parse_and_build_chat_slow(body, stamp)?;
        (chat, plan, None, false)
    };
    let (input, hint) = match chat_input_with_raw(
        ctx,
        tokenizer,
        &chat,
        "/v1/responses",
        None,
        record_raw_hint && fast_ok,
    )
    .map_err(map_responses_chat_error)?
    {
        super::raw_body_cache::ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
        super::raw_body_cache::ChatInputRawOutcome::Fallback => {
            unreachable!("full responses path never returns Fallback")
        }
    };
    Ok(ResponsesInputWithRaw {
        chat,
        input,
        plan,
        hint,
        cached_tools,
        fast_ok,
    })
}

#[cfg(test)]
pub(crate) fn responses_input_with<C: super::dp_ep_prep::ChatInputContext>(
    ctx: &C,
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ChatInput, ResponsesPlan), ProtocolError> {
    let (chat, plan) = responses_parse_and_build_chat(body, stamp)?;
    let input = chat_input_with(ctx, tokenizer, &chat, "/v1/responses")
        .map_err(map_responses_chat_error)?;
    // The canonical chat body leaves with the input: a batch lane reads its
    // `stop` list from the same document its prompt was rendered through.
    Ok((chat, input, plan))
}

/// The close markers that live in the visible text. Gemma's channel markers are
/// special tokens instead; `split_answer` handles those from the ids. The
/// reasoning boundary is [`ember_core::reasoning::reasoning_close`]; this list
/// remains the *stripping* set for the thinking-disabled projection, where
/// every control marker is removed wherever it stands (`text_markers_removed`,
/// `MarkerStripper`).
pub(crate) const RESPONSES_TEXT_MARKERS: [&str; 2] = ["</think>", "<｜end▁of▁thinking｜>"];

/// The earliest complete close marker in `text`, as `(byte index, length)`.
/// Choosing by position, not by array order, keeps the projection a function of
/// the prefix: whichever marker completes first is the one that closed.
///
/// This is the spelling used by the marker *stripper* (thinking off) and by the
/// hold-back prefix search. The reasoning boundary uses the shared
/// [`ember_core::reasoning::reasoning_close`], which also rejects an exact
/// single-backtick citation and, when ids are available, a marker spelled by
/// ordinary tokens.
pub(crate) fn earliest_text_marker(text: &str) -> Option<(usize, usize)> {
    RESPONSES_TEXT_MARKERS
        .iter()
        .filter_map(|marker| text.find(marker).map(|at| (at, marker.len())))
        .min_by_key(|(at, _)| *at)
}

/// The text after a close marker, with the newlines `split_reasoning` trims.
pub(crate) fn answer_after_marker(visible: &str, at: usize, len: usize) -> String {
    visible[at + len..].trim_start_matches('\n').to_string()
}

/// The id index of a `<channel|>` that follows a `<|channel>`, if any.
pub(crate) fn channel_close_index(tokenizer: &ember_core::Tokenizer, ids: &[u32]) -> Option<usize> {
    let open = tokenizer.special_id("<|channel>")?;
    let close = tokenizer.special_id("<channel|>")?;
    let open_at = ids.iter().position(|id| *id == open)?;
    ids[open_at + 1..]
        .iter()
        .position(|id| *id == close)
        .map(|k| open_at + 1 + k)
}

/// Remove every complete text close marker, and the newlines after each, from
/// the visible text. This is the thinking-disabled projection: bytes that were
/// published before a marker arrived stay published, and a marker that arrives
/// later removes only itself.
pub(crate) fn text_markers_removed(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((at, len)) = earliest_text_marker(rest) {
        out.push_str(&rest[..at]);
        rest = rest[at + len..].trim_start_matches('\n');
    }
    out.push_str(rest);
    out
}

/// Compute the visible reasoning close for `visible` against `ids`, skipping
/// `added_close_offsets` when no close marker appears in `visible` and only
/// decoding token byte lengths up to the last added close token in `ids`.
fn responses_text_close(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
) -> Option<ember_core::reasoning::ReasoningClose> {
    earliest_text_marker(visible)?;
    let mut close_ids = [0u32; 4];
    let mut close_len = 0usize;
    for added in tokenizer.added_tokens() {
        if !added.special && ember_core::reasoning::is_close_marker(&added.content) {
            if close_len < close_ids.len() {
                close_ids[close_len] = added.id;
                close_len += 1;
            } else {
                let offsets = ember_core::reasoning::added_close_offsets(tokenizer, ids);
                return ember_core::reasoning::reasoning_close_with_tokens(
                    visible,
                    offsets.as_deref(),
                );
            }
        }
    }
    if close_len == 0 {
        return ember_core::reasoning::reasoning_close_with_tokens(visible, None);
    }
    let active = &close_ids[..close_len];
    let last_close = ids.iter().rposition(|id| active.contains(id));
    let tail_start = last_close.map_or(0, |pos| pos + 1);
    let tail_valid = ids[tail_start..]
        .iter()
        .all(|&id| tokenizer.token(id).is_some() || tokenizer.is_special(id));
    if !tail_valid {
        return ember_core::reasoning::reasoning_close_with_tokens(visible, None);
    }
    match last_close {
        None => ember_core::reasoning::reasoning_close_with_tokens(visible, Some(&[])),
        Some(pos) => {
            let offsets = ember_core::reasoning::added_close_offsets(tokenizer, &ids[..=pos]);
            ember_core::reasoning::reasoning_close_with_tokens(visible, offsets.as_deref())
        }
    }
}

/// Whether any close event has arrived: a text marker, or a `<channel|>` paired
/// with a preceding `<|channel>`.
#[cfg(test)]
pub(crate) fn responses_close_seen(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
) -> bool {
    responses_text_close(tokenizer, ids, visible).is_some()
        || channel_close_index(tokenizer, ids).is_some()
}

/// The Responses answer for a token sequence, shared by the buffered reply and
/// the SSE deltas. It is a pure function of the token prefix and every later
/// answer extends the earlier one, so the concatenated deltas and the terminal
/// text are the same bytes in every token order.
///
/// When thinking was expected, the earliest close event starts the answer: the
/// first text marker by byte position, or the channel close. Once either has
/// closed, a later marker form is ordinary answer text - it cannot re-partition
/// reasoning bytes that were already released. Without any close event the
/// visible text is answer content (an opened channel without its close is all
/// reasoning, so its answer is empty), matching `split_reasoning` and
/// `split_answer`.
///
/// When thinking was not expected, visible text is answer content from the
/// first token: every complete text marker is removed where it stands (control
/// tokens, never content) and the already-published prefix stays. Gemma 4's
/// `<|channel>`/`<channel|>` pair is removed by `decode_visible`, so the
/// channel content stays in the answer, exactly as the stream published it.
pub(crate) fn responses_answer_text(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    reasoning_expected: bool,
) -> Result<String> {
    let visible = tokenizer.decode_visible(ids)?;
    responses_answer_from_visible(tokenizer, ids, &visible, reasoning_expected)
}

fn responses_answer_and_close_from_visible(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
    reasoning_expected: bool,
    hold_before_close: bool,
) -> Result<(String, bool)> {
    if !reasoning_expected {
        return Ok((text_markers_removed(visible), true));
    }
    let channel_open = tokenizer.special_id("<|channel>");
    if let Some(open) = channel_open {
        if let Some(open_at) = ids.iter().position(|id| *id == open) {
            if let Some(close_rel) = tokenizer
                .special_id("<channel|>")
                .and_then(|close| ids[open_at + 1..].iter().position(|id| *id == close))
            {
                let close_at = open_at + 1 + close_rel;
                // A text marker that completed before the channel close is the earlier
                // event; otherwise the channel close is, and later markers are text.
                if earliest_text_marker(visible).is_some() {
                    let before = tokenizer.decode_visible(&ids[..close_at])?;
                    if let Some(close) = responses_text_close(tokenizer, &ids[..close_at], &before)
                    {
                        return Ok((answer_after_marker(visible, close.at, close.len), true));
                    }
                }
                return Ok((tokenizer.decode_visible(&ids[close_at + 1..])?, true));
            }
            if let Some(close) = responses_text_close(tokenizer, ids, visible) {
                return Ok((answer_after_marker(visible, close.at, close.len), true));
            }
            return Ok((String::new(), false));
        }
    }
    if let Some(close) = responses_text_close(tokenizer, ids, visible) {
        return Ok((answer_after_marker(visible, close.at, close.len), true));
    }
    if hold_before_close {
        return Ok((String::new(), false));
    }
    Ok((visible.to_string(), false))
}

pub(crate) fn responses_answer_from_visible(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
    reasoning_expected: bool,
) -> Result<String> {
    let (answer, _) = responses_answer_and_close_from_visible(
        tokenizer,
        ids,
        visible,
        reasoning_expected,
        false,
    )?;
    Ok(answer)
}

const fn max_str_len(items: &[&str]) -> usize {
    let mut max = 0usize;
    let mut i = 0usize;
    while i < items.len() {
        let len = items[i].len();
        if len > max {
            max = len;
        }
        i += 1;
    }
    max
}

const MAX_RESPONSES_MARKER_LEN: usize = max_str_len(&RESPONSES_TEXT_MARKERS);

/// The start of a suffix that could still become a text close marker. Those
/// bytes are withheld until the marker completes (or the stream finalises), so
/// half a marker never appears in a delta that the buffered answer cannot
/// reproduce.
pub(crate) fn held_marker_prefix(text: &str) -> Option<usize> {
    if MAX_RESPONSES_MARKER_LEN <= 1 || text.is_empty() {
        return None;
    }
    debug_assert!(RESPONSES_TEXT_MARKERS
        .iter()
        .all(|m| m.as_bytes().first() == Some(&b'<')));
    let bytes = text.as_bytes();
    let start = bytes.len().saturating_sub(MAX_RESPONSES_MARKER_LEN - 1);
    let tail = &bytes[start..];
    // Every marker begins with ASCII `<` (`0x3c`), which is always a valid
    // UTF-8 char boundary, so scanning only `<` positions skips char-boundary
    // checks and `starts_with` comparisons on non-matching prose suffixes.
    for (rel, &b) in tail.iter().enumerate() {
        if b != b'<' {
            continue;
        }
        let suffix = &tail[rel..];
        if RESPONSES_TEXT_MARKERS
            .iter()
            .any(|marker| suffix.len() < marker.len() && marker.as_bytes().starts_with(suffix))
        {
            return Some(start + rel);
        }
    }
    None
}

/// Whole-prefix oracle for the incremental native scanner and publication tests.
#[cfg(test)]
pub(crate) fn held_native_preamble(text: &str) -> usize {
    RESPONSES_TEXT_MARKERS
        .iter()
        .chain(&NATIVE_TOOL_MARKERS)
        .flat_map(|&marker| (1..marker.len()).filter_map(move |end| marker.get(..end)))
        .filter(|prefix| text.ends_with(prefix))
        .map(str::len)
        .max()
        .unwrap_or(0)
}

/// The answer text and whether the output budget ended it. Mirrors `chat_reply`:
/// a stop id or a client stop string completes the response; running out of
/// tokens is `incomplete` with `max_output_tokens`.
pub(crate) fn responses_answer(
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    out: &[u32],
    stopped_by_id: bool,
    reasoning_expected: bool,
) -> Result<(String, bool)> {
    let raw = responses_answer_text(tokenizer, out, reasoning_expected)?;
    let stops = responses_stop_strings(req);
    let cut = cut_at_stop(&stops, &raw);
    let stopped_by_string = cut.is_some();
    let answer = cut.map(str::to_string).unwrap_or(raw);
    Ok((answer, !stopped_by_id && !stopped_by_string))
}

/// The next answer-text suffix for a streamed Responses turn. Streaming uses
/// `responses_answer_text`, the same transform as the buffered reply, and
/// publishes only the new suffix, so the concatenated deltas and the terminal
/// item are the same bytes.
///
/// `sent` counts bytes already published from that answer. Before an expected
/// reasoning close marker, the answer suffix is not trustworthy yet (the whole
/// visible text is still the preamble), so the caller holds it back. A suffix
/// that could still become a stop string or a text close marker is withheld
/// until the next update or finalisation. A split UTF-8 character is held until
/// the next token completes it; only the final flush may publish a
/// still-incomplete character, as the buffered reply does.
#[cfg(test)]
pub(crate) fn responses_stream_delta(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
    sent: &mut usize,
) -> Result<String> {
    // An empty stop is not a cut on this route: the buffered answer and the
    // stream both ignore it, while the chat routes keep their base behaviour.
    let stops: std::borrow::Cow<'_, [String]> = if stops.iter().any(String::is_empty) {
        std::borrow::Cow::Owned(
            stops
                .iter()
                .filter(|stop| !stop.is_empty())
                .cloned()
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(stops)
    };
    let visible = tokenizer.decode_visible(ids)?;
    let hold_before_close = reasoning_expected && !finalizing;
    let (mut answer, close_seen) = responses_answer_and_close_from_visible(
        tokenizer,
        ids,
        &visible,
        reasoning_expected,
        hold_before_close,
    )?;
    if hold_before_close && !close_seen {
        // Thinking was expected but the close event has not arrived yet. The
        // whole visible text is reasoning, not answer content. At finalisation
        // without a close it is all answer, exactly like `split_reasoning`.
        return Ok(String::new());
    }
    if !finalizing {
        // A partial close marker is not answer text yet; publishing it would
        // leave bytes the buffered answer can never contain.
        if !reasoning_expected {
            if let Some(at) = held_marker_prefix(&answer) {
                answer.truncate(at);
            }
        }
        // A prefix that stops mid-character decodes with a replacement char at
        // its end; hold it back until the next token completes the character.
        // At finalisation the buffered decode keeps U+FFFD, so the flush does.
        if let Some(whole) = answer.strip_suffix('\u{FFFD}') {
            answer.truncate(whole.len());
        }
    }
    // A suffix that could still become a stop string stays buffered; a complete
    // stop cuts the stream where `cut_at_stop` cuts the buffered reply.
    let safe = crate::mtp_serve::streamable_text(&answer, &stops, finalizing);
    // The projection is prefix-monotone, so `safe` never loses a published
    // byte - but a hold can cut below the published offset while a straddling
    // marker or stop is still resolving (`</thi` published, `</think>` still
    // forming). `sent` must not follow that cut down, or the final flush would
    // re-send bytes the client already has. `get` keeps a byte-slicing mistake
    // from panicking.
    let delta = safe.get(*sent..).unwrap_or("").to_string();
    *sent = (*sent).max(safe.len());
    Ok(delta)
}

/// A Responses failure after the SSE header is committed is a terminal
/// `response.failed` event under the 200 stream, never a silent close
/// (`docs/73`, streaming failure rule). Returns whether every frame was written.
///
/// Callers must still return the error after emitting: `dispatch_outcome`
/// counts the failed request once, and the serve loop's `Err` arm updates
/// `context_dead`/logs it. Returning `Ok` here would hide a dead CUDA context.
pub(crate) fn write_responses_failure(
    state: &mut protocols::ResponsesStream,
    conn: &mut NetConn,
    err: &anyhow::Error,
) -> bool {
    if conn.stream_failure_sent {
        return false;
    }
    let (_, body) = error_response(err, false);
    let Some(error) = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|value| value.get("error").cloned())
    else {
        return false;
    };
    conn.stream_failure_sent = true;
    protocols::with_wire_buf(|buf| {
        state.write_finish_with_error_into(ResponsesStatus::Failed, None, Some(&error), buf);
        write_sse_bytes(conn, buf).is_ok()
    })
}

/// A mid-stream Messages failure. Anthropic names the error frame; closing the
/// socket without one leaves a client unable to distinguish a failed turn from
/// a truncated one. The body is the same `{"type":"error","error":{...}}`
/// object the buffered route uses.
pub(crate) fn write_messages_failure(conn: &mut NetConn, err: &anyhow::Error) -> bool {
    if conn.stream_failure_sent {
        return false;
    }
    let (_, body) = error_response_for(WireProtocol::Messages, err, false);
    let Ok(error_body) = serde_json::from_str::<serde_json::Value>(&body) else {
        return false;
    };
    conn.stream_failure_sent = true;
    write_sse_frame(conn, &protocols::SseFrame::named("error", error_body)).is_ok()
}

/// A Messages failure on a stream whose `message_start` was deferred (a
/// static-slice restore that can be refused): emit the start frame first, then
/// the error, so the lifecycle is never error-without-message_start.
pub(crate) fn write_messages_failure_after_start(
    conn: &mut NetConn,
    stream: Option<&mut protocols::MessagesStream>,
    err: &anyhow::Error,
) -> bool {
    let Some(state) = stream else {
        return false;
    };
    let ok = protocols::with_wire_buf(|buf| {
        state.write_start_into(buf);
        write_sse_bytes(conn, buf).is_ok()
    });
    if !ok {
        return false;
    }
    write_messages_failure(conn, err)
}

/// Responses usage counters for one reply.
pub(crate) fn responses_usage_counts_for(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    cached_tokens: u64,
    reasoning_expected: bool,
) -> protocols::ResponsesUsage {
    let reasoning_tokens = if reasoning_expected {
        reasoning_token_count(tokenizer, out, true) as u64
    } else {
        0
    };
    protocols::ResponsesUsage {
        input_tokens: ids.len() as u64,
        output_tokens: out.len() as u64,
        cached_tokens,
        reasoning_tokens,
    }
}

/// Responses usage for one reply. Both serving modes call this single helper so a
/// buffered body and its terminal `response.completed`/`.incomplete` frame can
/// never attribute different reasoning tokens.
#[cfg(test)]
pub(crate) fn responses_usage_for(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    cached_tokens: u64,
    reasoning_expected: bool,
) -> serde_json::Value {
    let counts = responses_usage_counts_for(tokenizer, ids, out, cached_tokens, reasoning_expected);
    protocols::responses_usage(
        counts.input_tokens,
        counts.output_tokens,
        counts.cached_tokens,
        counts.reasoning_tokens,
    )
}

/// Finalize a Responses turn on either serving path. Tool turns use the very
/// same stop, reasoning, grammar and malformed-frame decisions as chat; the
/// legacy text-only path keeps its own reasoning-marker projection.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_responses_turn(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    plan: &ResponsesPlan,
    chunk: &ChunkMeta,
    stamp: &RequestStamp,
    req: &serde_json::Value,
    ids: &[u32],
    out: &[u32],
    cached: u64,
    stopped: bool,
    reasoning_expected: bool,
    grammar_tool: bool,
    native_config: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    streamed: Option<super::chat::StreamedFinish<'_>>,
    stream: Option<&mut ResponsesStream>,
    direct_wire: bool,
) -> Result<LaneFinished> {
    use serde_json::Value;
    let (mut calls, mut text, incomplete, usage_counts, layout, anomaly, stopped_by_string) =
        if native_config.is_some() || grammar_tool {
            let mut turn = super::chat::project_chat_choice_with_streamed(
                serving,
                tokenizer,
                req,
                &chunk.id,
                stamp,
                out,
                stopped,
                None,
                &[],
                true,
                &responses_stop_strings(req),
                native_config,
                reasoning_expected,
                streamed,
                None,
            )?;
            let calls = match turn.message.get_mut("tool_calls").map(Value::take) {
                Some(Value::Array(calls)) => calls,
                _ => Vec::new(),
            };
            let text = match turn.message.get_mut("content").map(Value::take) {
                Some(Value::String(s)) => Some(s),
                _ if calls.is_empty() => Some(String::new()),
                _ => None,
            };
            (
                calls,
                text,
                turn.finish == "length",
                protocols::ResponsesUsage {
                    input_tokens: ids.len() as u64,
                    output_tokens: out.len() as u64,
                    cached_tokens: cached,
                    reasoning_tokens: turn.reasoning_tokens,
                },
                turn.layout,
                turn.anomaly,
                turn.stopped_by_string,
            )
        } else {
            let (text, no_string_stop) =
                responses_answer(tokenizer, req, out, false, reasoning_expected)?;
            (
                Vec::new(),
                Some(text),
                no_string_stop && !stopped,
                responses_usage_counts_for(tokenizer, ids, out, cached, reasoning_expected),
                ToolItemLayout::default(),
                None,
                !no_string_stop,
            )
        };
    let (status, item_status) = if incomplete {
        (ResponsesStatus::Incomplete, ResponsesItemStatus::Incomplete)
    } else {
        (ResponsesStatus::Completed, ResponsesItemStatus::Completed)
    };
    let finish = if incomplete { "length" } else { "stop" }.to_string();

    if direct_wire {
        let has_tools = plan.tools.as_deref().is_some_and(|t| !t.is_empty());
        if let Some(state) = stream {
            let mut tail_bytes = Vec::with_capacity(512);
            if grammar_tool {
                for (i, call) in calls.iter().enumerate() {
                    let function = &call["function"];
                    state.write_begin_function_into(
                        call["id"].as_str().context("missing call id")?,
                        function["name"].as_str().context("missing function name")?,
                        &mut tail_bytes,
                    );
                    state.write_function_delta_into(
                        i,
                        function["arguments"]
                            .as_str()
                            .context("missing arguments")?,
                        &mut tail_bytes,
                    );
                    state.write_end_function_into(i, &mut tail_bytes);
                }
                if let Some(text) = text.as_deref().filter(|s| !s.is_empty()) {
                    state.write_delta_into(text, &mut tail_bytes);
                }
            } else if let Some(text) = text {
                state.set_text(text);
            }
            state.write_finish_into(status, Some(usage_counts), &mut tail_bytes);
            let tool_calls = state.finished_tool_calls();
            let frame_markers = if has_tools {
                state
                    .finished_message_text()
                    .map_or(0, super::native::count_frame_markers)
            } else {
                0
            };
            return Ok(LaneFinished {
                body: Value::Null,
                raw_body: None,
                finish,
                stopped_by_string,
                tail: None,
                tail_bytes: Some(tail_bytes),
                anomaly,
                deferred_prompt_token_ids: false,
                deferred_logprobs_json: None,
                tool_calls_override: Some(tool_calls),
                frame_markers_override: Some(frame_markers),
                reasoning_tokens_override: Some(usage_counts.reasoning_tokens),
            });
        }
        let tool_calls = u32::try_from(calls.len()).unwrap_or(u32::MAX);
        let frame_markers = if has_tools {
            text.as_deref()
                .map_or(0, super::native::count_frame_markers)
        } else {
            0
        };
        let mut wire_bytes = Vec::with_capacity(512);
        protocols::write_responses_response_into(
            &mut wire_bytes,
            &plan.id,
            plan.created_at,
            &chunk.model,
            status,
            Some(usage_counts),
            &plan.metadata,
            plan.parallel_tool_calls,
            &plan.tool_choice,
            plan.tools.as_ref(),
            None,
            |buf| -> Result<()> {
                if calls.is_empty() {
                    protocols::write_responses_text_item_into(
                        buf,
                        &plan.id,
                        0,
                        item_status,
                        text.as_deref().unwrap_or_default(),
                        None,
                    );
                } else {
                    let mut output_index = 0usize;
                    for i in 0..=calls.len() {
                        if i == layout.content_index {
                            if let Some(text_str) = text.as_deref() {
                                if output_index > 0 {
                                    buf.push(b',');
                                }
                                protocols::write_responses_text_item_into(
                                    buf,
                                    &plan.id,
                                    output_index,
                                    item_status,
                                    text_str,
                                    None,
                                );
                                output_index += 1;
                            }
                        }
                        if let Some(call) = calls.get(i) {
                            let call_id = call["id"]
                                .as_str()
                                .context("invalid projected function call")?;
                            let function = &call["function"];
                            let name = function["name"]
                                .as_str()
                                .context("invalid projected function call")?;
                            let arguments = function["arguments"]
                                .as_str()
                                .context("invalid projected function call")?;
                            let call_status = if i < layout.completed_calls {
                                ResponsesItemStatus::Completed
                            } else {
                                ResponsesItemStatus::Incomplete
                            };
                            if output_index > 0 {
                                buf.push(b',');
                            }
                            protocols::write_responses_function_call_item_into(
                                buf,
                                &plan.id,
                                output_index,
                                call_status,
                                call_id,
                                name,
                                None,
                                arguments,
                            );
                            output_index += 1;
                        }
                    }
                }
                Ok(())
            },
        )?;
        let raw_body =
            String::from_utf8(wire_bytes).expect("direct Responses JSON wire is valid UTF-8");
        return Ok(LaneFinished {
            body: Value::Null,
            raw_body: Some(raw_body),
            finish,
            stopped_by_string,
            tail: None,
            tail_bytes: None,
            anomaly,
            deferred_prompt_token_ids: false,
            deferred_logprobs_json: None,
            tool_calls_override: Some(tool_calls),
            frame_markers_override: Some(frame_markers),
            reasoning_tokens_override: Some(usage_counts.reasoning_tokens),
        });
    }

    let usage = protocols::responses_usage(
        usage_counts.input_tokens,
        usage_counts.output_tokens,
        usage_counts.cached_tokens,
        usage_counts.reasoning_tokens,
    );
    let respond = |output: &[Value]| {
        protocols::responses_response(
            &plan.id,
            plan.created_at,
            &chunk.model,
            status,
            output,
            Some(&usage),
            &plan.metadata,
            plan.parallel_tool_calls,
            &plan.tool_choice,
            plan.tools.as_deref().unwrap_or_default(),
            None,
        )
    };
    let text_item = |index, text| {
        protocols::responses_output_item(
            &plan.id,
            index,
            item_status,
            &ResponsesOutputKind::Text {
                text,
                logprobs: None,
            },
        )
    };
    let (body, tail) = if let Some(state) = stream {
        let mut frames = Vec::new();
        if grammar_tool {
            // The JSON grammar publishes nothing mid-document. Only a fully
            // parsed call can open an executable item.
            for (i, call) in calls.iter().enumerate() {
                let function = &call["function"];
                frames.extend(state.begin_function(
                    call["id"].as_str().context("missing call id")?,
                    function["name"].as_str().context("missing function name")?,
                ));
                frames.extend(
                    state.function_delta(
                        i,
                        function["arguments"]
                            .as_str()
                            .context("missing arguments")?,
                    ),
                );
                frames.extend(state.end_function(i));
            }
            if let Some(text) = text.as_deref().filter(|s| !s.is_empty()) {
                frames.extend(state.delta(text));
            }
        } else if let Some(text) = text {
            state.set_text(text);
        }
        frames.extend(state.finish(status, Some(&usage), None));
        let body = frames.last().context("missing Responses terminal")?.data["response"].clone();
        (body, Some(frames))
    } else if calls.is_empty() {
        // Plain text needs only a stack-sized output slice, never a call list.
        (respond(&[text_item(0, text.unwrap_or_default())]), None)
    } else {
        let mut output = Vec::with_capacity(calls.len() + usize::from(text.is_some()));
        for i in 0..=calls.len() {
            if i == layout.content_index {
                if let Some(text) = text.take() {
                    output.push(text_item(output.len(), text));
                }
            }
            if let Some(call) = calls.get_mut(i) {
                let take_string = |v: &mut Value| match v.take() {
                    Value::String(s) => Ok(s),
                    _ => anyhow::bail!("invalid projected function call"),
                };
                let call_id = take_string(&mut call["id"])?;
                let function = &mut call["function"];
                let kind = ResponsesOutputKind::FunctionCall {
                    call_id,
                    name: take_string(&mut function["name"])?,
                    namespace: None,
                    arguments: take_string(&mut function["arguments"])?,
                };
                let status = if i < layout.completed_calls {
                    ResponsesItemStatus::Completed
                } else {
                    ResponsesItemStatus::Incomplete
                };
                output.push(protocols::responses_output_item(
                    &plan.id,
                    output.len(),
                    status,
                    &kind,
                ));
            }
        }
        (respond(&output), None)
    };
    Ok(LaneFinished {
        body,
        raw_body: None,
        finish,
        stopped_by_string,
        tail,
        tail_bytes: None,
        anomaly,
        deferred_prompt_token_ids: false,
        deferred_logprobs_json: None,
        tool_calls_override: None,
        frame_markers_override: None,
        reasoning_tokens_override: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> ember_core::Tokenizer {
        let json = serde_json::json!({
            "model": {
                "vocab": {
                    "plan": 1,
                    "answer": 2,
                    "STOP": 3,
                    "</": 4,
                    "think>": 5,
                    "\n": 6
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "</think>", "special": false},
                {"id": 11, "content": "<|channel>", "special": true},
                {"id": 12, "content": "<channel|>", "special": true}
            ]
        });
        ember_core::Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
    }

    #[test]
    fn responses_stream_delta_matches_answer_text_with_empty_stops_and_close_markers() {
        let tok = test_tokenizer();

        // 1. Added </think> closes reasoning; empty stops are ignored without cloning.
        let ids = [1, 10, 6, 2, 3];
        let stops = vec![String::new(), "STOP".to_string()];
        let mut sent = 0;
        let mut streamed = String::new();
        for end in 1..=ids.len() {
            streamed.push_str(
                &responses_stream_delta(
                    &tok,
                    &ids[..end],
                    &stops,
                    true,
                    end == ids.len(),
                    &mut sent,
                )
                .unwrap(),
            );
        }
        assert_eq!(streamed, "answer");

        // 2. Ordinary-token spelling of </think> does NOT close reasoning when an
        // added close token exists, so pre-final deltas stay empty and final flushes all.
        let ordinary = [1, 4, 5, 6, 2];
        let mut sent = 0;
        for end in 1..ordinary.len() {
            let delta = responses_stream_delta(&tok, &ordinary[..end], &[], true, false, &mut sent)
                .unwrap();
            assert!(delta.is_empty(), "ordinary tokens must not close reasoning");
        }
        let final_delta =
            responses_stream_delta(&tok, &ordinary, &[], true, true, &mut sent).unwrap();
        assert_eq!(final_delta, "plan</think>\nanswer");

        // 3. Gemma-4 channel close without any text close marker skips pre-close decode
        // and returns the suffix after <channel|>.
        let channel = [11, 1, 12, 2];
        assert!(responses_close_seen(
            &tok,
            &channel,
            &tok.decode_visible(&channel).unwrap()
        ));
        assert_eq!(
            responses_answer_text(&tok, &channel, true).unwrap(),
            "answer"
        );

        // 4. Text close marker arriving before <channel|> wins over the channel close.
        let both = [11, 1, 10, 6, 2, 12, 3];
        assert_eq!(
            responses_answer_text(&tok, &both, true).unwrap(),
            "answerSTOP"
        );
    }

    #[test]
    fn fast_marker_prefix_scanners_match_reference_on_ascii_utf8_and_partial_markers() {
        let ref_held_marker = |text: &str| -> Option<usize> {
            let longest = RESPONSES_TEXT_MARKERS.iter().map(|m| m.len()).max()?;
            let mut start = text.len().saturating_sub(longest - 1);
            while start < text.len() && !text.is_char_boundary(start) {
                start += 1;
            }
            (start..text.len())
                .filter(|at| text.is_char_boundary(*at))
                .find(|at| {
                    let suffix = &text[*at..];
                    RESPONSES_TEXT_MARKERS
                        .iter()
                        .any(|marker| suffix.len() < marker.len() && marker.starts_with(suffix))
                })
        };

        let samples = [
            "",
            "plain ascii prose without angle brackets",
            "multibyte 日本語🚀思考中 without markers",
            "prefix <",
            "prefix </thi",
            "prefix </think>",
            "日本語<｜end▁of",
            "日本語<｜end▁of▁thinking｜>",
            "check a < b && c < /think",
            "nested <<</th",
            "tool <tool_ca",
            "tool <tool_call>",
            "dsml <｜DSM",
            "dsml <｜DSML｜",
            "very long prefix with multibyte 漢字漢字漢字漢字漢字<｜end",
            "mixed <｜end▁of▁tt <<tool_call> and then <｜DSML｜",
            "<｜DSML｜ and then <tool_call>",
        ];
        for s in samples {
            let mut preamble = NativePreambleScan::default();
            for end in 0..=s.len() {
                if !s.is_char_boundary(end) {
                    continue;
                }
                let sub = &s[..end];
                assert_eq!(held_marker_prefix(sub), ref_held_marker(sub), "sub={sub:?}");
                let (tool, hold) = preamble.update(sub, None);
                let first = NATIVE_TOOL_MARKERS.iter().filter_map(|m| sub.find(m)).min();
                assert_eq!(tool, first, "sub={sub:?}");
                assert_eq!(
                    hold,
                    if first.is_none() {
                        held_native_preamble(sub)
                    } else {
                        0
                    },
                    "sub={sub:?}"
                );
                assert_eq!(
                    partial_marker_prefix_len(sub),
                    ref_held_marker(sub).map_or(0, |at| sub.len() - at),
                    "sub={sub:?}"
                );
            }
        }
    }

    #[test]
    fn responses_parse_and_build_chat_matches_slow_pipeline_byte_for_byte() {
        use serde_json::json;
        protocols::clear_responses_tools_cache();
        let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let tools_20: Vec<serde_json::Value> = (0..20)
            .map(|i| {
                json!({
                    "type": "function",
                    "name": format!("tool_{i}"),
                    "description": format!("Tool {i}"),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "line": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                })
            })
            .collect();

        let valid_cases = [
            json!({
                "input": "hello world",
                "instructions": "You are helpful.",
                "stream": true,
                "max_output_tokens": 128
            }),
            json!({
                "instructions": "Base instruction",
                "input": [
                    {"role": "developer", "content": "Dev rule"},
                    {"role": "system", "content": ""},
                    {"role": "user", "content": [
                        {"type": "input_text", "text": "Inspect "},
                        {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                        {"type": "text", "text": " please"}
                    ]},
                    {"role": "assistant", "content": "Checking"},
                    {"type": "function_call", "call_id": "c1", "name": "tool_0", "arguments": "{\"path\":\"a.rs\"}"},
                    {"type": "function_call", "call_id": "c2", "name": "tool_1", "arguments": {"path": "b.rs", "line": 4}},
                    {"type": "function_call_output", "call_id": "c1", "output": "ok1"},
                    {"type": "function_call_output", "call_id": "c2", "output": [{"type": "output_text", "text": "ok"}, {"type": "text", "text": "2"}]},
                    {"type": "function_call", "call_id": "c3", "name": "tool_2", "arguments": "{\"path\":\"c.rs\"}"},
                    {"type": "function_call_output", "call_id": "c3", "output": "done"},
                    {"role": "user", "content": "Summarize"}
                ],
                "tools": tools_20,
                "tool_choice": {"type": "function", "name": "tool_0", "disable_parallel_tool_use": true},
                "parallel_tool_calls": true,
                "temperature": 1,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0,
                "frequency_penalty": 0,
                "presence_penalty": 0,
                "repetition_penalty": 1,
                "seed": null,
                "stop": ["END"],
                "thinking": false,
                "metadata": {"req": "r1"},
                "store": false,
                "truncation": "disabled",
                "service_tier": "auto",
                "include": [],
                "n": 1,
                "best_of": 1,
                "text": {"format": {"type": "text"}},
                "ember_test": {"session_cache": false}
            }),
            // Warm cache hit with same 20 tools + metadata: null + empty tools array case.
            json!({
                "input": [{"type": "function_call", "call_id": "c0", "name": "tool_0", "arguments": "{}"}],
                "instructions": "Sys before call",
                "tools": tools_20,
                "metadata": null
            }),
            json!({
                "input": [{"role": "user", "content": "no tools"}],
                "tools": [],
                "tool_choice": "none"
            }),
        ];

        let mut cached_arc: Option<Arc<[serde_json::Value]>> = None;
        for (idx, body) in valid_cases.iter().enumerate() {
            let (fast_chat, fast_plan) =
                responses_parse_and_build_chat(body, &stamp).expect("fast ok");
            let (slow_chat, slow_plan) =
                responses_parse_and_build_chat_slow(body, &stamp).expect("slow ok");
            assert_eq!(
                serde_json::to_string(&fast_chat).unwrap(),
                serde_json::to_string(&slow_chat).unwrap(),
                "chat JSON byte parity failed on case {idx}"
            );
            assert_eq!(fast_plan.id, slow_plan.id);
            assert_eq!(fast_plan.created_at, slow_plan.created_at);
            assert_eq!(fast_plan.metadata, slow_plan.metadata);
            assert_eq!(fast_plan.parallel_tool_calls, slow_plan.parallel_tool_calls);
            assert_eq!(fast_plan.tool_choice, slow_plan.tool_choice);
            assert_eq!(fast_plan.tools.as_deref(), slow_plan.tools.as_deref());
            if idx == 1 {
                cached_arc = fast_plan.tools.clone();
            } else if idx == 2 {
                assert!(
                    Arc::ptr_eq(
                        cached_arc.as_ref().unwrap(),
                        fast_plan.tools.as_ref().unwrap()
                    ),
                    "second request with identical 20 tools must share Arc via ResponsesToolsCache"
                );
            }
        }

        // Refusal & multi-error precedence parity against the slow 4-step pipeline.
        let error_cases = [
            json!("not-an-object"),
            json!({"prompt": "p", "input": 123}),
            json!({"max_tokens": 10, "store": true, "input": "x"}),
            json!({"text": {"verbosity": "low"}, "input": "x", "tools": "bad"}),
            json!({"reasoning": {"effort": "high"}, "input": "x", "top_logprobs": 5}),
            json!({"input": "", "instructions": "only sys"}),
            json!({"input": [{"role": "user", "content": "hi"}, {"role": "system", "content": "late"}]}),
            json!({"input": [{"role": "assistant", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}]}),
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}]}),
            json!({"input": [{"role": "tool", "content": "x"}]}),
            json!({"input": [{"role": "user", "content": "x", "tool_calls": []}]}),
            json!({"input": [{"type": "function_call", "call_id": "c1", "name": "f", "namespace": "ns", "arguments": "{}"}]}),
            json!({"input": [{"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}, 42]}),
            json!({"input": [{"type": "reasoning", "summary": [{"text": "t"}]}]}),
            json!({"input": "x", "tools": [{"type": "custom", "name": "c"}]}),
            json!({"input": "x", "tools": [{"type": "function", "name": "dup"}, {"type": "function", "name": "dup"}]}),
            json!({"input": "x", "tools": [], "tool_choice": "required"}),
            json!({"input": "x", "text": {"format": {"type": "json_object"}}}),
            json!({"input": "x", "top_logprobs": 0}),
            json!({"input": "x", "ignore_eos": true}),
            json!({"input": "x", "n": 2}),
        ];
        for (idx, body) in error_cases.iter().enumerate() {
            let fast = responses_parse_and_build_chat(body, &stamp)
                .err()
                .expect("fast error");
            let slow = responses_parse_and_build_chat_slow(body, &stamp)
                .err()
                .expect("slow error");
            assert_eq!(fast, slow, "refusal mismatch on error case {idx}: {body}");
        }
    }

    #[test]
    fn finish_responses_turn_direct_wire_matches_dom_for_buffered_and_streaming() {
        let serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let tok = test_tokenizer();
        let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000001.fedcba\r\n");
        let chunk = ChunkMeta::stamped("m", &stamp);
        let raw_tools = [serde_json::json!({
            "type": "function",
            "name": "read_file",
            "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}
        })];
        let cached = protocols::lookup_or_validate_responses_tools(&raw_tools).unwrap();
        let plan = ResponsesPlan {
            id: "resp_fin1".into(),
            created_at: 1_700_000_001,
            metadata: serde_json::json!({"turn": 1}),
            tools: Some(Arc::clone(&cached.echo_tools)),
            parallel_tool_calls: true,
            tool_choice: protocols::ResponsesToolChoice::Auto,
        };
        let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        let ids = [1u32, 2, 3, 4];
        let out = [1u32, 10, 6, 2]; // "plan</think>\nanswer" -> reasoning + "answer"

        // 1. Buffered parity.
        let dom_buf = finish_responses_turn(
            &serving, &tok, &plan, &chunk, &stamp, &req, &ids, &out, 2, true, true, false, None,
            None, None, false,
        )
        .unwrap();
        let wire_buf = finish_responses_turn(
            &serving, &tok, &plan, &chunk, &stamp, &req, &ids, &out, 2, true, true, false, None,
            None, None, true,
        )
        .unwrap();
        assert_eq!(
            wire_buf.raw_body.as_deref().unwrap(),
            serde_json::to_string(&dom_buf.body).unwrap()
        );
        assert_eq!(wire_buf.finish, dom_buf.finish);
        assert_eq!(
            wire_buf.tool_calls_override.unwrap(),
            crate::serve_log::reply_tool_calls(&dom_buf.body)
        );
        assert_eq!(
            wire_buf.frame_markers_override.unwrap(),
            super::native::reply_frame_markers(&dom_buf.body)
        );
        assert_eq!(
            wire_buf.reasoning_tokens_override.unwrap(),
            crate::serve_log::reply_reasoning_tokens(&dom_buf.body)
        );

        // 2. Streaming parity.
        let mut dom_stream = plan.stream(&chunk.model);
        let mut wire_stream = plan.stream(&chunk.model);
        let mut dom_bytes = Vec::new();
        for f in dom_stream.delta("answer") {
            f.render_into(&mut dom_bytes);
        }
        let mut wire_bytes = Vec::new();
        wire_stream.write_delta_into("answer", &mut wire_bytes);
        let dom_done = finish_responses_turn(
            &serving,
            &tok,
            &plan,
            &chunk,
            &stamp,
            &req,
            &ids,
            &out,
            2,
            false,
            true,
            false,
            None,
            None,
            Some(&mut dom_stream),
            false,
        )
        .unwrap();
        for f in dom_done.tail.as_ref().unwrap() {
            f.render_into(&mut dom_bytes);
        }
        let wire_done = finish_responses_turn(
            &serving,
            &tok,
            &plan,
            &chunk,
            &stamp,
            &req,
            &ids,
            &out,
            2,
            false,
            true,
            false,
            None,
            None,
            Some(&mut wire_stream),
            true,
        )
        .unwrap();
        wire_bytes.extend_from_slice(wire_done.tail_bytes.as_ref().unwrap());
        assert_eq!(
            String::from_utf8(wire_bytes).unwrap(),
            String::from_utf8(dom_bytes).unwrap()
        );
        assert_eq!(wire_done.finish, dom_done.finish);
        assert_eq!(
            wire_done.tool_calls_override.unwrap(),
            crate::serve_log::reply_tool_calls(&dom_done.body)
        );
        assert_eq!(
            wire_done.frame_markers_override.unwrap(),
            super::native::reply_frame_markers(&dom_done.body)
        );
        assert_eq!(
            wire_done.reasoning_tokens_override.unwrap(),
            crate::serve_log::reply_reasoning_tokens(&dom_done.body)
        );
    }

    #[test]
    fn responses_fast_path_validates_and_preserves_priority() {
        use serde_json::json;

        let serving = crate::serve::tests::replay_serving(false, &[], false);
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.99\r\n");

        for (raw_prio, expected) in [
            (json!("interactive"), RequestPriority::Interactive),
            (json!("HIGH"), RequestPriority::Interactive),
            (json!("background"), RequestPriority::Background),
            (json!("flex"), RequestPriority::Background),
            (json!("normal"), RequestPriority::Normal),
            (json!(""), RequestPriority::Normal),
            (serde_json::Value::Null, RequestPriority::Normal),
        ] {
            let body = json!({
                "model": "dsv41",
                "input": "hello",
                "priority": raw_prio,
            });
            let (fast_chat, _) = try_responses_parse_and_build_chat(&body, &stamp)
                .expect("valid priority should stay on fast path");
            assert_eq!(
                priority_from_req(&fast_chat),
                expected,
                "fast-path chat body must preserve priority={raw_prio}"
            );
            let (chat, _, _) = responses_input_with(&serving, &serving.tokenizer, &body, &stamp)
                .expect("valid priority should admit");
            assert_eq!(
                priority_from_req(&chat),
                expected,
                "responses_input_with must preserve priority={raw_prio}"
            );
        }

        // Invalid priority values must bail out of fast path and fail with 400.
        for bad in [json!("ultra"), json!(42), json!(true), json!({})] {
            let body = json!({
                "model": "dsv41",
                "input": "hello",
                "priority": bad,
            });
            assert!(
                try_responses_parse_and_build_chat(&body, &stamp).is_none(),
                "invalid priority {bad} must fail closed out of fast path"
            );
            let err = responses_input_with(&serving, &serving.tokenizer, &body, &stamp)
                .err()
                .expect("invalid priority must return 400");
            assert_eq!(err.status, 400);
            assert!(err.message.contains("priority"), "{}", err.message);
        }
    }
}
