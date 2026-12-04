//! The Responses and Messages reply surfaces; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// The buffered answer and stop fields for one Messages request.
pub(crate) fn messages_answer(
    tokenizer: &ember_core::Tokenizer,
    request: &protocols::MessagesRequest,
    out: &[u32],
    stopped_by_id: bool,
) -> Result<(String, &'static str, Option<String>)> {
    let (_, visible) = split_answer(tokenizer, out)?;
    if let Some((cut, stop)) = cut_at_stop_string(&request.stop_sequences, &visible) {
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

/// A validated `/v1/messages` request and the identity its response carries.
#[derive(Clone)]
pub(crate) struct MessagesPlan {
    pub(crate) id: String,
    pub(crate) request: protocols::MessagesRequest,
}

#[cfg(test)]
pub(crate) fn messages_plan(body: &serde_json::Value) -> Result<MessagesPlan, ProtocolError> {
    messages_plan_stamped(body, &RequestStamp::now(), false)
}

pub(crate) fn messages_plan_stamped(
    body: &serde_json::Value,
    stamp: &RequestStamp,
    deepseek_surface: bool,
) -> Result<MessagesPlan, ProtocolError> {
    let request = protocols::parse_messages_with_surface(body, true, deepseek_surface)?;
    if protocols::messages_has_image(&request) {
        return Err(ProtocolError::bad_request(
            "image content is not supported on /v1/messages; use /v1/chat/completions",
        ));
    }
    let (id, _) = stamp.request_id("msg");
    Ok(MessagesPlan { id, request })
}

/// Buffered Anthropic `message` object.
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
        messages_answer(tokenizer, &plan.request, out, stopped_by_id)?;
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
        };
    }
    TestControls::carry(original, &mut body);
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
pub(crate) fn responses_input(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    stamp: &RequestStamp,
) -> Result<(serde_json::Value, ChatInput, ResponsesPlan), ProtocolError> {
    responses_body_control_errors(body)?;
    let request = protocols::parse_responses(body)?;
    responses_serving_errors(&request)?;
    let (chat, plan) = responses_chat_body(request, body, stamp)?;
    let input = chat_input(serving, tokenizer, &chat, "/v1/responses").map_err(|error| {
        if let Some(refusal) = error.downcast_ref::<crate::grammar_serve::GrammarRefusal>() {
            return ProtocolError::bad_request_code(refusal.code(), refusal.message());
        }
        protocol_input_refusal(&error)
            .unwrap_or_else(|| ProtocolError::bad_request(safe_request_message(&error)))
    })?;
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
/// [`ember_core::reasoning::reasoning_close`], which also rejects a backtick
/// citation and a closed-fence example and, when ids are available, a marker
/// spelled by ordinary tokens.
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
const MAX_NATIVE_PREAMBLE_LEN: usize = {
    let a = MAX_RESPONSES_MARKER_LEN;
    let b = max_str_len(&NATIVE_TOOL_MARKERS);
    if a > b {
        a
    } else {
        b
    }
};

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

/// The bytes a live native preamble withholds: the longest suffix that is a
/// proper prefix of a close marker or of a tool marker. A native lane cannot
/// publish either as reasoning: the first one to complete ends the region, and
/// a tool marker must reach the parser intact.
pub(crate) fn held_native_preamble(text: &str) -> usize {
    if MAX_NATIVE_PREAMBLE_LEN <= 1 || text.is_empty() {
        return 0;
    }
    debug_assert!(RESPONSES_TEXT_MARKERS
        .iter()
        .chain(NATIVE_TOOL_MARKERS.iter())
        .all(|m| m.as_bytes().first() == Some(&b'<')));
    let bytes = text.as_bytes();
    let start = bytes.len().saturating_sub(MAX_NATIVE_PREAMBLE_LEN - 1);
    let tail = &bytes[start..];
    for (rel, &b) in tail.iter().enumerate() {
        if b != b'<' {
            continue;
        }
        let suffix = &tail[rel..];
        if RESPONSES_TEXT_MARKERS
            .iter()
            .chain(NATIVE_TOOL_MARKERS.iter())
            .any(|marker| suffix.len() < marker.len() && marker.as_bytes().starts_with(suffix))
        {
            return tail.len() - rel;
        }
    }
    0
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
///. Returns whether every frame was written.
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
    for frame in state.finish(ResponsesStatus::Failed, None, Some(error)) {
        if write_sse_frame(conn, &frame).is_err() {
            return false;
        }
    }
    true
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
    for frame in state.start() {
        if write_sse_frame(conn, &frame).is_err() {
            return false;
        }
    }
    write_messages_failure(conn, err)
}

/// Responses usage for one reply. Both serving modes call this single helper so a
/// buffered body and its terminal `response.completed`/`.incomplete` frame can
/// never attribute different reasoning tokens.
pub(crate) fn responses_usage_for(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    cached_tokens: u64,
    reasoning_expected: bool,
) -> serde_json::Value {
    let reasoning_tokens = if reasoning_expected {
        reasoning_token_count(tokenizer, out, true) as u64
    } else {
        0
    };
    protocols::responses_usage(
        ids.len() as u64,
        out.len() as u64,
        cached_tokens,
        reasoning_tokens,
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
    native_tool: bool,
    stream: Option<&mut ResponsesStream>,
) -> Result<LaneFinished> {
    use serde_json::Value;
    let (mut calls, mut text, incomplete, usage, layout, anomaly, stopped_by_string) =
        if native_tool || grammar_tool {
            let mut turn = project_chat_choice(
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
                protocols::responses_usage(
                    ids.len() as u64,
                    out.len() as u64,
                    cached,
                    turn.reasoning_tokens,
                ),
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
                responses_usage_for(tokenizer, ids, out, cached, reasoning_expected),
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
        finish: if incomplete { "length" } else { "stop" }.into(),
        stopped_by_string,
        tail,
        anomaly,
        deferred_prompt_token_ids: false,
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
        let ref_held_native = |text: &str| -> usize {
            let longest = RESPONSES_TEXT_MARKERS
                .iter()
                .chain(NATIVE_TOOL_MARKERS.iter())
                .map(|m| m.len())
                .max()
                .unwrap_or(0);
            let mut start = text.len().saturating_sub(longest.saturating_sub(1));
            while start < text.len() && !text.is_char_boundary(start) {
                start += 1;
            }
            (start..text.len())
                .filter(|at| text.is_char_boundary(*at))
                .find(|at| {
                    let suffix = &text[*at..];
                    RESPONSES_TEXT_MARKERS
                        .iter()
                        .chain(NATIVE_TOOL_MARKERS.iter())
                        .any(|marker| suffix.len() < marker.len() && marker.starts_with(suffix))
                })
                .map_or(0, |at| text.len() - at)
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
        ];
        for s in samples {
            for end in 0..=s.len() {
                if !s.is_char_boundary(end) {
                    continue;
                }
                let sub = &s[..end];
                assert_eq!(held_marker_prefix(sub), ref_held_marker(sub), "sub={sub:?}");
                assert_eq!(
                    held_native_preamble(sub),
                    ref_held_native(sub),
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
}
