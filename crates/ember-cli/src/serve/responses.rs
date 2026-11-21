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
    if !request.tools.is_empty() {
        return Err(ProtocolError::bad_request(
            "tools are not supported: this server does not execute tool calls",
        ));
    }
    if !matches!(
        request.tool_choice,
        ResponsesToolChoice::Auto | ResponsesToolChoice::None
    ) {
        return Err(ProtocolError::bad_request(
            "tool_choice requires tools, which this server does not execute",
        ));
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
                    "tool history is not supported: this server does not execute tools",
                ));
            }
            ResponsesInputItem::Message { .. } => {}
            _ => {
                return Err(ProtocolError::bad_request(
                    "tool calls, tool outputs and reasoning history are not supported",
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
pub(crate) fn responses_image_source(url: &str) -> Result<String, ProtocolError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(ProtocolError::bad_request(
            "remote image URLs are not fetched; send a data URL or a local path",
        ));
    }
    Ok(url.to_string())
}

/// Turn the stateless Responses input items into the chat request the existing
/// staging ladder already knows. Text is rendered through the package template;
/// images use the same data-URL/path decoder as chat requests.
pub(crate) fn responses_chat_body(
    request: &ResponsesRequest,
    original: &serde_json::Value,
) -> Result<serde_json::Value, ProtocolError> {
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut images: Vec<serde_json::Value> = Vec::new();
    let mut saw_turn = false;
    for item in &request.input {
        let ResponsesInputItem::Message { role, content } = item else {
            return Err(ProtocolError::bad_request(
                "tool calls, tool outputs and reasoning history are not supported",
            ));
        };
        // `developer` is OpenAI's system role. The template has one system slot,
        // so map it before the leading-system merge below.
        let role: &str = if role == "developer" {
            "system"
        } else {
            role.as_str()
        };
        let mut text = String::new();
        for part in content {
            match part {
                ResponsesContent::Text(value) => text.push_str(value),
                ResponsesContent::ImageUrl(url) => {
                    if role != "user" {
                        return Err(ProtocolError::bad_request(
                            "images are only supported in user messages",
                        ));
                    }
                    // Keep the image at the position its part occupied: the
                    // placeholder survives rendering, then becomes the family's
                    // image span before token capture.
                    let index = images.len();
                    images.push(serde_json::Value::String(responses_image_source(url)?));
                    text.push_str(&ember_core::chat::image_placeholder(index));
                }
            }
        }
        if text.is_empty() {
            continue;
        }
        if role == "system" && turns.iter().any(|(seen, _)| seen != "system") {
            return Err(ProtocolError::bad_request(
                "system and developer messages must come before other input messages",
            ));
        }
        if role != "system" {
            saw_turn = true;
        }
        turns.push((role.to_string(), text));
    }
    // `instructions` is a prefix, not the input: an instructions-only request
    // still has no turn for the model to answer.
    if !saw_turn {
        return Err(ProtocolError::bad_request(
            "input must contain at least one text message",
        ));
    }
    // The default ImStart renderer accepts exactly one leading system turn. Fold
    // instructions and every leading system/developer turn into that one turn.
    let mut leading: Vec<String> = Vec::new();
    let mut rest: Vec<(String, String)> = Vec::new();
    for (role, text) in turns {
        if role == "system" && rest.is_empty() {
            leading.push(text);
        } else {
            rest.push((role, text));
        }
    }
    if let Some(instructions) = request.instructions.as_ref().filter(|s| !s.is_empty()) {
        leading.insert(0, instructions.to_string());
    }
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if !leading.is_empty() {
        messages.push(serde_json::json!({
            "role": "system",
            "content": leading.join("\n\n")
        }));
    }
    for (role, text) in rest {
        messages.push(serde_json::json!({"role": role, "content": text}));
    }
    let mut body = serde_json::json!({"messages": messages, "stream": request.stream});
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
        // `integer()` does not filter null; every float control treats null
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
    TestControls::carry(original, &mut body);
    Ok(body)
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
    let chat = responses_chat_body(&request, body)?;
    let input = chat_input(serving, tokenizer, &chat, "/v1/responses").map_err(|error| {
        protocol_input_refusal(&error)
            .unwrap_or_else(|| ProtocolError::bad_request(safe_request_message(&error)))
    })?;
    let plan = ResponsesPlan {
        id: new_responses_id(stamp),
        created_at: responses_now(stamp),
        metadata: request.metadata,
        parallel_tool_calls: request.parallel_tool_calls,
        tool_choice: request.tool_choice,
    };
    // The canonical chat body leaves with the input: a batch lane reads its
    // `stop` list from the same document its prompt was rendered through.
    Ok((chat, input, plan))
}

/// The close markers that live in the visible text. Gemma's channel markers are
/// special tokens instead; `split_answer` handles those from the ids.
pub(crate) const RESPONSES_TEXT_MARKERS: [&str; 2] = ["</think>", "<｜end▁of▁thinking｜>"];

/// The earliest complete close marker in `text`, as `(byte index, length)`.
/// Choosing by position, not by array order, keeps the projection a function of
/// the prefix: whichever marker completes first is the one that closed.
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

/// Whether any close event has arrived: a text marker, or a `<channel|>` paired
/// with a preceding `<|channel>`.
pub(crate) fn responses_close_seen(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
) -> bool {
    earliest_text_marker(visible).is_some() || channel_close_index(tokenizer, ids).is_some()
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

pub(crate) fn responses_answer_from_visible(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    visible: &str,
    reasoning_expected: bool,
) -> Result<String> {
    if !reasoning_expected {
        return Ok(text_markers_removed(visible));
    }
    if let Some(close_at) = channel_close_index(tokenizer, ids) {
        // A text marker that completed before the channel close is the earlier
        // event; otherwise the channel close is, and later markers are text.
        let before = tokenizer.decode_visible(&ids[..close_at])?;
        if let Some((at, len)) = earliest_text_marker(&before) {
            return Ok(answer_after_marker(visible, at, len));
        }
        return Ok(tokenizer.decode_visible(&ids[close_at + 1..])?);
    }
    if let Some((at, len)) = earliest_text_marker(visible) {
        return Ok(answer_after_marker(visible, at, len));
    }
    let channel_open = tokenizer.special_id("<|channel>");
    if channel_open.is_some_and(|open| ids.contains(&open)) {
        return Ok(String::new());
    }
    Ok(visible.to_string())
}

/// The start of a suffix that could still become a text close marker. Those
/// bytes are withheld until the marker completes (or the stream finalises), so
/// half a marker never appears in a delta that the buffered answer cannot
/// reproduce.
pub(crate) fn held_marker_prefix(text: &str) -> Option<usize> {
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
}

/// The bytes a live native preamble withholds: the longest suffix that is a
/// proper prefix of a close marker or of a tool marker. A native lane cannot
/// publish either as reasoning: the first one to complete ends the region, and
/// a tool marker must reach the parser intact.
pub(crate) fn held_native_preamble(text: &str) -> usize {
    let longest = RESPONSES_TEXT_MARKERS
        .iter()
        .chain(NATIVE_TOOL_MARKERS.iter())
        .map(|marker| marker.len())
        .max()
        .unwrap_or(0);
    let mut start = text.len().saturating_sub(longest.saturating_sub(1));
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    let hold = (start..text.len())
        .filter(|at| text.is_char_boundary(*at))
        .find(|at| {
            let suffix = &text[*at..];
            RESPONSES_TEXT_MARKERS
                .iter()
                .chain(NATIVE_TOOL_MARKERS.iter())
                .any(|marker| suffix.len() < marker.len() && marker.starts_with(suffix))
        });
    hold.map_or(0, |at| text.len() - at)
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
    let stops: Vec<String> = stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .cloned()
        .collect();
    let visible = tokenizer.decode_visible(ids)?;
    let mut answer = responses_answer_from_visible(tokenizer, ids, &visible, reasoning_expected)?;
    if reasoning_expected && !finalizing && !responses_close_seen(tokenizer, ids, &visible) {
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
/// . Returns whether every frame was written.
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

pub(crate) fn responses_reply(
    plan: &ResponsesPlan,
    model: &str,
    answer: &str,
    incomplete: bool,
    usage: &serde_json::Value,
) -> serde_json::Value {
    let status = if incomplete {
        ResponsesStatus::Incomplete
    } else {
        ResponsesStatus::Completed
    };
    let item_status = if incomplete {
        ResponsesItemStatus::Incomplete
    } else {
        ResponsesItemStatus::Completed
    };
    let item = protocols::responses_output_item(
        &plan.id,
        0,
        item_status,
        &ResponsesOutputKind::Text {
            text: answer.to_string(),
            logprobs: None,
        },
    );
    protocols::responses_response(
        &plan.id,
        plan.created_at,
        model,
        status,
        &[item],
        Some(usage),
        &plan.metadata,
        plan.parallel_tool_calls,
        &plan.tool_choice,
        None,
    )
}
