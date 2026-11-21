//! The native protocol: tool markers, native replies and the native SSE writer; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// Whether the generated text's first `</think>` appears before any native tool
/// marker. A literal close marker inside an argument is therefore not a
/// reasoning boundary.
pub(crate) fn native_close_precedes_tool(text: &str) -> bool {
    let close = text.find("</think>");
    let tool = native_tool_marker(text);
    match (close, tool) {
        (Some(close), Some(tool)) => close < tool,
        (Some(_), None) => true,
        _ => false,
    }
}

/// The markers a native family renders to open a tool frame. The preamble
/// publisher withholds a trailing prefix of these as well as of the close
/// markers, so a marker split across tokens is never published as reasoning.
pub(crate) const NATIVE_TOOL_MARKERS: [&str; 2] = ["<tool_call>", "<｜DSML｜"];

pub(crate) fn native_tool_marker(text: &str) -> Option<usize> {
    NATIVE_TOOL_MARKERS
        .iter()
        .find_map(|marker| text.find(marker))
}

/// What the streaming parser published for an answer the token cap ended.
///
/// The same incremental parser the SSE lane fed is replayed over the buffered
/// answer, so the body's content and argument strings are exactly the bytes the
/// stream published: argument strings are JSON prefixes, not valid documents.
/// `None` when the parser refuses the text outright (a complete frame with
/// invalid arguments): that is malformed model output, not a cap.
#[allow(clippy::type_complexity)]
pub(crate) fn native_capped_output(
    config: ember_core::tool_parser::ParserConfig,
    answer: &str,
) -> Option<(Option<String>, Option<String>, Vec<(String, String)>)> {
    use ember_core::tool_parser::{NativeEvent, NativeParser};
    let mut parser = NativeParser::new(config);
    let events = parser.feed(answer).ok()?;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            NativeEvent::Content(piece) => content.push_str(&piece),
            NativeEvent::Reasoning(piece) => reasoning.push_str(&piece),
            NativeEvent::ToolBegin { name, .. } => calls.push((name, String::new())),
            NativeEvent::ToolArguments { index, delta } => {
                if let Some(call) = calls.get_mut(index) {
                    call.1.push_str(&delta);
                }
            }
            NativeEvent::ToolEnd { .. } => {}
        }
    }
    Some((
        (!content.is_empty()).then_some(content),
        (!reasoning.is_empty()).then_some(reasoning),
        calls,
    ))
}

/// One native-family tool reply. This is a pure function of the request and the
/// generated answer: it is what both the buffered body and the streaming tail
/// derive, so the two cannot disagree about calls, content or finish reason.
///
/// `answer` has already had the reasoning block and a client stop cut applied.
/// A complete call survives a user stop (`stop`) or token cap (`length`); a
/// natural end reports `tool_calls`. A stop/EOS inside an emitted frame is a
/// typed failure; `max_tokens` inside one keeps the partial call and reports
/// `length`, exactly the fragments the stream published.
pub(crate) fn native_tool_reply(
    chat: &crate::chat_frontend::ChatFrontend,
    req: &serde_json::Value,
    answer: &str,
    reasoning: Option<String>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
) -> Result<Option<(String, serde_json::Value, String)>> {
    let Some(native_plan) = crate::grammar_serve::tool_plan(req)
        .ok()
        .flatten()
        .filter(|plan| plan.constraining())
        .and_then(|plan| chat.native_format().map(|format| (plan, format)))
    else {
        return Ok(None);
    };
    if let Some(refusal) = chat.refusal() {
        return Err(anyhow::Error::new(refusal.clone()));
    }
    let base_finish = if stopped_by_id || stopped_by_string {
        "stop"
    } else {
        "length"
    };
    let (plan, format) = native_plan;
    let config = native_parser_config(&plan, format);
    let outcome = match ember_core::tool_parser::parse_native(config.clone(), answer) {
        Ok(output) => output,
        Err(error) => {
            if base_finish == "length" {
                // max_tokens inside a call: the stream already published the
                // call prefix, so the body carries the same partial call and
                // reports `length`. Replaying the incremental parser (rather
                // than closing the document) keeps the two byte-identical: a
                // fragment is a JSON prefix, never a fabricated argument.
                let (content, partial_reasoning, calls) =
                    native_capped_output(config, answer).unwrap_or_default();
                let reasoning = match (reasoning, partial_reasoning) {
                    (Some(mut first), Some(second)) => {
                        first.push_str(&second);
                        Some(first)
                    }
                    (Some(first), None) => Some(first),
                    (None, Some(second)) => Some(second),
                    (None, None) => None,
                };
                let text = content.clone().unwrap_or_default();
                let mut message = serde_json::json!({
                    "role": "assistant",
                    "content": content
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                });
                if let Some(r) = reasoning {
                    message["reasoning_content"] = serde_json::Value::String(r);
                }
                if !calls.is_empty() {
                    let calls: Vec<serde_json::Value> = calls
                        .iter()
                        .enumerate()
                        .map(|(index, (name, arguments))| {
                            serde_json::json!({
                                "id": format!("call_{response_id}_{index}"),
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments,
                                },
                            })
                        })
                        .collect();
                    message["tool_calls"] = serde_json::json!(calls);
                }
                return Ok(Some(("length".into(), message, text)));
            }
            // A stop/EOS inside an emitted call is a typed failure, not a prose
            // answer and not a retracted call.
            anyhow::bail!("native tool call parse failed: {}", error.message)
        }
    };
    // The parser is the authority for an unclosed leading `<think>`: its
    // reasoning channel carries bytes `split_answer` cannot attribute without a
    // close marker. A leading split and an explicit think in the answer can both
    // be present; SSE publishes both in order, so concatenate them here.
    let reasoning = match (reasoning, outcome.reasoning.clone()) {
        (Some(mut first), Some(second)) => {
            first.push_str(&second);
            Some(first)
        }
        (Some(first), None) => Some(first),
        (None, Some(second)) => Some(second),
        (None, None) => None,
    };
    if outcome.calls.is_empty() {
        if base_finish == "length" {
            // A prose answer cut by the token cap is the answer, not an empty
            // body: the stream has already published these bytes.
            let content = outcome.content.unwrap_or_default();
            let mut message = serde_json::json!({"role": "assistant", "content": content.clone()});
            if let Some(r) = reasoning {
                message["reasoning_content"] = serde_json::Value::String(r);
            }
            return Ok(Some(("length".into(), message, content)));
        }
        if plan.required || plan.selected_name().is_some() {
            anyhow::bail!("required tool choice was not satisfied")
        }
        let content = outcome.content.unwrap_or_default();
        let mut message = serde_json::json!({"role": "assistant", "content": content.clone()});
        if let Some(r) = reasoning {
            message["reasoning_content"] = serde_json::Value::String(r);
        }
        return Ok(Some((base_finish.into(), message, content)));
    }
    // A complete call is always `tool_calls`. The client executes on that
    // reason, and the call is valid JSON even when a client stop or the token
    // cap landed immediately after it; reporting `stop`/`length` would make a
    // real coding agent discard a call the model finished. A call cut *inside*
    // the frame keeps the branch above: no call and `length`, or a typed error.
    let finish = "tool_calls";
    let content = outcome
        .content
        .map(serde_json::Value::String)
        .unwrap_or(serde_json::Value::Null);
    let calls: Vec<serde_json::Value> = outcome
        .calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            serde_json::json!({
                "id": format!("call_{response_id}_{index}"),
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            })
        })
        .collect();
    let mut message = serde_json::json!({
        "role": "assistant",
        "content": content,
        "tool_calls": calls,
    });
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = serde_json::Value::String(reasoning);
    }
    Ok(Some((finish.into(), message, String::new())))
}

/// One native tool-call lane's incremental parser and the bytes already fed to
/// it. The parser owns its own partial marker/value buffers, so a cancelled or
/// reused lane cannot leak state into a sibling.
pub(crate) struct NativeStream {
    pub(crate) parser: ember_core::tool_parser::NativeParser,
    pub(crate) id_prefix: String,
    /// Absolute offset into the lane's visible text already fed to the parser.
    /// The parser's input starts where the first marker decided it, which can
    /// move forward once (past `</think>`, or to a tool marker that arrived
    /// before it); this cursor never moves back.
    pub(crate) fed: usize,
    /// Reasoning bytes already published, counted from the region's `skip`.
    /// The prompt-opened preamble is published as it arrives, so this is a
    /// prefix length, not a flag.
    pub(crate) reasoning_sent: usize,
    /// Whether a tool frame has begun; the tail must then not re-publish the
    /// calls as one terminal blob.
    pub(crate) saw_tool: bool,
}

impl NativeStream {
    pub(crate) fn new(
        config: ember_core::tool_parser::ParserConfig,
        id_prefix: impl Into<String>,
    ) -> Self {
        Self {
            parser: ember_core::tool_parser::NativeParser::new(config),
            id_prefix: id_prefix.into(),
            fed: 0,
            reasoning_sent: 0,
            saw_tool: false,
        }
    }
}

/// Whether an unclosed native frame must answer with the typed incomplete-call
/// error instead of a finish.
///
/// A token cap is not a failure: the references return the partial call with
/// `finish_reason: length`, and both the buffered body and the SSE tail keep
/// the fragments the parser published. Only a stop/EOS inside an *emitted* call
/// is a typed failure (a held marker prefix with no ToolBegin is content, not a
/// call). A client stop string that cuts the visible answer is a stop too.
pub(crate) fn native_stop_inside_emitted_call(
    native: Option<&NativeStream>,
    stopped: bool,
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    req: &serde_json::Value,
) -> bool {
    if !native.is_some_and(|native| native.saw_tool && !native.parser.is_complete()) {
        return false;
    }
    stopped
        || tokenizer
            .decode_visible(out)
            .ok()
            .is_some_and(|visible| cut_at_stop(&stop_strings(req), &visible).is_some())
}

/// Publish one native tool lane's incremental events. The parser is fed only
/// bytes that can no longer change: while the stream is live, a tail that could
/// still become a client stop string is held back. That prevents a stop inside
/// an argument from publishing a call that the final reply then has to
/// withdraw.
pub(crate) fn stream_native_delta(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
) -> Result<()> {
    live.publication
        .visible
        .ingest(tokenizer, &live.out, finalizing)?;
    let stops = stop_strings(&live.req);
    let text = live.publication.visible.text();
    let view = native_view(
        &mut live.publication.think,
        &mut live.publication.tool,
        &mut live.publication.answer,
        &mut live.publication.trimmed,
        &mut live.publication.stops,
        tokenizer,
        &live.out,
        text,
        &stops,
        live.reasoning_expected,
        finalizing,
    )?;
    let mut frame = live.sink.frame();
    let result = {
        let Live {
            req,
            native,
            sent_role,
            chunk,
            ..
        } = live;
        let Some(native) = native.as_mut() else {
            return Ok(());
        };
        stream_native_sse(&mut frame, req, native, sent_role, chunk, finalizing, view)
    };
    // Frames built before a parser error are this lane's published prefix; send
    // them before the lane-local failure is recorded, exactly as the direct
    // writer did.
    if frame.is_empty() {
        live.sink.recycle_frame(frame);
    } else if live
        .sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .is_err()
    {
        return Err(client_gone());
    }
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.downcast_ref::<NativeStreamFailure>().is_some() => {
            // One lane's model output is not a wave-wide failure. Mirror the
            // prefill sentinel path: fail this lane and let `finish_lane`
            // answer it while its siblings keep decoding. Keep the batch's
            // historical generic internal-error answer for a live parser
            // failure; the typed `incomplete_tool_call` terminal belongs to an
            // emitted call that never closed.
            live.failure = Some(anyhow::anyhow!("{error}"));
            live.done = true;
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// The single-request sink's native branch. `handle()` calls this before the
/// generic visible-text transform: it must not decode the answer itself, or the
/// raw `<tool_call>` bytes would leak as content and the call would be repeated
/// as one terminal blob. The bool says whether the native sink owned the
/// publication.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_single_request_native(
    writer: &mut dyn std::io::Write,
    req: &serde_json::Value,
    ids: &[u32],
    tool: bool,
    native_stream: &mut Option<NativeStream>,
    reasoning_expected: bool,
    sent_role: &mut bool,
    chunk: &ChunkMeta,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
    saw_tool: &mut bool,
) -> Result<bool> {
    if tool {
        // A legacy JSON-grammar call is published once by the tail. It never
        // owns a native lane, so the generic sink's suppression stays intact.
        return Ok(false);
    }
    let Some(native) = native_stream.as_mut() else {
        return Ok(false);
    };
    let text = tokenizer.decode_visible(ids)?;
    let stops = stop_strings(req);
    let view = native_view_full(
        tokenizer,
        ids,
        &text,
        &stops,
        reasoning_expected,
        finalizing,
    )?;
    if let Err(error) = stream_native_sse(writer, req, native, sent_role, chunk, finalizing, view) {
        // Match the batch lane's live parser-error answer. The caller still
        // writes one terminal frame; only the typed incomplete-close case below
        // uses `incomplete_tool_call`.
        if error.downcast_ref::<NativeStreamFailure>().is_some() {
            return Err(anyhow::anyhow!("{error}"));
        }
        return Err(error);
    }
    *saw_tool = native.saw_tool;
    Ok(true)
}

/// A native lane's text projection for one publication: the visible text, the
/// prompt-opened reasoning region, where the parser's input starts, and the
/// stop cut. The batch path computes this from cursors; the single-request path
/// from a whole decode.
pub(crate) struct NativeView<'a> {
    pub(crate) text: &'a str,
    /// Whether the rendered prompt opened a thinking block, so the bytes before
    /// the first marker are `reasoning_content`.
    pub(crate) thinking: bool,
    /// Bytes of a channel name the buffered split strips; publishing the
    /// preamble starts here.
    pub(crate) reasoning_skip: usize,
    /// Exclusive end of the reasoning bytes this publication may publish.
    pub(crate) reasoning_end: usize,
    /// Where the parser's input starts in `text`: after the close marker, at
    /// the tool marker that arrived before one, or past the end while neither
    /// has completed.
    pub(crate) parse_from: usize,
    pub(crate) stop_cut: Option<usize>,
}

/// The batch native projection. Every index is advanced over new text only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_view<'a>(
    think: &mut GrowingNeedles,
    tool: &mut GrowingNeedles,
    answer: &mut AnswerTrack,
    trimmed: &mut TrimmedText,
    stop: &mut StopCursor,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
) -> Result<NativeView<'a>> {
    let think_at = think.update(text, &["</think>"]);
    let tool_at = tool.update(text, &NATIVE_TOOL_MARKERS).map(|(at, _)| at);
    // The first marker decides the projection: a close marker ends reasoning
    // and the parser starts after it, while a tool marker that arrived first
    // ends reasoning where the parser's input must start.
    let tool = match (think_at, tool_at) {
        (Some((close, _)), Some(tool)) if tool < close => Some(tool),
        (None, Some(tool)) => Some(tool),
        _ => None,
    };
    let mut reasoning_skip = 0usize;
    let mut reasoning_end = 0usize;
    let mut parse_from = 0usize;
    let mut base = 0usize;
    let state = if reasoning_expected {
        trimmed.update(text);
        let state = answer.update(tokenizer, ids, text, trimmed)?;
        let answer_start = state.start.min(text.len());
        parse_from = if let Some(tool) = tool {
            tool
        } else if state.marker_seen {
            answer_start
        } else {
            text.len()
        };
        // The stop cut follows the answer boundary. While no marker has
        // completed the base stays 0, so a stop found in the preamble cannot
        // cut the answer `parse_from` later names without the rescan that an
        // advancing base performs.
        base = if tool.is_some() || state.marker_seen {
            parse_from
        } else {
            0
        };
        Some(state)
    } else {
        None
    };
    let stop_cut = stop.cut(text, stops, base);
    if let Some(state) = state {
        let region = reasoning_region(
            text,
            state,
            trimmed,
            answer.channel_open,
            finalizing,
            held_native_preamble(text),
            tool,
            stop_cut.unwrap_or(text.len()),
        );
        reasoning_skip = region.skip;
        reasoning_end = region.end;
    }
    Ok(NativeView {
        text,
        thinking: reasoning_expected,
        reasoning_skip,
        reasoning_end,
        parse_from,
        stop_cut,
    })
}

/// The single-request native projection: the same view from a whole decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_view_full<'a>(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
) -> Result<NativeView<'a>> {
    let text = if finalizing {
        text
    } else {
        text.strip_suffix('\u{FFFD}').unwrap_or(text)
    };
    let tool_at = native_tool_marker(text);
    let close_at = text.find("</think>");
    let tool = match (close_at, tool_at) {
        (Some(close), Some(tool)) if tool < close => Some(tool),
        (None, Some(tool)) => Some(tool),
        _ => None,
    };
    let mut reasoning_skip = 0usize;
    let mut reasoning_end = 0usize;
    let mut parse_from = 0usize;
    let mut base = 0usize;
    let state = if reasoning_expected {
        let (start, marker_seen) = answer_content_state(tokenizer, ids)?;
        let answer_start = start.min(text.len());
        let mut trimmed = TrimmedText::default();
        trimmed.update(text);
        let channel_open = tokenizer
            .special_id("<|channel>")
            .is_some_and(|open| ids.contains(&open));
        // `AnswerTrack` ignores a text marker whose reasoning region is empty
        // on a channel-family turn (`split_answer` falls through to the channel
        // rules there); the whole-decode view applies the same filter so both
        // constructors name one boundary.
        let marker =
            earliest_text_marker(text).filter(|(at, _)| !channel_open || trimmed.before(*at) > 0);
        let state = AnswerState {
            start: answer_start,
            marker_seen,
            marker,
        };
        parse_from = if let Some(tool) = tool {
            tool
        } else if marker_seen {
            answer_start
        } else {
            text.len()
        };
        base = if tool.is_some() || marker_seen {
            parse_from
        } else {
            0
        };
        Some((state, trimmed, channel_open))
    } else {
        None
    };
    let stop_cut = cut_at_stop(stops, text.get(base..).unwrap_or("")).map(|cut| base + cut.len());
    if let Some((state, trimmed, channel_open)) = state {
        let region = reasoning_region(
            text,
            state,
            &trimmed,
            channel_open,
            finalizing,
            held_native_preamble(text),
            tool,
            stop_cut.unwrap_or(text.len()),
        );
        reasoning_skip = region.skip;
        reasoning_end = region.end;
    }
    Ok(NativeView {
        text,
        thinking: reasoning_expected,
        reasoning_skip,
        reasoning_end,
        parse_from,
        stop_cut,
    })
}

/// Publish one native SSE lane from explicit state. The batch `Live` wrapper
/// and the single-request `handle()` sink both call this function, so both
/// paths feed the same incremental parser and publish identical fragments.
pub(crate) fn stream_native_sse(
    writer: &mut dyn std::io::Write,
    req: &serde_json::Value,
    native: &mut NativeStream,
    sent_role: &mut bool,
    chunk: &ChunkMeta,
    finalizing: bool,
    view: NativeView<'_>,
) -> Result<()> {
    let stops = stop_strings(req);
    let text = view.text;
    // The prompt-opened preamble is published as the bytes arrive, starting
    // with the role frame at the first token: `reasoning_region` withholds only
    // a possible marker prefix and the whitespace the buffered split trims. It
    // is the same rule the plain chat sink uses (`publish_chat_reasoning`), so
    // the two streams cannot drift. A `</think>` (or a channel close) fixes the
    // region's end at the buffered split's boundary; a tool marker that arrived
    // before one ends it where the parser's input starts.
    if view.thinking {
        let skip = view.reasoning_skip.min(text.len());
        let end = view.reasoning_end.min(text.len());
        if end > native.reasoning_sent.saturating_add(skip) {
            let piece = text[skip..end].get(native.reasoning_sent..).unwrap_or("");
            native.reasoning_sent = end - skip;
            if !piece.is_empty() {
                if !*sent_role {
                    write_sse_delta(writer, "", chunk, true, None).map_err(|_| client_gone())?;
                    *sent_role = true;
                }
                write_sse_reasoning_delta(writer, chunk, piece, false)
                    .map_err(|_| client_gone())?;
            }
        }
    }
    // The parser's input starts where the first marker put it, so a preamble
    // that was reasoned about on the wire is never re-parsed as content. Until
    // a marker completes, `parse_from` is past the text and nothing is fed.
    let parse_from = view.parse_from.min(text.len());
    let holdback = stops
        .iter()
        .map(|stop| stop.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let mut end = match view.stop_cut {
        Some(cut) => cut,
        None if finalizing => text.len(),
        None => text.len().saturating_sub(holdback),
    };
    // The holdback is a byte count; never cut a UTF-8 scalar. A stop string may
    // be any length, and a decoded delta may end in a multibyte character.
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let (events, id_prefix, parse_error) = {
        let start = native.fed.max(parse_from);
        if start < end {
            match native.parser.feed(&text[start..end]) {
                Ok(events) => {
                    native.fed = end;
                    (events, native.id_prefix.clone(), None)
                }
                Err(error) => (Vec::new(), native.id_prefix.clone(), Some(error.message)),
            }
        } else {
            (Vec::new(), native.id_prefix.clone(), None)
        }
    };
    if let Some(message) = parse_error {
        return Err(anyhow::Error::new(NativeStreamFailure(format!(
            "native tool call parse failed: {message}"
        ))));
    }
    // Every SSE sink write below maps a socket failure to `ClientGone`: on this
    // lane a failed write means the client left, so `cancel_gone_lane` stops
    // only this lane and its siblings (plus the non-streaming `/health` and
    // stream jobs) keep running. Only the tokenizer/parser `?` sites above stay
    // typed errors; those are not disconnect signals.
    for event in events {
        match event {
            ember_core::tool_parser::NativeEvent::Reasoning(piece) => {
                if !piece.is_empty() {
                    if !*sent_role {
                        write_sse_delta(writer, "", chunk, true, None)
                            .map_err(|_| client_gone())?;
                        *sent_role = true;
                    }
                    write_sse_reasoning_delta(writer, chunk, &piece, !*sent_role)
                        .map_err(|_| client_gone())?;
                }
            }
            ember_core::tool_parser::NativeEvent::Content(piece) => {
                if !piece.is_empty() {
                    write_sse_delta(writer, &piece, chunk, !*sent_role, None)
                        .map_err(|_| client_gone())?;
                    *sent_role = true;
                }
            }
            ember_core::tool_parser::NativeEvent::ToolBegin { index, name } => {
                native.saw_tool = true;
                if !*sent_role {
                    write_sse_delta(writer, "", chunk, true, None).map_err(|_| client_gone())?;
                    *sent_role = true;
                }
                let id = format!("call_{id_prefix}_{index}");
                write_sse_tool_begin(writer, chunk, index, &id, &name)
                    .map_err(|_| client_gone())?;
            }
            ember_core::tool_parser::NativeEvent::ToolArguments { index, delta } => {
                if !delta.is_empty() {
                    write_sse_tool_arguments(writer, chunk, index, &delta)
                        .map_err(|_| client_gone())?;
                }
            }
            ember_core::tool_parser::NativeEvent::ToolEnd { .. } => {}
        }
    }
    Ok(())
}
