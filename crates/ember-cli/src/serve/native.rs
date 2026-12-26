//! The native protocol: tool markers, native replies and the native SSE writer; moved out of `serve.rs` unchanged (wave 2).
use super::*;

pub(super) const MAX_TOOL_CALL_ID_LEN: usize = 40;

/// A fixed-width ordinal makes the hash input unambiguous, even when the
/// identity itself ends in digits. The 96-bit suffix keeps the ID at 37 ASCII
/// bytes; its family is distinct from both legacy forms and remains an Ember
/// minted ID for world-proxy comparison.
pub(super) fn compact_tool_call_id<'a>(
    identity: &str,
    index: usize,
    buf: &'a mut [u8; MAX_TOOL_CALL_ID_LEN],
) -> &'a str {
    const PREFIX: &[u8] = b"call_h-ember-";
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::new()
        .chain_update(identity.as_bytes())
        .chain_update((index as u64).to_be_bytes())
        .finalize();
    let id = &mut buf[..PREFIX.len() + 24];
    id[..PREFIX.len()].copy_from_slice(PREFIX);
    for (pair, &byte) in id[PREFIX.len()..].chunks_exact_mut(2).zip(&digest[..12]) {
        pair[0] = HEX[(byte >> 4) as usize];
        pair[1] = HEX[(byte & 15) as usize];
    }
    std::str::from_utf8(id).expect("the prefix and hex suffix are ASCII")
}

/// Keep the historical ID unless it exceeds the OpenAI/Azure 40-byte limit.
fn native_tool_call_id<'a>(
    response_id: &str,
    index: usize,
    buf: &'a mut [u8; MAX_TOOL_CALL_ID_LEN],
) -> &'a str {
    use std::io::Write as _;

    let digits = 1 + index.checked_ilog10().unwrap_or(0) as usize;
    let len = "call_".len() + response_id.len() + 1 + digits;
    if len > MAX_TOOL_CALL_ID_LEN {
        return compact_tool_call_id(response_id, index, buf);
    }
    let id = &mut buf[..len];
    write!(&mut *id, "call_{response_id}_{index}").expect("the ID has exactly len bytes");
    std::str::from_utf8(id).expect("the response ID and decimal suffix are UTF-8")
}

#[test]
fn native_tool_id_keeps_the_last_legacy_byte_before_hashing() {
    let mut buf = [0; MAX_TOOL_CALL_ID_LEN];
    let response = "abcdefghijklmnopqrstuvwxyzABCDEFG";
    assert_eq!(
        native_tool_call_id(response, 9, &mut buf),
        "call_abcdefghijklmnopqrstuvwxyzABCDEFG_9"
    );
    assert_eq!(
        native_tool_call_id(response, 10, &mut buf),
        "call_h-ember-61cd360f172752b4ba961f83"
    );
    assert_eq!(native_tool_call_id("é", 0, &mut buf), "call_é_0");
}

/// Move the parser's owned fields into the wire object; `json!(calls)`
/// would serialize the finished array into a second tree.
fn native_wire_calls(
    response_id: &str,
    calls: impl Iterator<Item = (String, String)>,
) -> serde_json::Value {
    use serde_json::Value;
    calls
        .enumerate()
        .map(|(index, (name, arguments))| {
            let mut buf = [0; MAX_TOOL_CALL_ID_LEN];
            Value::from_iter([
                (
                    "id",
                    native_tool_call_id(response_id, index, &mut buf).into(),
                ),
                ("type", "function".into()),
                (
                    "function",
                    Value::from_iter([("name", name), ("arguments", arguments)]),
                ),
            ])
        })
        .collect()
}

/// The argument value's own delimiters, one family each. A reasoning close
/// between an open and its close is text in the value, not the boundary.
const DSML_VALUE_OPENS: [&str; 2] = ["<｜DSML｜ parameter", "<｜DSML｜parameter"];
const DSML_VALUE_CLOSES: [&str; 2] = ["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];
const QWEN_VALUE_OPEN: &str = "<parameter=";
const QWEN_VALUE_CLOSE: &str = "</parameter>";
const GLM_VALUE_OPEN: &str = "<arg_value>";
const GLM_VALUE_CLOSE: &str = "</arg_value>";

/// Whether `close_at` lies inside a native argument value opened after the
/// first tool marker.
///
/// The scan repeats the parser's value nesting: a parameter (Qwen/DSML) or
/// `arg_value` (GLM) open enters the value and its close leaves it. Tags
/// written inside a value are balanced by that same depth, so a nested frame
/// opener is text in the value, not a later call. A prose close marker with no
/// open before it never changes the depth.
///
/// Markers the model quoted are text, not value structure: one inside a fence
/// or immediately after a backtick does not open or close a value. Bundle 15's
/// reasoning cites `<｜DSML｜ parameter` in an unclosed backtick span before its
/// real close; counting that open would move the boundary into the reasoning.
fn native_close_inside_value(text: &str, tool: usize, close_at: usize) -> bool {
    let prefix = text.get(tool..close_at).unwrap_or("");
    let bytes = prefix.as_bytes();
    let mut fence_scan_from = 0usize;
    let mut next_fence: Option<usize> = None;
    let mut fence_eof = false;
    let mut in_fence = false;
    let mut in_open_fence = |pos: usize| -> bool {
        loop {
            if let Some(at) = next_fence {
                if at < pos {
                    in_fence = !in_fence;
                    next_fence = None;
                } else {
                    return in_fence;
                }
            }
            if fence_eof || fence_scan_from >= pos {
                return in_fence;
            }
            match memchr::memmem::find(&bytes[fence_scan_from..], b"```") {
                Some(rel) => {
                    let at = fence_scan_from + rel;
                    let mut end = at + 3;
                    while bytes.get(end) == Some(&b'`') {
                        end += 1;
                    }
                    fence_scan_from = end;
                    next_fence = Some(at);
                }
                None => {
                    fence_eof = true;
                    return in_fence;
                }
            }
        }
    };
    let mut dsml = 0i32;
    let mut qwen = 0i32;
    let mut glm = 0i32;
    for pos in memchr::memchr_iter(b'<', bytes) {
        if (pos > 0 && bytes[pos - 1] == b'`') || in_open_fence(pos) {
            continue;
        }
        let rest = &prefix[pos..];
        if DSML_VALUE_OPENS
            .iter()
            .any(|marker| rest.starts_with(marker))
        {
            dsml += 1;
        } else if DSML_VALUE_CLOSES
            .iter()
            .any(|marker| rest.starts_with(marker))
        {
            dsml = (dsml - 1).max(0);
        } else if rest.starts_with(QWEN_VALUE_OPEN) {
            qwen += 1;
        } else if rest.starts_with(QWEN_VALUE_CLOSE) {
            qwen = (qwen - 1).max(0);
        } else if rest.starts_with(GLM_VALUE_OPEN) {
            glm += 1;
        } else if rest.starts_with(GLM_VALUE_CLOSE) {
            glm = (glm - 1).max(0);
        }
    }
    dsml > 0 || qwen > 0 || glm > 0
}

/// Whether a real close is a reasoning boundary on a native tool turn.
///
/// A close before the first tool marker is the preamble's boundary. A close
/// after it is a boundary unless a call begun before it has not finished: then
/// the close is text in that call's value. The grammar itself answers when a
/// `config` is available — an unclosed example parameter under an outer frame
/// that never opened an invoke is text, not a value, while a declared call's
/// open argument is a value. Without a config the text scan is the fallback.
#[cfg(test)]
pub(crate) fn native_close_is_boundary(
    text: &str,
    close: ember_core::reasoning::ReasoningClose,
    config: Option<&ember_core::tool_parser::ParserConfig>,
) -> bool {
    native_close_is_boundary_with(text, close, None, || config.cloned())
}

pub(super) fn native_close_is_boundary_with(
    text: &str,
    close: ember_core::reasoning::ReasoningClose,
    added: Option<&[std::ops::Range<usize>]>,
    config: impl FnOnce() -> Option<ember_core::tool_parser::ParserConfig>,
) -> bool {
    let Some(tool) = native_tool_marker_marked(text, added) else {
        return true;
    };
    if close.at < tool {
        return true;
    }
    if let Some(config) = config() {
        let mut parser = ember_core::tool_parser::NativeParser::new(config);
        let prefix = text.get(tool..close.at).unwrap_or("");
        let failed = match added {
            Some(spans) => parser
                .feed_coalesced_segments_into(marked_pieces(prefix, tool, spans), &mut Vec::new())
                .is_err(),
            None => parser.feed(prefix).is_err(),
        };
        if failed {
            // The prefix is not a parse; do not move the boundary off a real
            // close on the strength of a failed replay.
            return true;
        }
        return !parser.has_unfinished_call();
    }
    !native_close_inside_value(text, tool, close.at)
}

/// Whether the generated text has a real reasoning close that the native lane
/// may split on.
///
/// The close itself is [`ember_core::reasoning::reasoning_close_with_tokens`],
/// so a backtick citation or a closed-fence example does not move the
/// boundary; [`native_close_is_boundary`] then decides whether a native call
/// contains it.
#[cfg(test)]
pub(crate) fn native_close_splits(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &str,
    config: Option<&ember_core::tool_parser::ParserConfig>,
) -> bool {
    let added = ember_core::reasoning::added_close_offsets(tokenizer, ids);
    let Some(close) = ember_core::reasoning::reasoning_close_with_tokens(text, added.as_deref())
    else {
        return false;
    };
    native_close_is_boundary(text, close, config)
}

/// The markers a native family renders to open a tool frame. The preamble
/// publisher withholds a trailing prefix of these as well as of the close
/// markers, so a marker split across tokens is never published as reasoning.
pub(crate) const NATIVE_TOOL_MARKERS: [&str; 2] = ["<tool_call>", "<｜DSML｜"];

pub(crate) fn native_tool_marker(text: &str) -> Option<usize> {
    memchr::memchr_iter(b'<', text.as_bytes()).find(|&at| {
        let rest = &text[at..];
        NATIVE_TOOL_MARKERS
            .iter()
            .any(|marker| rest.starts_with(marker))
    })
}

pub(super) fn uses_dsml_provenance(
    config: &ember_core::tool_parser::ParserConfig,
    tokenizer: &ember_core::Tokenizer,
) -> bool {
    matches!(
        config.format,
        ember_core::tool_parser::NativeToolFormat::Dsml { .. }
    ) && tokenizer.has_dsml_provenance()
}

/// `at` is the start of the DSML marker after a plain '<'.
pub(super) fn dsml_marker_added(at: usize, added: &[std::ops::Range<usize>]) -> bool {
    let i = added.partition_point(|r| r.start < at);
    added
        .get(i)
        .is_some_and(|r| r.start == at && r.len() == "｜DSML｜".len())
        && (i == 0 || added[i - 1].end < at)
}

pub(super) fn native_tool_marker_marked(
    text: &str,
    added: Option<&[std::ops::Range<usize>]>,
) -> Option<usize> {
    match added {
        Some(spans) => {
            const DSML: &str = "｜DSML｜";
            let bytes = text.as_bytes();
            spans.iter().enumerate().find_map(|(i, r)| {
                if r.len() != DSML.len() || r.start == 0 || r.end > bytes.len() {
                    return None;
                }
                if i > 0 && spans[i - 1].end >= r.start {
                    return None;
                }
                let at = r.start - 1;
                (bytes[at] == b'<' && &bytes[r.start..r.end] == DSML.as_bytes()).then_some(at)
            })
        }
        None => native_tool_marker(text),
    }
}

/// `text` is a visible slice beginning at byte `start` in the full decode.
/// Stops, reasoning removal and publication boundaries may clip either end.
pub(super) fn marked_pieces<'a>(
    text: &'a str,
    start: usize,
    added: &'a [std::ops::Range<usize>],
) -> impl Iterator<Item = (&'a str, bool)> {
    let mut i = added.partition_point(|r| r.end <= start);
    let mut offset = 0;
    std::iter::from_fn(move || {
        if offset == text.len() {
            return None;
        }
        let (end, marked) = match added.get(i) {
            Some(r) if r.start <= start + offset => {
                i += 1;
                ((r.end - start).min(text.len()), true)
            }
            Some(r) => ((r.start - start).min(text.len()), false),
            None => (text.len(), false),
        };
        let part = &text[offset..end];
        offset = end;
        Some((part, marked))
    })
}

/// What the streaming parser published before the turn ended.
///
/// The same incremental parser the SSE lane fed is replayed over the buffered
/// answer, so the body's content and argument strings are exactly the bytes the
/// stream published: argument strings are JSON prefixes, not valid documents.
/// `None` when the parser refuses the text outright (for example a complete
/// frame with an unparseable attribute); that is malformed model output, not a
/// cap.
#[derive(Default)]
pub(crate) struct NativeCappedOutput {
    pub(crate) content: Option<String>,
    pub(crate) reasoning: Option<String>,
    pub(crate) calls: Vec<(String, String)>,
    layout: ToolItemLayout,
    /// The replay ended inside a tool frame. This is the reference API's
    /// `finish_reason: length` case, not a failure.
    pub(crate) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
}

pub(crate) fn native_capped_output(
    config: Arc<ember_core::tool_parser::ParserConfig>,
    answer: &str,
    origin: Option<(usize, &[std::ops::Range<usize>])>,
) -> Option<NativeCappedOutput> {
    use ember_core::tool_parser::{NativeAnomaly, NativeEvent, NativeParser};
    let mut parser = NativeParser::new(config);
    let mut events = Vec::new();
    match origin {
        Some((start, added)) => {
            parser.feed_coalesced_segments_into(marked_pieces(answer, start, added), &mut events)
        }
        None => parser.feed_coalesced_into(answer, &mut events),
    }
    .ok()?;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut content_index = None;
    let mut completed_calls = 0;
    for event in events {
        match event {
            NativeEvent::Content(piece) => {
                if content_index.is_none() && !piece.trim().is_empty() {
                    content_index = Some(calls.len());
                }
                content.push_str(&piece);
            }
            NativeEvent::Reasoning(piece) => reasoning.push_str(&piece),
            NativeEvent::ToolBegin { name, .. } => calls.push((name, String::new())),
            NativeEvent::ToolArguments { index, delta } => {
                if let Some(call) = calls.get_mut(index) {
                    call.1.push_str(&delta);
                }
            }
            NativeEvent::ToolEnd { .. } => completed_calls += 1,
        }
    }
    let anomaly = parser.anomaly().or_else(|| {
        parser
            .has_open_call()
            .then_some(NativeAnomaly::CappedIncompleteCall)
    });
    Some(NativeCappedOutput {
        content: (!content.is_empty()).then_some(content),
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        calls,
        layout: ToolItemLayout {
            content_index: content_index.unwrap_or(0),
            completed_calls,
        },
        anomaly,
    })
}

/// The reply for a tool frame the turn ended inside: the partial call the
/// stream published, with `finish_reason: length`.
///
/// `anomaly` overrides the replay's `CappedIncompleteCall` so the request log
/// can tell a token cap from the model's own stop.
fn native_partial_call_reply(
    capped: NativeCappedOutput,
    reasoning: Option<String>,
    response_id: &str,
    anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
) -> NativeReply {
    let NativeCappedOutput {
        content,
        reasoning: partial_reasoning,
        calls,
        layout,
        anomaly: parsed,
    } = capped;
    let reasoning = match (reasoning, partial_reasoning) {
        (Some(mut first), Some(second)) => {
            first.push_str(&second);
            Some(first)
        }
        (Some(first), None) => Some(first),
        (None, Some(second)) => Some(second),
        (None, None) => None,
    };
    let content = if calls.is_empty() {
        content
    } else {
        non_blank_content(content)
    };
    let text = content.clone().unwrap_or_default();
    let mut message = serde_json::Value::from_iter([
        ("role", serde_json::Value::from("assistant")),
        ("content", content.into()),
    ]);
    if let Some(r) = reasoning {
        message["reasoning_content"] = serde_json::Value::String(r);
    }
    let tool_calls_count = u32::try_from(calls.len()).unwrap_or(u32::MAX);
    let frame_markers = count_frame_markers(&text);
    if !calls.is_empty() {
        message["tool_calls"] = native_wire_calls(response_id, calls.into_iter());
    }
    NativeReply {
        finish: "length".into(),
        message,
        text,
        layout,
        anomaly: anomaly.or(parsed),
        tool_calls_count,
        frame_markers,
        reasoning_text: NativeReasoningText::InMessage,
    }
}

/// The request-log class for a passthrough tool-call mistake. These classes
/// are non-fatal: the turn's status is 200 and the body carries the call or
/// text the client can act on (`docs/997`).
pub(crate) fn native_anomaly_class(
    anomaly: ember_core::tool_parser::NativeAnomaly,
) -> &'static str {
    use ember_core::tool_parser::NativeAnomaly;
    match anomaly {
        NativeAnomaly::UnstructuredFrameAsText => "tool_frame_unstructured_as_text",
        NativeAnomaly::UndeclaredFrameAsText => "tool_frame_undeclared_as_text",
        NativeAnomaly::MalformedFrame => "native_tool_frame_malformed",
        NativeAnomaly::MalformedArguments => "native_tool_malformed",
        NativeAnomaly::CappedIncompleteCall => "native_tool_capped",
        NativeAnomaly::StoppedIncompleteCall => "native_tool_stopped_incomplete",
    }
}

/// What the client was sent on a turn whose native tool frame failed.
///
/// Derived from the rendered body, not from the anomaly, so the two cannot
/// disagree: a published call is `calls` even when the call was malformed or
/// named an undeclared tool; a text answer whose content carries a frame
/// opener is `text_with_frames`; any other text is `text`. A typed terminal
/// refusal has no body and is logged as `error` by its own seam.
pub(crate) fn native_frame_outcome(tool_calls: u32, frame_markers: u32) -> &'static str {
    if tool_calls > 0 {
        "calls"
    } else if frame_markers > 0 {
        "text_with_frames"
    } else {
        "text"
    }
}

/// The assistant content the client received from a rendered reply body.
/// Only chat and tool-enabled Responses turns can carry native frames.
pub(crate) fn reply_content(resp: &serde_json::Value) -> &str {
    resp.get("choices")
        .and_then(|choices| choices.get(0))
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            if resp["tools"].as_array()?.is_empty() {
                return None;
            }
            let message = resp["output"]
                .as_array()?
                .iter()
                .find(|item| item["type"] == "message")?;
            message["content"][0]["text"].as_str()
        })
        .unwrap_or_default()
}

/// Count native tool-frame opening markers in an assistant content slice.
pub(crate) fn count_frame_markers(content: &str) -> u32 {
    let total = memchr::memchr_iter(b'<', content.as_bytes())
        .filter(|&at| {
            let rest = &content[at..];
            NATIVE_TOOL_MARKERS
                .iter()
                .any(|marker| rest.starts_with(marker))
        })
        .count();
    u32::try_from(total).unwrap_or(u32::MAX)
}

/// Native tool-frame opening markers in the reply's assistant content. A
/// count, so the request log can report it without copying the text.
pub(crate) fn reply_frame_markers(resp: &serde_json::Value) -> u32 {
    count_frame_markers(reply_content(resp))
}

/// Content a tool-call reply may publish: a whitespace-only turn is not prose,
/// so it becomes `null` (OpenAI's no-text call shape) instead of a blank
/// string. Non-whitespace content is returned untouched, including its own
/// trailing whitespace.
fn non_blank_content(content: Option<String>) -> Option<String> {
    content.filter(|text| !text.trim().is_empty())
}

/// The answer a malformed model frame is published as: the raw text, a normal
/// finish, no call, and the anomaly that names the model's mistake. The
/// reference parser rejects the frame; the API's `arguments` note makes the
/// client the validator, so the turn is an answer and never a server error
/// (`docs/107` §6, `docs/997`).
fn native_text_reply(
    answer: &str,
    reasoning: Option<String>,
    finish: &str,
    anomaly: ember_core::tool_parser::NativeAnomaly,
) -> NativeReply {
    let content = non_blank_content((!answer.is_empty()).then(|| answer.to_owned()));
    let text = content.clone().unwrap_or_default();
    let frame_markers = count_frame_markers(&text);
    let mut message = serde_json::json!({
        "role": "assistant",
        "content": content
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null),
    });
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = serde_json::Value::String(reasoning);
    }
    NativeReply {
        finish: finish.to_owned(),
        message,
        text,
        layout: ToolItemLayout::default(),
        anomaly: Some(anomaly),
        tool_calls_count: 0,
        frame_markers,
        reasoning_text: NativeReasoningText::InMessage,
    }
}

/// The order and completion boundaries that chat's flat message does not encode.
#[derive(Clone, Copy, Default)]
pub(super) struct ToolItemLayout {
    pub(super) content_index: usize,
    pub(super) completed_calls: usize,
}

/// Where a [`NativeReply`]'s reasoning text lives for usage token counting.
/// On the streaming SSE-tail fast path, `message["reasoning_content"]` is not
/// materialized, so `Base` borrows the caller's preamble slice with zero copy.
pub(super) enum NativeReasoningText {
    InMessage,
    None,
    Base,
    Owned(String),
}

/// The buffered shape of a native-family tool reply, plus the passthrough
/// mistake the request log must name.
pub(crate) struct NativeReply {
    pub(crate) finish: String,
    pub(crate) message: serde_json::Value,
    pub(crate) text: String,
    pub(super) layout: ToolItemLayout,
    /// A model tool-call mistake the reply passed through. The client sees the
    /// call or text with a normal finish reason; the request log records it.
    pub(crate) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    pub(super) tool_calls_count: u32,
    pub(super) frame_markers: u32,
    pub(super) reasoning_text: NativeReasoningText,
}

/// One native-family tool reply. This is a pure function of the request and the
/// generated answer: it is what both the buffered body and the streaming tail
/// derive, so the two cannot disagree about calls, content or finish reason.
///
/// `answer` has already had the reasoning block and a client stop cut applied.
/// `frame` is how the rendered prompt framed the tool choice
/// ([`super::chat::native_choice_frame`]); with a forced call block `answer`
/// starts inside it.
/// A complete call survives a user stop (`stop`) or token cap (`length`); a
/// natural end reports `tool_calls`. An undeclared name under `auto` is the
/// frame as text with a normal finish; an argument value that is not valid
/// JSON is kept as its raw string; a cap inside a frame keeps the partial call
/// and reports `length`. A declared frame that breaks the grammar is a typed
/// `500` [`NativeToolRefusal`], and a forced choice the output did not satisfy
/// keeps its `422`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_tool_reply_observed(
    chat: &crate::chat_frontend::ChatFrontend,
    req: &serde_json::Value,
    answer: &str,
    reasoning: Option<String>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
    frame: ChoiceFrame,
) -> Result<Option<NativeReply>> {
    let Some(native_plan) = crate::grammar_serve::tool_plan(req)
        .ok()
        .flatten()
        .filter(|plan| plan.constraining())
        .and_then(|plan| chat.native_format().map(|format| (plan, format)))
    else {
        return Ok(None);
    };
    let (plan, format) = native_plan;
    let config = native_parser_config(&plan, format, frame);
    native_tool_reply_with_config(
        chat,
        Arc::new(config),
        answer,
        None,
        reasoning,
        stopped_by_id,
        stopped_by_string,
        response_id,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_tool_reply_with_config(
    chat: &crate::chat_frontend::ChatFrontend,
    config: Arc<ember_core::tool_parser::ParserConfig>,
    answer: &str,
    origin: Option<(usize, &[std::ops::Range<usize>])>,
    reasoning: Option<String>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
) -> Result<Option<NativeReply>> {
    native_tool_reply_inner(
        chat,
        config,
        answer,
        origin,
        reasoning.as_deref(),
        stopped_by_id,
        stopped_by_string,
        response_id,
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn native_tool_reply_inner(
    chat: &crate::chat_frontend::ChatFrontend,
    config: Arc<ember_core::tool_parser::ParserConfig>,
    answer: &str,
    origin: Option<(usize, &[std::ops::Range<usize>])>,
    base_reasoning: Option<&str>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
    pre_parsed: Option<ember_core::tool_parser::NativeParser>,
    omit_unused_body_for_sse: bool,
    tool_streamed: bool,
) -> Result<Option<NativeReply>> {
    if let Some(refusal) = chat.refusal() {
        return Err(anyhow::Error::new(refusal.clone()));
    }
    let base_finish = if stopped_by_id || stopped_by_string {
        "stop"
    } else {
        "length"
    };
    let forced = config.require_call || config.selected_tool.is_some();
    let parsed = match pre_parsed {
        Some(parser) => parser.finish(),
        None => match origin {
            Some((start, added)) => ember_core::tool_parser::parse_native_pieces(
                Arc::clone(&config),
                marked_pieces(answer, start, added),
            ),
            None => ember_core::tool_parser::parse_native(Arc::clone(&config), answer),
        },
    };
    let outcome = match parsed {
        Ok(output) => output,
        Err(error) => {
            // The token cap and the model's own stop/EOS inside an emitted
            // call are the same wire shape: the stream already published the
            // call prefix, and a started stream cannot be retried. The body
            // carries that partial call with `length` (the truncation signal)
            // and never a fabricated argument. A structural refusal of a
            // declared frame keeps its retryable 500 below; a forced choice
            // keeps its 422.
            let stopped_incomplete = error.is_incomplete() && !forced && base_finish == "stop";
            if (base_finish == "length" && !error.is_duplicate_parameter()) || stopped_incomplete {
                let anomaly = stopped_incomplete
                    .then_some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall);
                // Replay only the failed parse, under the same admitted grammar.
                if let Some(output) = native_capped_output(config, answer, origin)
                    .filter(|output| !stopped_incomplete || !output.calls.is_empty())
                {
                    return Ok(Some(native_partial_call_reply(
                        output,
                        base_reasoning.map(str::to_owned),
                        response_id,
                        anomaly,
                    )));
                }
                if base_finish == "length" {
                    return Ok(Some(native_text_reply(
                        answer,
                        base_reasoning.map(str::to_owned),
                        "length",
                        ember_core::tool_parser::NativeAnomaly::MalformedFrame,
                    )));
                }
                // A stopped opener without a published call is still a refusal.
            }
            // A malformed frame naming a declared tool is a failed tool call,
            // not an answer. Text plus `stop` would be indistinguishable from a
            // final answer and ends an agent loop; the reference engine answers
            // it with a 500, which omp retries (`docs/1147`). A forced
            // `tool_choice` keeps its request-contract 422.
            let mut refusal = if error.is_frame_refusal() && !forced {
                NativeToolRefusal::frame(error.message.clone())
            } else {
                NativeToolRefusal::parse(&error.message)
            };
            refusal.raw_completion = Some(answer.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
    };
    let frame_markers = count_frame_markers(outcome.content.as_deref().unwrap_or(""));
    let tool_calls_count = u32::try_from(outcome.calls.len()).unwrap_or(u32::MAX);
    if omit_unused_body_for_sse {
        if outcome.calls.is_empty() && base_finish != "length" && forced {
            let mut refusal = NativeToolRefusal::unsatisfied();
            refusal.raw_completion = Some(answer.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        let finish = if outcome.calls.is_empty() {
            base_finish
        } else {
            "tool_calls"
        };
        let reasoning_text = match (base_reasoning, outcome.reasoning) {
            (Some(first), Some(second)) => {
                let mut combined = String::with_capacity(first.len() + second.len());
                combined.push_str(first);
                combined.push_str(&second);
                NativeReasoningText::Owned(combined)
            }
            (Some(_), None) => NativeReasoningText::Base,
            (None, Some(second)) => NativeReasoningText::Owned(second),
            (None, None) => NativeReasoningText::None,
        };
        let message = if !outcome.calls.is_empty() && !tool_streamed {
            let calls = outcome
                .calls
                .into_iter()
                .map(|call| (call.name, call.arguments));
            serde_json::Value::from_iter([("tool_calls", native_wire_calls(response_id, calls))])
        } else {
            serde_json::Value::Null
        };
        return Ok(Some(NativeReply {
            finish: finish.into(),
            message,
            text: String::new(),
            layout: ToolItemLayout {
                content_index: outcome.content_index,
                completed_calls: tool_calls_count as usize,
            },
            anomaly: outcome.anomaly,
            tool_calls_count,
            frame_markers,
            reasoning_text,
        }));
    }
    // The parser is the authority for an unclosed leading `<think>`: its
    // reasoning channel carries bytes `split_answer` cannot attribute without a
    // close marker. A leading split and an explicit think in the answer can both
    // be present; SSE publishes both in order, so concatenate them here.
    let reasoning = match (base_reasoning, outcome.reasoning) {
        (Some(first), Some(second)) => {
            let mut combined = String::with_capacity(first.len() + second.len());
            combined.push_str(first);
            combined.push_str(&second);
            Some(combined)
        }
        (Some(first), None) => Some(first.to_owned()),
        (None, Some(second)) => Some(second),
        (None, None) => None,
    };
    if outcome.calls.is_empty() {
        if base_finish == "length" {
            // A prose answer cut by the token cap is the answer, not an empty
            // body: the stream has already published these bytes.
            let content = outcome.content.unwrap_or_default();
            let mut message = serde_json::Value::from_iter([
                ("role", serde_json::Value::from("assistant")),
                ("content", serde_json::Value::String(content.clone())),
            ]);
            if let Some(r) = reasoning {
                message["reasoning_content"] = serde_json::Value::String(r);
            }
            return Ok(Some(NativeReply {
                finish: "length".into(),
                message,
                text: content,
                layout: ToolItemLayout::default(),
                anomaly: outcome.anomaly,
                tool_calls_count: 0,
                frame_markers,
                reasoning_text: NativeReasoningText::InMessage,
            }));
        }
        if forced {
            let mut refusal = NativeToolRefusal::unsatisfied();
            refusal.raw_completion = Some(answer.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        let content = outcome.content.unwrap_or_default();
        let mut message = serde_json::Value::from_iter([
            ("role", serde_json::Value::from("assistant")),
            ("content", serde_json::Value::String(content.clone())),
        ]);
        if let Some(r) = reasoning {
            message["reasoning_content"] = serde_json::Value::String(r);
        }
        return Ok(Some(NativeReply {
            finish: base_finish.into(),
            message,
            text: content,
            layout: ToolItemLayout::default(),
            anomaly: outcome.anomaly,
            tool_calls_count: 0,
            frame_markers,
            reasoning_text: NativeReasoningText::InMessage,
        }));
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
    let completed_calls = outcome.calls.len();
    let calls = outcome
        .calls
        .into_iter()
        .map(|call| (call.name, call.arguments));
    let mut message = serde_json::Value::from_iter([
        ("role", "assistant".into()),
        ("content", content),
        ("tool_calls", native_wire_calls(response_id, calls)),
    ]);
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = serde_json::Value::String(reasoning);
    }
    Ok(Some(NativeReply {
        finish: finish.into(),
        message,
        text: String::new(),
        layout: ToolItemLayout {
            content_index: outcome.content_index,
            completed_calls,
        },
        anomaly: outcome.anomaly,
        tool_calls_count,
        frame_markers,
        reasoning_text: NativeReasoningText::InMessage,
    }))
}

/// The pre-observation test form of [`native_tool_reply`]. Production callers
/// use the reply's anomaly; the older native tests compare its three wire
/// fields.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_tool_reply(
    chat: &crate::chat_frontend::ChatFrontend,
    req: &serde_json::Value,
    answer: &str,
    reasoning: Option<String>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
    frame: ChoiceFrame,
) -> Result<Option<(String, serde_json::Value, String)>> {
    native_tool_reply_observed(
        chat,
        req,
        answer,
        reasoning,
        stopped_by_id,
        stopped_by_string,
        response_id,
        frame,
    )
    .map(|reply| reply.map(|reply| (reply.finish, reply.message, reply.text)))
}

/// Per-request incremental projection cursors for the single-request native
/// streaming path. Boxed inside `Option` on [`NativeStream`] so batch lanes
/// (which already own `Live::publication`) pay only an 8-byte `None`.
pub(super) struct SingleNativeCursors {
    pub(super) publication: PublicationState,
    pub(super) stops: Vec<String>,
    /// Single-request writes are synchronous: the next publication can reuse
    /// the bytes after `write_all` returns, without a batch writer's pool.
    frame: Vec<u8>,
}

/// One native tool-call lane's incremental parser and the bytes already fed to
/// it. The parser owns its own partial marker/value buffers, so a cancelled or
/// reused lane cannot leak state into a sibling.
pub(crate) struct NativeStream {
    pub(crate) parser: ember_core::tool_parser::NativeParser,
    /// Space for one feed's events; no event survives its publication.
    events: Vec<ember_core::tool_parser::NativeEvent>,
    pub(crate) mask: Option<Box<mtp::packed_mask::MaskLane>>,
    pub(crate) id_prefix: String,
    /// Absolute offset into the lane's visible text already fed to the parser.
    /// The parser's input starts where the first marker decided it, which can
    /// move forward once (past `</think>`, or to a tool marker that arrived
    /// before it); this cursor never moves back.
    pub(crate) fed: usize,
    /// First visible byte offset fed into `parser`, if any non-empty slice was
    /// fed. Paired with `fed` to verify exact range parity at finish time.
    parse_start: Option<usize>,
    /// Provenance mode (`view.added.is_some()`) used for every slice fed into
    /// `parser`.
    fed_provenance: Option<bool>,
    /// True once `finalizing` ran `flush_final_text` cleanly on `parser`.
    flushed_final: bool,
    /// False once `parser` errored, skipped a gap, switched provenance, fed
    /// past finalization, or was already consumed by finish-time reuse.
    reusable: bool,
    /// Reasoning bytes already published, counted from the region's `skip`.
    /// The prompt-opened preamble is published as it arrives, so this is a
    /// prefix length, not a flag.
    pub(crate) reasoning_sent: usize,
    /// Whether a tool frame has begun; the tail must then not re-publish the
    /// calls as one terminal blob.
    pub(crate) saw_tool: bool,
    /// Whitespace-only content bytes held back until the turn shows whether
    /// they are prose. The buffered body concatenates every content run around
    /// the calls and is `null` only when all of it is whitespace, so the hold
    /// is released as soon as non-whitespace content arrives (before or after
    /// a call) and dropped only when a call turn ends without any.
    pub(crate) content_pending: String,
    /// Whether a non-whitespace content piece has been published. A call turn
    /// that finalizes with this still false has `content: null` in the buffered
    /// body, so the held run is dropped.
    pub(crate) content_started: bool,
    /// The request forced `tool_choice: required` or a named call. A frame
    /// refusal then fails the contract (422); on `auto` it is an answer.
    pub(crate) forced_choice: bool,
    /// The token budget ended the turn. A cap inside a frame keeps the partial
    /// call (`length`); it is not the EOS frame refusal that becomes content.
    pub(crate) capped: bool,
    /// The latched reasoning-close decision: whether a call begun before the
    /// close was still unfinished (so the close is text in its value). The
    /// close and the bytes before it are fixed, so the projection asks the
    /// grammar once instead of reparsing the prefix on every publication.
    pub(crate) close_split: Option<bool>,
    /// Lazy incremental cursors for [`stream_single_request_native`], avoiding
    /// whole-prefix re-decode and rescan on every published token.
    single_cursors: Option<Box<SingleNativeCursors>>,
    /// Per-step speculative/SA-tail token provenance, allocated only when
    /// `Serving::capture` is active (`--dogfood-failures` / `--request-log`).
    pub(crate) provenance: Option<Box<crate::dogfood::TokenProvenanceLog>>,
}

impl NativeStream {
    #[cfg(test)]
    pub(super) fn for_admission(
        config: Arc<ember_core::tool_parser::ParserConfig>,
        id_prefix: &str,
        reasoning: bool,
        packed: bool,
        eos: &[u32],
        stops: &[Vec<u32>],
    ) -> Self {
        let mask = if packed {
            mtp::packed_mask::MaskLane::new(&config, reasoning, eos, stops)
        } else {
            None
        };
        let mut stream = Self::new(config, id_prefix);
        stream.mask = mask;
        stream
    }

    pub(crate) fn new(
        config: impl Into<Arc<ember_core::tool_parser::ParserConfig>>,
        id_prefix: impl Into<String>,
    ) -> Self {
        let config = config.into();
        let forced_choice = config.require_call || config.selected_tool.is_some();
        Self {
            parser: ember_core::tool_parser::NativeParser::new(config),
            events: Vec::new(),
            mask: None,
            id_prefix: id_prefix.into(),
            fed: 0,
            parse_start: None,
            fed_provenance: None,
            flushed_final: false,
            reusable: true,
            reasoning_sent: 0,
            saw_tool: false,
            content_pending: String::new(),
            content_started: false,
            forced_choice,
            capped: false,
            close_split: None,
            single_cursors: None,
            provenance: None,
        }
    }

    /// Allocate the per-lane speculative/SA-tail provenance log when failure
    /// capture is active (`Serving::capture.is_some()`).
    pub(crate) fn arm_provenance(&mut self) {
        if self.provenance.is_none() {
            self.provenance = Some(Box::new(crate::dogfood::TokenProvenanceLog::new(
                self.mask.is_some(),
            )));
        }
    }

    /// Whether this lane carries an incremental DSML sampling mask and whether
    /// it is still active (`Some(true)`), retired (`Some(false)`), or absent (`None`).
    #[inline]
    pub(crate) fn mask_active(&self) -> Option<bool> {
        self.mask
            .as_deref()
            .map(mtp::packed_mask::MaskLane::is_active)
    }

    /// Take the already-fed, flushed incremental parser for O(1) finish when it
    /// processed the exact `start..end` slice with matching `provenance` and
    /// `config`. Replaces `self.parser` with a fresh empty parser and clears
    /// `reusable` so any subsequent finish falls back cleanly to a cold parse.
    pub(super) fn take_reusable_parser(
        &mut self,
        config: &Arc<ember_core::tool_parser::ParserConfig>,
        start: usize,
        end: usize,
        provenance: bool,
    ) -> Option<ember_core::tool_parser::NativeParser> {
        if !self.reusable || !self.flushed_final {
            return None;
        }
        if !std::ptr::eq(self.parser.config(), config.as_ref()) {
            return None;
        }
        let range_matches = match self.parse_start {
            None => start == end && self.fed == 0,
            Some(ps) => ps == start && self.fed == end && self.fed_provenance == Some(provenance),
        };
        if !range_matches {
            return None;
        }
        self.reusable = false;
        Some(std::mem::replace(
            &mut self.parser,
            ember_core::tool_parser::NativeParser::new(Arc::clone(config)),
        ))
    }

    pub(super) fn take_single_cursors(&mut self) -> Option<Box<SingleNativeCursors>> {
        self.single_cursors.take()
    }

    pub(super) fn restore_single_cursors(&mut self, cursors: Option<Box<SingleNativeCursors>>) {
        self.single_cursors = cursors;
    }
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
    if let Some(native) = live.native.as_mut() {
        native.capped = live.generated as u32 >= live.budget;
    }
    let usage = live.chat_stream_usage();
    if live.publication.cached_stops.is_none() {
        live.publication.cached_stops = Some(stop_strings(&live.req));
    }
    let provenance = live
        .native
        .as_ref()
        .is_some_and(|native| uses_dsml_provenance(native.parser.config(), tokenizer));
    let mut frame = live.sink.frame();
    let result = {
        let Live {
            native,
            sent_role,
            chunk,
            reply,
            out,
            reasoning_expected,
            publication,
            sink,
            chat_group,
            ..
        } = live;
        let PublicationState {
            visible,
            tool,
            answer,
            trimmed,
            stops: stop_cursor,
            cached_head,
            cached_stops,
            ..
        } = publication;
        if provenance {
            visible.ingest_native(tokenizer, out, finalizing)?;
        } else {
            visible.ingest_with_ends::<false>(tokenizer, out, finalizing)?;
        }
        let stops: &[String] = cached_stops.as_deref().unwrap_or(&[]);
        let text = visible.text();
        let tracked_closes = provenance
            .then(|| visible.tracked_close_offsets())
            .flatten();
        let (native_config, close_split) = match native.as_mut() {
            Some(native) => (Some(native.parser.config()), Some(&mut native.close_split)),
            None => (None, None),
        };
        let view = native_view_with_closes(
            tool,
            answer,
            trimmed,
            stop_cursor,
            tokenizer,
            out,
            text,
            provenance.then_some(visible.added.as_slice()),
            tracked_closes,
            stops,
            *reasoning_expected,
            finalizing,
            native_config,
            close_split,
        )?;
        let Some(native) = native.as_mut() else {
            sink.recycle_frame(frame);
            return Ok(());
        };
        let wire = match reply {
            LaneReply::Responses { plan, stream } => {
                NativeWire::Responses(stream.get_or_insert_with(|| plan.stream(&chunk.model)))
            }
            _ => match chat_group.as_ref() {
                Some(choice) => NativeWire::ChatChoice(choice.index, chunk, cached_head),
                None => NativeWire::ChatCached(chunk, cached_head),
            },
        };
        stream_native_sse_into(
            &mut frame, stops, native, sent_role, wire, finalizing, view, usage,
        )
    };
    // Frames built before a parser error are this lane's published prefix; send
    // them before the lane-local failure is recorded, exactly as the direct
    // writer did.
    let route = if matches!(live.reply, LaneReply::Responses { .. }) {
        LaneReplyRoute::ProtocolDelta
    } else {
        LaneReplyRoute::ChatDelta
    };
    if frame.is_empty() {
        live.sink.recycle_frame(frame);
    } else if live.sink.send_frame(route, frame).is_err() {
        return Err(client_gone());
    } else if let Some(usage) = usage {
        live.note_chat_usage(usage);
    }
    if let Err(mut error) = result {
        if remember_refusing_prefix(&mut error, &live.out) {
            // One lane's model output is not a wave-wide failure. Fail this
            // lane and let `finish_lane` answer it while its siblings decode.
            live.failure = Some(error);
            live.done = true;
        } else {
            return Err(error);
        }
    }
    Ok(())
}

/// Once this sink returns, its caller does not necessarily own this prefix.
fn remember_refusing_prefix(error: &mut anyhow::Error, ids: &[u32]) -> bool {
    let Some(refusal) = error.downcast_mut::<NativeToolRefusal>() else {
        return false;
    };
    refusal.generated_token_ids = Some(ids.into());
    true
}

/// The single-request sink's native branch. `handle()` calls this before the
/// generic visible-text transform: it must not decode the answer itself, or the
/// raw `<tool_call>` bytes would leak as content and the call would be repeated
/// as one terminal blob. The bool says whether the native sink owned the
/// publication.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_single_request_native<'a>(
    writer: &mut dyn std::io::Write,
    req: &serde_json::Value,
    ids: &[u32],
    tool: bool,
    native_stream: &mut Option<NativeStream>,
    reasoning_expected: bool,
    sent_role: &mut bool,
    wire: impl Into<NativeWire<'a>>,
    tokenizer: &ember_core::Tokenizer,
    finalizing: bool,
    capped: bool,
    saw_tool: &mut bool,
    usage: Option<ChatUsage>,
) -> Result<bool> {
    if tool {
        // A legacy JSON-grammar call is published once by the tail. It never
        // owns a native lane, so the generic sink's suppression stays intact.
        return Ok(false);
    }
    let Some(native) = native_stream.as_mut() else {
        return Ok(false);
    };
    let mut cursors = native.single_cursors.take().unwrap_or_else(|| {
        Box::new(SingleNativeCursors {
            publication: PublicationState::default(),
            stops: stop_strings(req),
            frame: Vec::new(),
        })
    });
    let step_result = (|| -> Result<()> {
        let provenance = uses_dsml_provenance(native.parser.config(), tokenizer);
        let PublicationState {
            visible,
            tool,
            answer,
            trimmed,
            stops: stop_cursor,
            cached_head,
            ..
        } = &mut cursors.publication;
        if provenance {
            visible.ingest_native(tokenizer, ids, finalizing)?;
        } else {
            visible.ingest_with_ends::<false>(tokenizer, ids, finalizing)?;
        }
        let text = visible.text();
        let tracked_closes = provenance
            .then(|| visible.tracked_close_offsets())
            .flatten();
        let view = native_view_with_closes(
            tool,
            answer,
            trimmed,
            stop_cursor,
            tokenizer,
            ids,
            text,
            provenance.then_some(visible.added.as_slice()),
            tracked_closes,
            &cursors.stops,
            reasoning_expected,
            finalizing,
            Some(native.parser.config()),
            Some(&mut native.close_split),
        )?;
        native.capped = capped;
        // A forced-choice refusal stays typed: the caller writes one terminal
        // frame from it, the same 422 the batch lane answers. A malformed frame is
        // recovered inside `stream_native_sse_into` as content.
        cursors.frame.clear();
        let wire = match wire.into() {
            NativeWire::Chat(chunk) => NativeWire::ChatCached(chunk, cached_head),
            other => other,
        };
        let result = stream_native_sse_into(
            &mut cursors.frame,
            &cursors.stops,
            native,
            sent_role,
            wire,
            finalizing,
            view,
            usage,
        );
        if !cursors.frame.is_empty() {
            writer
                .write_all(&cursors.frame)
                .and_then(|()| writer.flush())
                .map_err(|_| client_gone())?;
        }
        result
    })();
    native.single_cursors = Some(cursors);
    if let Err(mut error) = step_result {
        remember_refusing_prefix(&mut error, ids);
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
    added: Option<&'a [std::ops::Range<usize>]>,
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
    tool: &mut NativePreambleScan,
    answer: &mut AnswerTrack,
    trimmed: &mut TrimmedText,
    stop: &mut StopCursor,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    added: Option<&'a [std::ops::Range<usize>]>,
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
    config: Option<&ember_core::tool_parser::ParserConfig>,
    close_split: Option<&mut Option<bool>>,
) -> Result<NativeView<'a>> {
    native_view_with_closes(
        tool,
        answer,
        trimmed,
        stop,
        tokenizer,
        ids,
        text,
        added,
        None,
        stops,
        reasoning_expected,
        finalizing,
        config,
        close_split,
    )
}

#[allow(clippy::too_many_arguments)]
fn native_view_with_closes<'a>(
    tool: &mut NativePreambleScan,
    answer: &mut AnswerTrack,
    trimmed: &mut TrimmedText,
    stop: &mut StopCursor,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    added: Option<&'a [std::ops::Range<usize>]>,
    precomputed_closes: Option<&[usize]>,
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
    config: Option<&ember_core::tool_parser::ParserConfig>,
    close_split: Option<&mut Option<bool>>,
) -> Result<NativeView<'a>> {
    let mut reasoning_skip = 0usize;
    let mut reasoning_end = 0usize;
    let mut parse_from = 0usize;
    let mut base = 0usize;
    let state = if reasoning_expected {
        let state =
            answer.update_with_closes(tokenizer, ids, text, finalizing, precomputed_closes)?;
        let answer_start = state.start.min(text.len());
        // A completed reasoning close ends the projection only when no native
        // call contains it: the parser starts after a boundary, but a close
        // inside a call's argument keeps the parser at the first tool marker,
        // because the argument bytes before the close must not be skipped. The
        // close is the shared `reasoning::CloseScan`; the containment rule is
        // `native_close_is_boundary`.
        let close_splits = || {
            state.marker.is_none_or(|(at, len)| {
                native_close_is_boundary_with(
                    text,
                    ember_core::reasoning::ReasoningClose { at, len },
                    added,
                    || config.cloned(),
                )
            })
        };
        let splits = state.marker_seen
            && close_split.map_or_else(close_splits, |cache| {
                *cache.get_or_insert_with(close_splits)
            });
        // After a real reasoning boundary, neither a tool opener nor a partial
        // marker can move the preamble. The parser now owns those bytes.
        let (tool, held) = if splits {
            (None, 0)
        } else {
            tool.update(text, added)
        };
        parse_from = if let Some(tool) = tool {
            tool
        } else if splits {
            answer_start
        } else {
            text.len()
        };
        // The stop cut follows the answer boundary. While no marker has
        // completed the base stays 0, so a stop found in the preamble cannot
        // cut the answer `parse_from` later names without the rescan that an
        // advancing base performs.
        base = if tool.is_some() || splits {
            parse_from
        } else {
            0
        };
        Some((state, tool, held))
    } else {
        None
    };
    let stop_cut = stop.cut(text, stops, base);
    if let Some((state, tool, held)) = state {
        let region = reasoning_region(
            text,
            state,
            trimmed,
            answer.channel_open,
            finalizing,
            held,
            tool,
            stop_cut.unwrap_or(text.len()),
        );
        reasoning_skip = region.skip;
        reasoning_end = region.end;
    }
    Ok(NativeView {
        text,
        added,
        thinking: reasoning_expected,
        reasoning_skip,
        reasoning_end,
        parse_from,
        stop_cut,
    })
}

/// The whole-decode native projection oracle (retained for parity tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_view_full<'a>(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
    added: Option<&'a [std::ops::Range<usize>]>,
    stops: &[String],
    reasoning_expected: bool,
    finalizing: bool,
    config: Option<&ember_core::tool_parser::ParserConfig>,
    close_split: Option<&mut Option<bool>>,
) -> Result<NativeView<'a>> {
    let text = if finalizing {
        text
    } else {
        text.strip_suffix('\u{FFFD}').unwrap_or(text)
    };
    let tool_at = native_tool_marker_marked(text, added);
    let mut reasoning_skip = 0usize;
    let mut reasoning_end = 0usize;
    let mut parse_from = 0usize;
    let mut base = 0usize;
    let state = if reasoning_expected {
        let (start, marker_seen, close) = answer_content_state_with_close(tokenizer, ids)?;
        let answer_start = start.min(text.len());
        let trimmed = TrimmedText::default();
        let channel_open = tokenizer
            .special_id("<|channel>")
            .is_some_and(|open| ids.contains(&open));
        // The buffered split and `AnswerTrack` name the same close; the
        // whole-decode view reuses its byte range. A close inside a native
        // call's argument is not a boundary: the parser starts at the first
        // tool marker and keeps the argument whole.
        let close_splits = || {
            close.is_none_or(|close| {
                native_close_is_boundary_with(text, close, added, || config.cloned())
            })
        };
        let splits = marker_seen
            && close_split.map_or_else(close_splits, |cache| {
                *cache.get_or_insert_with(close_splits)
            });
        let marker = close.map(|close| (close.at, close.len));
        let tool = if splits { None } else { tool_at };
        let state = AnswerState {
            start: answer_start,
            marker_seen,
            marker,
            pending_close: None,
        };
        parse_from = if let Some(tool) = tool {
            tool
        } else if splits {
            answer_start
        } else {
            text.len()
        };
        base = if tool.is_some() || splits {
            parse_from
        } else {
            0
        };
        Some((state, trimmed, channel_open, tool))
    } else {
        None
    };
    let stop_cut = cut_at_stop(stops, text.get(base..).unwrap_or("")).map(|cut| base + cut.len());
    if let Some((state, trimmed, channel_open, tool)) = state {
        let region = reasoning_region(
            text,
            state,
            &trimmed,
            channel_open,
            finalizing,
            if added.is_some() {
                partial_marker_prefix_len(text)
            } else {
                held_native_preamble(text)
            },
            tool,
            stop_cut.unwrap_or(text.len()),
        );
        reasoning_skip = region.skip;
        reasoning_end = region.end;
    }
    Ok(NativeView {
        text,
        added,
        thinking: reasoning_expected,
        reasoning_skip,
        reasoning_end,
        parse_from,
        stop_cut,
    })
}

pub(crate) enum NativeWire<'a> {
    Chat(&'a ChunkMeta),
    ChatCached(&'a ChunkMeta, &'a mut super::wire::CachedChunkHead),
    ChatChoice(usize, &'a ChunkMeta, &'a mut super::wire::CachedChunkHead),
    Responses(&'a mut ResponsesStream),
}

impl<'a> From<&'a ChunkMeta> for NativeWire<'a> {
    fn from(chunk: &'a ChunkMeta) -> Self {
        Self::Chat(chunk)
    }
}

impl NativeWire<'_> {
    #[inline]
    fn is_chat(&self) -> bool {
        matches!(
            self,
            Self::Chat(_) | Self::ChatCached(_, _) | Self::ChatChoice(_, _, _)
        )
    }

    #[inline]
    fn write_chat_role_if_needed(
        &mut self,
        out: &mut Vec<u8>,
        sent_role: &mut bool,
        usage: Option<ChatUsage>,
    ) -> Result<()> {
        if *sent_role {
            return Ok(());
        }
        match self {
            Self::Chat(chunk) => write_sse_delta_into(out, "", chunk, true, None, usage)?,
            Self::ChatCached(chunk, cached) => {
                super::wire::write_sse_delta_with_cached_head_into::<serde_json::Value>(
                    out, cached, "", chunk, true, None, usage,
                )?;
            }
            Self::ChatChoice(choice_index, chunk, cached) => {
                super::wire::write_chat_choice_delta_with_cached_head_into(
                    out,
                    cached,
                    chunk,
                    *choice_index,
                    "content",
                    "",
                    true,
                    usage,
                );
            }
            Self::Responses(_) => return Ok(()),
        }
        *sent_role = true;
        Ok(())
    }

    #[inline]
    fn write_reasoning_delta(
        &mut self,
        out: &mut Vec<u8>,
        sent_role: &mut bool,
        piece: &str,
        usage: Option<ChatUsage>,
    ) -> Result<()> {
        if piece.is_empty() || !self.is_chat() {
            return Ok(());
        }
        self.write_chat_role_if_needed(out, sent_role, usage)?;
        match self {
            Self::Chat(chunk) => write_sse_reasoning_delta_into(out, chunk, piece, false, usage),
            Self::ChatCached(chunk, cached) => {
                super::wire::write_sse_reasoning_delta_with_cached_head_into(
                    out, cached, chunk, piece, false, usage,
                );
            }
            Self::ChatChoice(choice_index, chunk, cached) => {
                super::wire::write_chat_choice_delta_with_cached_head_into(
                    out,
                    cached,
                    chunk,
                    *choice_index,
                    "reasoning_content",
                    piece,
                    false,
                    usage,
                );
            }
            Self::Responses(_) => {}
        }
        Ok(())
    }

    #[inline]
    fn write_tool_begin(
        &mut self,
        out: &mut Vec<u8>,
        sent_role: &mut bool,
        index: usize,
        id: &str,
        name: &str,
        usage: Option<ChatUsage>,
    ) -> Result<()> {
        match self {
            Self::Chat(chunk) => {
                if !*sent_role {
                    write_sse_delta_into(out, "", chunk, true, None, usage)?;
                    *sent_role = true;
                }
                write_sse_tool_begin_into(out, chunk, index, id, name, usage);
            }
            Self::ChatCached(chunk, cached) => {
                if !*sent_role {
                    super::wire::write_sse_delta_with_cached_head_into::<serde_json::Value>(
                        out, cached, "", chunk, true, None, usage,
                    )?;
                    *sent_role = true;
                }
                super::wire::write_sse_tool_begin_with_cached_head_into(
                    out, cached, chunk, index, id, name, usage,
                );
            }
            Self::ChatChoice(choice_index, chunk, cached) => {
                if !*sent_role {
                    super::wire::write_chat_choice_delta_with_cached_head_into(
                        out,
                        cached,
                        chunk,
                        *choice_index,
                        "content",
                        "",
                        true,
                        usage,
                    );
                    *sent_role = true;
                }
                super::wire::write_chat_choice_tool_begin_with_cached_head_into(
                    out,
                    cached,
                    chunk,
                    *choice_index,
                    index,
                    id,
                    name,
                    usage,
                );
            }
            Self::Responses(state) => {
                state.write_begin_function_into(id, name, out);
            }
        }
        Ok(())
    }

    #[inline]
    fn write_tool_arguments(
        &mut self,
        out: &mut Vec<u8>,
        index: usize,
        delta: &str,
        usage: Option<ChatUsage>,
    ) {
        match self {
            Self::Chat(chunk) => {
                write_sse_tool_arguments_into(out, chunk, index, delta, usage);
            }
            Self::ChatCached(chunk, cached) => {
                super::wire::write_sse_tool_arguments_with_cached_head_into(
                    out, cached, chunk, index, delta, usage,
                );
            }
            Self::ChatChoice(choice_index, chunk, cached) => {
                super::wire::write_chat_choice_tool_arguments_with_cached_head_into(
                    out,
                    cached,
                    chunk,
                    *choice_index,
                    index,
                    delta,
                    usage,
                );
            }
            Self::Responses(state) => {
                state.write_function_delta_into(index, delta, out);
            }
        }
    }
}

/// Publish one content piece into `out`. The caller has already decided
/// whether the piece is held or released.
fn write_native_content_into(
    out: &mut Vec<u8>,
    sent_role: &mut bool,
    wire: &mut NativeWire<'_>,
    piece: &str,
    usage: Option<ChatUsage>,
) {
    if piece.is_empty() {
        return;
    }
    match wire {
        NativeWire::Chat(chunk) => {
            write_sse_delta_into(out, piece, chunk, !*sent_role, None, usage)
                .expect("in-memory SSE serialization cannot fail")
        }
        NativeWire::ChatCached(chunk, cached) => {
            super::wire::write_sse_delta_with_cached_head_into::<serde_json::Value>(
                out,
                cached,
                piece,
                chunk,
                !*sent_role,
                None,
                usage,
            )
            .expect("in-memory SSE serialization cannot fail")
        }
        NativeWire::ChatChoice(choice_index, chunk, cached) => {
            super::wire::write_chat_choice_delta_with_cached_head_into(
                out,
                cached,
                chunk,
                *choice_index,
                "content",
                piece,
                !*sent_role,
                usage,
            );
        }
        NativeWire::Responses(state) => state.write_delta_into(piece, out),
    }
    *sent_role = true;
}

/// Release a held whitespace-only content run into `out`. It is called when
/// non-whitespace content follows, when real prose already precedes a tool call,
/// and on the final publication, so its bytes are never lost in a normal stop.
fn flush_native_content_pending_into(
    out: &mut Vec<u8>,
    native: &mut NativeStream,
    sent_role: &mut bool,
    wire: &mut NativeWire<'_>,
    usage: Option<ChatUsage>,
) {
    if native.content_pending.is_empty() {
        return;
    }
    let pending = std::mem::take(&mut native.content_pending);
    write_native_content_into(out, sent_role, wire, &pending, usage);
}

/// Publish one native SSE lane into a caller-owned byte buffer. The batch
/// `Live` wrapper and the single-request `handle()` sink both call this
/// function, so both paths feed the same incremental parser and publish
/// identical fragments.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_native_sse_into<'a>(
    out: &mut Vec<u8>,
    stops: &[String],
    native: &mut NativeStream,
    sent_role: &mut bool,
    wire: impl Into<NativeWire<'a>>,
    finalizing: bool,
    view: NativeView<'_>,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let mut wire = wire.into();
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
            wire.write_reasoning_delta(out, sent_role, piece, usage)?;
        }
    }
    // The parser's input starts where the first marker put it, so a preamble
    // that was reasoned about on the wire is never re-parsed as content. Until
    // a marker completes, `parse_from` is past the text and nothing is fed.
    let parse_from = view.parse_from.min(text.len());
    if parse_from >= text.len() && !finalizing {
        return Ok(());
    }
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
    let start = native.fed.max(parse_from);
    if start >= end && !finalizing {
        return Ok(());
    }
    let mut events = std::mem::take(&mut native.events);
    if start < end {
        if native.flushed_final || (native.parse_start.is_some() && start > native.fed) {
            native.reusable = false;
        }
        let want_provenance = view.added.is_some();
        match native.parse_start {
            None => {
                native.parse_start = Some(start);
                native.fed_provenance = Some(want_provenance);
            }
            Some(_) if native.fed_provenance != Some(want_provenance) => {
                native.reusable = false;
            }
            Some(_) => {}
        }
        // Stop holdback can divide an added token between two publications.
        // Intersect its absolute span with each slice, so both halves retain
        // their provenance even though neither spells the marker on its own.
        let result = match view.added {
            Some(added) => native.parser.feed_coalesced_segments_into(
                marked_pieces(&text[start..end], start, added),
                &mut events,
            ),
            None => native
                .parser
                .feed_coalesced_into(&text[start..end], &mut events),
        };
        if let Err(error) = result {
            native.reusable = false;
            // A malformed declared call is a typed terminal, not a text
            // answer. An undeclared frame was already published as content.
            let mut refusal = if error.is_frame_refusal() && !native.forced_choice {
                NativeToolRefusal::frame(error.message.clone())
            } else {
                NativeToolRefusal::parse(&error.message)
            };
            refusal.raw_completion = Some(text.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        native.fed = end;
    }
    if finalizing {
        // Publish bytes the parser held for a decision that ended the turn: a
        // marker prefix, or the tail of a frame already answered as text. The
        // buffered builder publishes the same tail, so the two lanes agree.
        if let Err(error) = native.parser.flush_final_text(&mut events) {
            native.reusable = false;
            let mut refusal = if error.is_frame_refusal() && !native.forced_choice {
                NativeToolRefusal::frame(error.message.clone())
            } else {
                NativeToolRefusal::parse(&error.message)
            };
            refusal.raw_completion = Some(text.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        if native.reusable {
            native.flushed_final = true;
        }
    }
    let mut i = 0;
    while i < events.len() {
        match &events[i] {
            ember_core::tool_parser::NativeEvent::Reasoning(_) => {
                if !wire.is_chat() {
                    // Responses exposes reasoning usage, not private reasoning deltas.
                    i += 1;
                    continue;
                }
                // A reasoning event after content is outside the parser's
                // normal order; release the held run first so bytes keep their
                // event order rather than jumping behind the reasoning frame.
                flush_native_content_pending_into(out, native, sent_role, &mut wire, usage);
                let start_i = i;
                while i < events.len()
                    && matches!(
                        events[i],
                        ember_core::tool_parser::NativeEvent::Reasoning(_)
                    )
                {
                    i += 1;
                }
                if i == start_i + 1 {
                    if let ember_core::tool_parser::NativeEvent::Reasoning(piece) = &events[start_i]
                    {
                        wire.write_reasoning_delta(out, sent_role, piece, usage)?;
                    }
                } else {
                    let mut merged = String::new();
                    for ev in &events[start_i..i] {
                        if let ember_core::tool_parser::NativeEvent::Reasoning(piece) = ev {
                            merged.push_str(piece);
                        }
                    }
                    wire.write_reasoning_delta(out, sent_role, &merged, usage)?;
                }
            }
            ember_core::tool_parser::NativeEvent::Content(_) => {
                let start_i = i;
                let mut has_non_ws = false;
                while i < events.len() {
                    if let ember_core::tool_parser::NativeEvent::Content(piece) = &events[i] {
                        if !piece.trim().is_empty() {
                            has_non_ws = true;
                        }
                        i += 1;
                    } else {
                        break;
                    }
                }
                // A whitespace-only content run is not prose until something
                // else follows it. Hold it so a tool call that arrives next
                // does not publish a blank preamble; a normal stop releases it
                // below, and following text releases it before that text.
                if !has_non_ws {
                    for ev in &events[start_i..i] {
                        if let ember_core::tool_parser::NativeEvent::Content(piece) = ev {
                            native.content_pending.push_str(piece);
                        }
                    }
                } else {
                    if native.content_pending.is_empty() && i == start_i + 1 {
                        if let ember_core::tool_parser::NativeEvent::Content(piece) =
                            &events[start_i]
                        {
                            write_native_content_into(out, sent_role, &mut wire, piece, usage);
                        }
                    } else {
                        let mut merged = std::mem::take(&mut native.content_pending);
                        for ev in &events[start_i..i] {
                            if let ember_core::tool_parser::NativeEvent::Content(piece) = ev {
                                merged.push_str(piece);
                            }
                        }
                        write_native_content_into(out, sent_role, &mut wire, &merged, usage);
                    }
                    native.content_started = true;
                }
            }
            ember_core::tool_parser::NativeEvent::ToolBegin { index, name } => {
                if native.content_started {
                    // The whitespace belongs to the real preamble already on
                    // the wire; publish it before the call to keep byte order.
                    flush_native_content_pending_into(out, native, sent_role, &mut wire, usage);
                }
                // Otherwise keep holding: prose after the call makes these
                // bytes part of the buffered content, and a call turn with no
                // prose drops them at finalization.
                native.saw_tool = true;
                let mut buf = [0; MAX_TOOL_CALL_ID_LEN];
                let id = native_tool_call_id(&native.id_prefix, *index, &mut buf);
                wire.write_tool_begin(out, sent_role, *index, id, name, usage)?;
                i += 1;
            }
            ember_core::tool_parser::NativeEvent::ToolArguments { index, delta } => {
                if !delta.is_empty() {
                    wire.write_tool_arguments(out, *index, delta, usage);
                }
                i += 1;
            }
            ember_core::tool_parser::NativeEvent::ToolEnd { index } => {
                if let NativeWire::Responses(state) = &mut wire {
                    state.write_end_function_into(*index, out);
                }
                i += 1;
            }
        }
    }
    native.parser.recycle_publication(&mut events);
    native.events = events;
    // A stop/EOS inside an emitted frame is settled by the reply builder,
    // not here: it answers the partial call the stream published with
    // `finish_reason: length` (a started stream cannot be retried), and a
    // forced choice keeps its 422 there. The flow still runs to publish the
    // final held bytes and one success terminal.
    if finalizing {
        if (native.saw_tool || matches!(wire, NativeWire::Responses(_))) && !native.content_started
        {
            // Every content byte of this call turn was whitespace: the
            // buffered body publishes `content: null`, so the stream drops the
            // held run rather than emitting it after the calls.
            native.content_pending.clear();
        } else {
            // A whitespace-only answer with no tool call is still that answer,
            // and trailing whitespace after real prose is part of it; publish
            // the held run exactly as before, only in the final publication.
            flush_native_content_pending_into(out, native, sent_role, &mut wire, usage);
        }
    }
    Ok(())
}

#[cfg(test)]
mod native_scan_tests {
    use super::*;

    fn legacy_native_close_inside_value(text: &str, tool: usize, close_at: usize) -> bool {
        let prefix = text.get(tool..close_at).unwrap_or("");
        let mut fences: Vec<usize> = Vec::new();
        let mut fence_end = 0usize;
        while let Some(offset) = prefix.get(fence_end..).and_then(|tail| tail.find("```")) {
            let at = fence_end + offset;
            fences.push(at);
            fence_end = at + 3;
            while prefix[fence_end..].starts_with('`') {
                fence_end += 1;
            }
        }
        let quoted = |pos: usize| {
            pos.checked_sub(1)
                .and_then(|before| prefix.as_bytes().get(before))
                == Some(&b'`')
                || fences.partition_point(|fence| *fence < pos) % 2 == 1
        };
        let mut dsml = 0i32;
        let mut qwen = 0i32;
        let mut glm = 0i32;
        let mut at = 0usize;
        while let Some(offset) = prefix[at..].find('<') {
            let pos = at + offset;
            let rest = &prefix[pos..];
            if quoted(pos) {
                at = pos + 1;
                continue;
            }
            if DSML_VALUE_OPENS
                .iter()
                .any(|marker| rest.starts_with(marker))
            {
                dsml += 1;
            } else if DSML_VALUE_CLOSES
                .iter()
                .any(|marker| rest.starts_with(marker))
            {
                dsml = (dsml - 1).max(0);
            } else if rest.starts_with(QWEN_VALUE_OPEN) {
                qwen += 1;
            } else if rest.starts_with(QWEN_VALUE_CLOSE) {
                qwen = (qwen - 1).max(0);
            } else if rest.starts_with(GLM_VALUE_OPEN) {
                glm += 1;
            } else if rest.starts_with(GLM_VALUE_CLOSE) {
                glm = (glm - 1).max(0);
            }
            at = pos + 1;
        }
        dsml > 0 || qwen > 0 || glm > 0
    }

    #[test]
    fn native_close_inside_value_zero_alloc_and_matches_legacy_oracle() {
        let cases = [
            "plain text without markers or fences",
            "```rust\n<｜DSML｜parameter name=\"x\">\n```",
            "`````python\n<parameter=a>\n`````\n<parameter=b>",
            "`<｜DSML｜parameter name=\"x\">` ok",
            "<｜DSML｜parameter name=\"a\">val</｜DSML｜parameter>after",
            "<｜DSML｜parameter name=\"a\">```<｜DSML｜/parameter>```still open",
            "<arg_value>foo```</arg_value>```bar</arg_value>done",
            "思考中 ```\n<arg_value>\n``` `<parameter=x>` <arg_value>open",
            "```a```b```<｜DSML｜parameter name=\"k\">```<｜DSML｜parameter>",
        ];
        for (i, text) in cases.iter().enumerate() {
            for close_at in 0..=text.len() {
                if !text.is_char_boundary(close_at) {
                    continue;
                }
                let got = native_close_inside_value(text, 0, close_at);
                let want = legacy_native_close_inside_value(text, 0, close_at);
                assert_eq!(got, want, "case {i} close_at={close_at} text={text:?}");
            }
        }
        let rich =
            "```rust\n<｜DSML｜parameter name=\"a\">\n```\n<｜DSML｜parameter name=\"b\">val";
        let (allocs, inside) = crate::serve::tests::count_allocations(|| {
            native_close_inside_value(rich, 0, rich.len())
        });
        assert!(inside);
        assert_eq!(
            allocs.allocations, 0,
            "native_close_inside_value must not heap-allocate (allocated {} bytes)",
            allocs.bytes
        );
    }

    #[test]
    fn simd_native_tool_marker_marked_and_frame_counter_match_legacy() {
        let text = "思考中 <｜DSML｜fake> < <tool_call> <｜DSML｜real> <tool_call>";
        let want_marker = NATIVE_TOOL_MARKERS
            .iter()
            .filter_map(|m| text.find(m))
            .min();
        assert_eq!(native_tool_marker(text), want_marker);
        assert_eq!(native_tool_marker("no opener here < x"), None);

        let want_count = NATIVE_TOOL_MARKERS
            .iter()
            .map(|m| text.matches(m).count())
            .sum::<usize>() as u32;
        assert_eq!(count_frame_markers(text), want_count);
        assert_eq!(count_frame_markers("plain text"), 0);
        assert_eq!(count_frame_markers("a < b < c"), 0);

        // Provenance-checked `native_tool_marker_marked`:
        let first_dsml = text.find("<｜DSML｜").unwrap();
        let second_dsml = text.rfind("<｜DSML｜").unwrap();
        let dsml_len = "｜DSML｜".len();
        let span_sets: Vec<Vec<std::ops::Range<usize>>> = vec![
            vec![],
            // Preceding added token abuts `<` (i.e. `<` itself was added -> rejected)
            vec![
                first_dsml..first_dsml + 1,
                first_dsml + 1..first_dsml + 1 + dsml_len,
            ],
            // First DSML rejected by adjacent added token, second DSML accepted
            vec![
                first_dsml..first_dsml + 1,
                first_dsml + 1..first_dsml + 1 + dsml_len,
                second_dsml + 1..second_dsml + 1 + dsml_len,
            ],
            // Span pointing at non-DSML bytes before a valid DSML span and out-of-bounds span after
            vec![
                0..dsml_len,
                second_dsml + 1..second_dsml + 1 + dsml_len,
                text.len()..text.len() + dsml_len,
            ],
            // Out-of-bounds span alone
            vec![text.len()..text.len() + dsml_len],
            // Duplicate start where first entry has wrong length
            vec![
                second_dsml + 1..second_dsml + 2,
                second_dsml + 1..second_dsml + 1 + dsml_len,
            ],
        ];
        for (i, spans) in span_sets.iter().enumerate() {
            let legacy = text
                .match_indices("<｜DSML｜")
                .find_map(|(at, _)| dsml_marker_added(at + 1, spans).then_some(at));
            let fast = native_tool_marker_marked(text, Some(spans));
            assert_eq!(fast, legacy, "span set {i} mismatch: spans={spans:?}");
        }
    }
}
