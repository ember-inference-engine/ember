//! The native protocol: tool markers, native replies and the native SSE writer; moved out of `serve.rs` unchanged (wave 2).
use super::*;

pub(super) const MAX_TOOL_CALL_ID_LEN: usize = 40;

/// A fixed-width ordinal makes the hash input unambiguous, even when the
/// identity itself ends in digits. The 96-bit suffix keeps the ID at 37 ASCII
/// bytes; its family is distinct from both legacy forms and remains an Ember
/// minted ID for world-proxy comparison.
pub(super) fn compact_tool_call_id(identity: &str, index: usize) -> String {
    const PREFIX: &str = "call_h-ember-";
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::new()
        .chain_update(identity.as_bytes())
        .chain_update((index as u64).to_be_bytes())
        .finalize();
    let mut id = String::with_capacity(PREFIX.len() + 24);
    id.push_str(PREFIX);
    for &byte in &digest[..12] {
        id.push(HEX[(byte >> 4) as usize] as char);
        id.push(HEX[(byte & 15) as usize] as char);
    }
    id
}

/// Keep the historical ID unless it exceeds the OpenAI/Azure 40-byte limit.
fn native_tool_call_id(response_id: &str, index: usize) -> String {
    use std::fmt::Write as _;

    let digits = 1 + index.checked_ilog10().unwrap_or(0) as usize;
    let len = "call_".len() + response_id.len() + 1 + digits;
    if len > MAX_TOOL_CALL_ID_LEN {
        return compact_tool_call_id(response_id, index);
    }
    let mut id = String::with_capacity(len);
    write!(id, "call_{response_id}_{index}").expect("writing to a String cannot fail");
    id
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

/// Whether a real close is a reasoning boundary on a native tool turn.
///
/// A close before the first tool marker is the preamble's boundary. A close
/// after it is a boundary unless a call begun before it has not finished: then
/// the close is text in that call's value. The grammar itself answers when a
/// `config` is available — an unclosed example parameter under an outer frame
/// that never opened an invoke is text, not a value, while a declared call's
/// open argument is a value. Without a config the text scan is the fallback.
pub(crate) fn native_close_is_boundary(
    text: &str,
    close: ember_core::reasoning::ReasoningClose,
    config: Option<&ember_core::tool_parser::ParserConfig>,
) -> bool {
    let Some(tool) = native_tool_marker(text) else {
        return true;
    };
    if close.at < tool {
        return true;
    }
    if let Some(config) = config {
        let mut parser = ember_core::tool_parser::NativeParser::new(config.clone());
        let prefix = text.get(tool..close.at).unwrap_or("");
        if parser.feed(prefix).is_err() {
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
    NATIVE_TOOL_MARKERS
        .iter()
        .find_map(|marker| text.find(marker))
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
    config: ember_core::tool_parser::ParserConfig,
    answer: &str,
) -> Option<NativeCappedOutput> {
    use ember_core::tool_parser::{NativeAnomaly, NativeEvent, NativeParser};
    let mut parser = NativeParser::new(config);
    let events = parser.feed_coalesced(answer).ok()?;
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
                    "id": native_tool_call_id(response_id, index),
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
    NativeReply {
        finish: "length".into(),
        message,
        text,
        layout,
        anomaly: anomaly.or(parsed),
    }
}

/// The request-log class for a passthrough tool-call mistake. These classes
/// are non-fatal: the turn's status is 200 and the body carries the call or
/// text the client can act on.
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

/// Native tool-frame opening markers in the reply's assistant content. A
/// count, so the request log can report it without copying the text.
pub(crate) fn reply_frame_markers(resp: &serde_json::Value) -> u32 {
    let content = reply_content(resp);
    let total = NATIVE_TOOL_MARKERS
        .iter()
        .map(|marker| content.matches(marker).count())
        .sum::<usize>();
    u32::try_from(total).unwrap_or(u32::MAX)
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
///
fn native_text_reply(
    answer: &str,
    reasoning: Option<String>,
    finish: &str,
    anomaly: ember_core::tool_parser::NativeAnomaly,
) -> NativeReply {
    let content = non_blank_content((!answer.is_empty()).then(|| answer.to_owned()));
    let text = content.clone().unwrap_or_default();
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
    }
}

/// The order and completion boundaries that chat's flat message does not encode.
#[derive(Clone, Copy, Default)]
pub(super) struct ToolItemLayout {
    pub(super) content_index: usize,
    pub(super) completed_calls: usize,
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
        req,
        config,
        answer,
        reasoning,
        stopped_by_id,
        stopped_by_string,
        response_id,
        frame,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_tool_reply_with_config(
    chat: &crate::chat_frontend::ChatFrontend,
    req: &serde_json::Value,
    config: ember_core::tool_parser::ParserConfig,
    answer: &str,
    reasoning: Option<String>,
    stopped_by_id: bool,
    stopped_by_string: bool,
    response_id: &str,
    frame: ChoiceFrame,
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
    let outcome = match ember_core::tool_parser::parse_native(config, answer) {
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
                // parse_native discards events on the common, complete path.
                // Replay only here, from the request: the first config took
                // ownership of the plan's parameter schemas.
                let mut plan = crate::grammar_serve::tool_plan_admitted(req, true)?
                    .context("missing native tool plan during replay")?;
                let format = chat.native_format().context("missing native tool format")?;
                let config = native_parser_config_take_schemas(&mut plan, format, frame);
                if let Some(output) = native_capped_output(config, answer)
                    .filter(|output| !stopped_incomplete || !output.calls.is_empty())
                {
                    return Ok(Some(native_partial_call_reply(
                        output,
                        reasoning,
                        response_id,
                        anomaly,
                    )));
                }
                if base_finish == "length" {
                    return Ok(Some(native_text_reply(
                        answer,
                        reasoning,
                        "length",
                        ember_core::tool_parser::NativeAnomaly::MalformedFrame,
                    )));
                }
                // A stopped opener without a published call is still a refusal.
            }
            let mut refusal = if error.is_frame_refusal() && !forced {
                NativeToolRefusal::frame(error.message.clone())
            } else {
                NativeToolRefusal::parse(&error.message)
            };
            refusal.raw_completion = Some(answer.to_owned());
            return Err(anyhow::Error::new(refusal));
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
            return Ok(Some(NativeReply {
                finish: "length".into(),
                message,
                text: content,
                layout: ToolItemLayout::default(),
                anomaly: outcome.anomaly,
            }));
        }
        if forced {
            let mut refusal = NativeToolRefusal::unsatisfied();
            refusal.raw_completion = Some(answer.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        let content = outcome.content.unwrap_or_default();
        let mut message = serde_json::json!({"role": "assistant", "content": content.clone()});
        if let Some(r) = reasoning {
            message["reasoning_content"] = serde_json::Value::String(r);
        }
        return Ok(Some(NativeReply {
            finish: base_finish.into(),
            message,
            text: content,
            layout: ToolItemLayout::default(),
            anomaly: outcome.anomaly,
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
    let calls: Vec<serde_json::Value> = outcome
        .calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            serde_json::json!({
                "id": native_tool_call_id(response_id, index),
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
    Ok(Some(NativeReply {
        finish: finish.into(),
        message,
        text: String::new(),
        layout: ToolItemLayout {
            content_index: outcome.content_index,
            completed_calls: outcome.calls.len(),
        },
        anomaly: outcome.anomaly,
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
struct SingleNativeCursors {
    publication: PublicationState,
    stops: Vec<String>,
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
}

impl NativeStream {
    pub(crate) fn new(
        config: ember_core::tool_parser::ParserConfig,
        id_prefix: impl Into<String>,
    ) -> Self {
        let forced_choice = config.require_call || config.selected_tool.is_some();
        Self {
            parser: ember_core::tool_parser::NativeParser::new(config),
            id_prefix: id_prefix.into(),
            fed: 0,
            reasoning_sent: 0,
            saw_tool: false,
            content_pending: String::new(),
            content_started: false,
            forced_choice,
            capped: false,
            close_split: None,
            single_cursors: None,
        }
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
    live.publication
        .visible
        .ingest(tokenizer, &live.out, finalizing)?;
    let stops: &[String] = live.publication.cached_stops.as_deref().unwrap_or(&[]);
    let text = live.publication.visible.text();
    let (native_config, close_split) = match live.native.as_mut() {
        Some(native) => (Some(native.parser.config()), Some(&mut native.close_split)),
        None => (None, None),
    };
    let view = native_view(
        &mut live.publication.tool,
        &mut live.publication.answer,
        &mut live.publication.trimmed,
        &mut live.publication.stops,
        tokenizer,
        &live.out,
        text,
        stops,
        live.reasoning_expected,
        finalizing,
        native_config,
        close_split,
    )?;
    let mut frame = live.sink.frame();
    let result = {
        let Live {
            native,
            sent_role,
            chunk,
            reply,
            ..
        } = live;
        let Some(native) = native.as_mut() else {
            return Ok(());
        };
        let wire = match reply {
            LaneReply::Responses { plan, stream } => {
                NativeWire::Responses(stream.get_or_insert_with(|| plan.stream(&chunk.model)))
            }
            _ => NativeWire::Chat(chunk),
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
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.downcast_ref::<NativeToolRefusal>().is_some() => {
            // One lane's model output is not a wave-wide failure. Mirror the
            // prefill sentinel path: fail this lane and let `finish_lane`
            // answer it with the typed 422 while its siblings keep decoding.
            live.failure = Some(error);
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
        })
    });
    let step_result = (|| -> Result<()> {
        cursors
            .publication
            .visible
            .ingest(tokenizer, ids, finalizing)?;
        let text = cursors.publication.visible.text();
        let view = native_view(
            &mut cursors.publication.tool,
            &mut cursors.publication.answer,
            &mut cursors.publication.trimmed,
            &mut cursors.publication.stops,
            tokenizer,
            ids,
            text,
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
        let mut frame = Vec::with_capacity(256);
        let result = stream_native_sse_into(
            &mut frame,
            &cursors.stops,
            native,
            sent_role,
            wire,
            finalizing,
            view,
            usage,
        );
        if !frame.is_empty() {
            writer
                .write_all(&frame)
                .and_then(|()| writer.flush())
                .map_err(|_| client_gone())?;
        }
        result
    })();
    native.single_cursors = Some(cursors);
    step_result?;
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
    config: Option<&ember_core::tool_parser::ParserConfig>,
    close_split: Option<&mut Option<bool>>,
) -> Result<NativeView<'a>> {
    let tool_at = tool.update(text, &NATIVE_TOOL_MARKERS).map(|(at, _)| at);
    let mut reasoning_skip = 0usize;
    let mut reasoning_end = 0usize;
    let mut parse_from = 0usize;
    let mut base = 0usize;
    let state = if reasoning_expected {
        let state = answer.update(tokenizer, ids, text, finalizing)?;
        let answer_start = state.start.min(text.len());
        // A completed reasoning close ends the projection only when no native
        // call contains it: the parser starts after a boundary, but a close
        // inside a call's argument keeps the parser at the first tool marker,
        // because the argument bytes before the close must not be skipped. The
        // close is the shared `reasoning::CloseScan`; the containment rule is
        // `native_close_is_boundary`.
        let splits = if !state.marker_seen {
            false
        } else if let Some(cache) = close_split {
            *cache.get_or_insert_with(|| {
                state.marker.is_none_or(|(at, len)| {
                    native_close_is_boundary(
                        text,
                        ember_core::reasoning::ReasoningClose { at, len },
                        config,
                    )
                })
            })
        } else {
            state.marker.is_none_or(|(at, len)| {
                native_close_is_boundary(
                    text,
                    ember_core::reasoning::ReasoningClose { at, len },
                    config,
                )
            })
        };
        let tool = if splits { None } else { tool_at };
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
        Some((state, tool))
    } else {
        None
    };
    let stop_cut = stop.cut(text, stops, base);
    if let Some((state, tool)) = state {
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

/// The whole-decode native projection oracle (retained for parity tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn native_view_full<'a>(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &'a str,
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
    let tool_at = native_tool_marker(text);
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
        let splits = if !marker_seen {
            false
        } else if let Some(cache) = close_split {
            *cache.get_or_insert_with(|| {
                close.is_none_or(|close| native_close_is_boundary(text, close, config))
            })
        } else {
            close.is_none_or(|close| native_close_is_boundary(text, close, config))
        };
        let marker = close.map(|close| (close.at, close.len));
        let tool = if splits { None } else { tool_at };
        let state = AnswerState {
            start: answer_start,
            marker_seen,
            marker,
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

pub(crate) enum NativeWire<'a> {
    Chat(&'a ChunkMeta),
    Responses(&'a mut ResponsesStream),
}

impl<'a> From<&'a ChunkMeta> for NativeWire<'a> {
    fn from(chunk: &'a ChunkMeta) -> Self {
        Self::Chat(chunk)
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
            if let (NativeWire::Chat(chunk), false) = (&wire, piece.is_empty()) {
                if !*sent_role {
                    write_sse_delta_into(out, "", chunk, true, None, usage)?;
                    *sent_role = true;
                }
                write_sse_reasoning_delta_into(out, chunk, piece, false, usage);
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
    let mut events = {
        let start = native.fed.max(parse_from);
        if start < end {
            match native.parser.feed_coalesced(&text[start..end]) {
                Ok(events) => {
                    native.fed = end;
                    events
                }
                Err(error) => {
                    // A malformed frame naming a declared tool is a failed
                    // tool call: a retryable typed terminal, never text with
                    // `stop` (which ends an agent loop). An undeclared frame
                    // never reaches here; the parser published it as content.
                    let mut refusal = if error.is_frame_refusal() && !native.forced_choice {
                        NativeToolRefusal::frame(error.message.clone())
                    } else {
                        NativeToolRefusal::parse(&error.message)
                    };
                    refusal.raw_completion = Some(text.to_owned());
                    return Err(anyhow::Error::new(refusal));
                }
            }
        } else {
            Vec::new()
        }
    };
    if finalizing {
        // Publish bytes the parser held for a decision that ended the turn: a
        // marker prefix, or the tail of a frame already answered as text. The
        // buffered builder publishes the same tail, so the two lanes agree.
        let mut tail = Vec::new();
        if let Err(error) = native.parser.flush_final_text(&mut tail) {
            let mut refusal = if error.is_frame_refusal() && !native.forced_choice {
                NativeToolRefusal::frame(error.message.clone())
            } else {
                NativeToolRefusal::parse(&error.message)
            };
            refusal.raw_completion = Some(text.to_owned());
            return Err(anyhow::Error::new(refusal));
        }
        events.append(&mut tail);
    }
    let mut i = 0;
    while i < events.len() {
        match &events[i] {
            ember_core::tool_parser::NativeEvent::Reasoning(_) => {
                let NativeWire::Chat(chunk) = wire else {
                    // Responses exposes reasoning usage, not private reasoning deltas.
                    i += 1;
                    continue;
                };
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
                        if !piece.is_empty() {
                            if !*sent_role {
                                write_sse_delta_into(out, "", chunk, true, None, usage)?;
                                *sent_role = true;
                            }
                            write_sse_reasoning_delta_into(out, chunk, piece, false, usage);
                        }
                    }
                } else {
                    let mut merged = String::new();
                    for ev in &events[start_i..i] {
                        if let ember_core::tool_parser::NativeEvent::Reasoning(piece) = ev {
                            merged.push_str(piece);
                        }
                    }
                    if !merged.is_empty() {
                        if !*sent_role {
                            write_sse_delta_into(out, "", chunk, true, None, usage)?;
                            *sent_role = true;
                        }
                        write_sse_reasoning_delta_into(out, chunk, &merged, false, usage);
                    }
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
                let id = native_tool_call_id(&native.id_prefix, *index);
                match &mut wire {
                    NativeWire::Chat(chunk) => {
                        if !*sent_role {
                            write_sse_delta_into(out, "", chunk, true, None, usage)?;
                            *sent_role = true;
                        }
                        write_sse_tool_begin_into(out, chunk, *index, &id, name, usage);
                    }
                    NativeWire::Responses(state) => {
                        for frame in state.begin_function(&id, name) {
                            frame.render_into(out);
                        }
                    }
                }
                i += 1;
            }
            ember_core::tool_parser::NativeEvent::ToolArguments { index, delta } => {
                if !delta.is_empty() {
                    match &mut wire {
                        NativeWire::Chat(chunk) => {
                            write_sse_tool_arguments_into(out, chunk, *index, delta, usage);
                        }
                        NativeWire::Responses(state) => {
                            state.write_function_delta_into(*index, delta, out);
                        }
                    }
                }
                i += 1;
            }
            ember_core::tool_parser::NativeEvent::ToolEnd { index } => {
                if let NativeWire::Responses(state) = &mut wire {
                    for frame in state.end_function(*index) {
                        frame.render_into(out);
                    }
                }
                i += 1;
            }
        }
    }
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
