//! `chat_reply`, request control errors, prompt ids, reasoning controls and `chat_input`; moved out of `serve.rs` unchanged (wave 0).
#[cfg(test)]
mod dual_checkpoint_tests;
mod reasoning;
pub(crate) use reasoning::*;

use super::*;

/// The boundary a first turn should store, when it should store the harness
/// preamble instead of its own end.
///
/// A new conversation's own first checkpoint sits past its task text, so no
/// other session can share it even when the harness preamble is identical.
/// The head is the last whole page of the leading system messages (the
/// harness's stable preamble); storing it lets every later session restore the
/// preamble instead of prefilling it.
///
/// The tail past the head is this session's own task, and it is not free: a
/// head-restored first turn stores nothing past the head
/// (`mtp_store_boundary`), so the session's next turn restores the head and
/// re-prefills the tail once. Keep the head only while it is **strictly
/// larger** than that private tail: a later session then saves more than the
/// one-time tail costs, and a first turn whose private work is at least the
/// shared preamble keeps its own boundary so the retry trade stays one hit.
/// Both boundaries are page-rounded (`session_prompt_span`), so the comparison
/// is on the page-aligned span, not the raw token tail. The rule is scoped to
/// a first turn that opens with at least two system messages, the agent
/// harness's stable preamble.
pub(crate) fn shared_head_choice(
    shared: Option<usize>,
    own: usize,
    first_turn: bool,
) -> Option<usize> {
    let shared = shared.filter(|boundary| *boundary > 0 && *boundary <= own)?;
    (first_turn && own.saturating_sub(shared) < shared).then_some(shared)
}

/// Minimum page count (`4 × 128 = 512` tokens on DeepSeek V4.1) before a
/// multi-user shared context turn (`[system?, user(shared_repo_context),
/// user(task)]`) promotes its structural preamble into a single-checkpoint
/// shared prefix-cache head, or before [`DualCheckpointSpec`] admits a
/// structural primary boundary (either `shared_context` or a large single
/// `leading_system` preamble).
///
/// Multi-system harness preambles (`>= 2` leading system messages) retain the
/// existing [`shared_head_choice`] threshold unchanged. Bare single-system
/// first turns (`[system, user]`) keep their own whole-prompt boundary on
/// single-checkpoint paths so Turn 1 -> Turn 2 reuse (e.g. `omp` conformance)
/// never loses the trailing task page; large single-system prompts instead
/// qualify as dual-checkpoint primaries without sacrificing `own_boundary`.
pub(crate) const STRUCTURAL_SHARED_MIN_PAGES: usize = 4;

/// Structural shared-head selector extending [`shared_head_choice`] to
/// multi-user shared repository context prompts (`[system?, user(repo_map),
/// user(task)]`) while preserving existing single-checkpoint semantics for
/// multi-system (`>= 2` leading system messages) and bare single-system
/// (`[system, user]`) prompts.
///
/// Every candidate must still satisfy the profitability invariant
/// (`own - candidate < candidate`) so the shared head is strictly larger than
/// the private tail it leaves behind. When both a qualifying `shared_context`
/// (`>= STRUCTURAL_SHARED_MIN_PAGES` pages) and a multi-system `leading_system`
/// exist on a first turn, `shared_context` is preferred so sibling agents
/// sharing both system instructions and repo context skip prefilling both.
pub(crate) fn shared_head_choice_structural(
    leading_system: Option<usize>,
    shared_context: Option<usize>,
    own: usize,
    page_tokens: usize,
    multi_system_first_turn: bool,
    first_turn_no_assistant: bool,
) -> Option<usize> {
    if !first_turn_no_assistant && !multi_system_first_turn {
        return None;
    }
    let min_structural = STRUCTURAL_SHARED_MIN_PAGES.saturating_mul(page_tokens.max(1));
    if first_turn_no_assistant {
        if let Some(chosen) = shared_context
            .filter(|&boundary| boundary >= min_structural)
            .and_then(|boundary| shared_head_choice(Some(boundary), own, true))
        {
            return Some(chosen);
        }
    }
    shared_head_choice(leading_system, own, multi_system_first_turn)
}

/// Map a rendered byte offset `byte_end` inside `ids` to the number of whole
/// tokens contained at or before `byte_end`, verified against the full rendered
/// byte length `expected_text_len`.
///
/// Fails closed (`None`) if any token id lacks decoded bytes or if the byte sum
/// of `ids` does not match `expected_text_len`. If a single BPE token straddles
/// `byte_end` (for instance a trailing newline merged with the `"\n\n"`
/// separator), returns the token index strictly before that token so every
/// sibling sharing the prefix still matches byte-for-byte.
pub(crate) fn token_count_at_byte_offset(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    expected_text_len: usize,
    byte_end: usize,
) -> Option<usize> {
    if byte_end == 0 || byte_end > expected_text_len {
        return None;
    }
    let mut bytes = 0usize;
    let mut token_at: Option<usize> = None;
    for (idx, &id) in ids.iter().enumerate() {
        let len = tokenizer.token_bytes_slice(id)?.len();
        let next = bytes.checked_add(len)?;
        if token_at.is_none() {
            if next == byte_end {
                token_at = Some(idx + 1);
            } else if next > byte_end {
                token_at = Some(idx);
            }
        }
        bytes = next;
    }
    if bytes != expected_text_len {
        return None;
    }
    token_at.filter(|&count| count > 0)
}

/// Chat normally excludes terminal IDs. An explicit EOS gate counts sampled
/// IDs instead, including terminals that were suppressed and fed back.
pub(super) fn chat_completion_tokens(eos: EosPolicy, published: usize, generated: usize) -> usize {
    if eos == EosPolicy::default() {
        published
    } else {
        generated
    }
}

/// The buffered chat body plus the native tool-call mistake it passed through,
/// if any. The anomaly is observation only: the body is the client's answer.
pub(crate) struct ChatReply {
    pub(crate) body: serde_json::Value,
    pub(crate) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    pub(crate) stopped_by_string: bool,
    /// True when `return_token_ids` was requested and the caller opted to
    /// stream `prompt_token_ids` directly onto the wire via
    /// [`serialize_chat_reply_body`] instead of materializing a
    /// `Vec<serde_json::Value>` DOM.
    pub(crate) deferred_prompt_token_ids: bool,
    /// Pre-serialized compact JSON for `choices[0].logprobs`, spliced directly
    /// onto the buffered wire via `serialize_chat_reply_body_with_logprobs`
    /// without materializing a `serde_json::Value` DOM.
    pub(crate) deferred_logprobs_json: Option<Vec<u8>>,
    /// Completed tool-call count (exact even when `StreamTailMode` elides
    /// unused `message.tool_calls` JSON after calls were already streamed).
    pub(crate) tool_calls_count: u32,
    /// Native tool-frame marker count in assistant content (exact even when
    /// `StreamTailMode` elides `message.content` JSON).
    pub(crate) frame_markers: u32,
}

/// Serialize a buffered chat reply body to compact JSON, optionally streaming
/// `prompt_token_ids` straight from `&[u32]` without building a
/// `serde_json::Value::Array` DOM. When `resp` already holds a placeholder
/// `"prompt_token_ids"` key (inserted by `chat_reply_wire`), the field stays
/// in its exact `preserve_order` position; otherwise it is appended at the end.
#[cfg(test)]
pub(crate) fn serialize_chat_reply_body(
    resp: &serde_json::Value,
    prompt_token_ids: Option<&[u32]>,
) -> String {
    super::wire::serialize_chat_reply_body_with_logprobs(resp, prompt_token_ids, None)
}

/// The reply body both paths send: the answer text, the reasoning split and the
/// finish reason a stop string or a stop id implies.
///
/// `generated` is every token this request sampled. A default `EosPolicy`
/// keeps the historical `out.len()` usage count; a gated request counts every
/// generated token, including a suppressed terminal (`docs/186`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn chat_reply(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    eos: EosPolicy,
    generated: usize,
    logprob_request: Option<&ChatLogprobRequest>,
    logprob_entries: &[TokenLogprob],
    elapsed: f64,
    media: &crate::modality::MediaSpans,
) -> Result<ChatReply> {
    let mut plan = crate::grammar_serve::tool_plan(req).ok().flatten();
    let native = match serving
        .chat
        .native_format()
        .zip(plan.as_mut().filter(|p| p.constraining()))
    {
        Some((format, plan)) => {
            let frame = native_choice_frame(&serving.chat, &serving.render, plan, req)?;
            Some(Arc::new(native_parser_config_take_schemas(
                plan, format, frame,
            )))
        }
        None => None,
    };
    let reasoning_expected = reasoning_preamble_expected(
        &serving.chat,
        req.get("prompt").is_some_and(serde_json::Value::is_array),
        false,
        native.is_some(),
        req,
        serving.render.enable_thinking,
    )?;
    chat_reply_inner(
        serving,
        tokenizer,
        req,
        id,
        stamp,
        ids,
        out,
        resume,
        stopped_by_id,
        eos,
        generated,
        logprob_request,
        logprob_entries,
        elapsed,
        media,
        false,
        native,
        reasoning_expected,
        None,
        None,
    )
}

/// Incremental streaming state available at turn finish so reply projection can
/// borrow the already-decoded visible text, latched boundary cursors, and
/// already-fed `NativeParser` instead of re-decoding and re-parsing `out`.
pub(super) struct StreamedFinish<'a> {
    pub(super) publication: &'a PublicationState,
    pub(super) native: Option<&'a mut NativeStream>,
    pub(super) reasoning_expected: bool,
    pub(super) cached_stops: Option<&'a [String]>,
}

/// Light SSE-tail mode for streaming chat replies whose deltas and role frame
/// have already been written on the wire: omits `content`, `reasoning_content`,
/// `text`, already-streamed `tool_calls`, and unrequested `ember` fields from
/// the transient `serde_json::Value` body that `write_sse_tail` immediately
/// drops, while computing bit-identical finish reasons, usage, anomaly,
/// tool-call counts, and frame-marker counts.
#[derive(Clone, Copy)]
pub(super) struct StreamTailMode {
    pub(super) include_usage: bool,
    pub(super) tool_streamed: bool,
}

/// Wire variant of [`chat_reply`] that leaves `prompt_token_ids` out of the
/// `serde_json::Value` DOM so the HTTP serializer can stream `&[u32]` directly
/// via [`serialize_chat_reply_body`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn chat_reply_wire(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    eos: EosPolicy,
    generated: usize,
    logprob_request: Option<&ChatLogprobRequest>,
    logprob_entries: &[TokenLogprob],
    elapsed: f64,
    media: &crate::modality::MediaSpans,
    native_config: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    reasoning_expected: bool,
) -> Result<ChatReply> {
    chat_reply_inner(
        serving,
        tokenizer,
        req,
        id,
        stamp,
        ids,
        out,
        resume,
        stopped_by_id,
        eos,
        generated,
        logprob_request,
        logprob_entries,
        elapsed,
        media,
        true,
        native_config,
        reasoning_expected,
        None,
        None,
    )
}

/// Streaming-aware variant of [`chat_reply_wire`] that reuses finalized
/// incremental decode/parser state and optionally builds a minimal SSE-tail
/// body when the full buffered JSON message will never be sent.
#[allow(clippy::too_many_arguments)]
pub(super) fn chat_reply_wire_streamed(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    eos: EosPolicy,
    generated: usize,
    logprob_request: Option<&ChatLogprobRequest>,
    logprob_entries: &[TokenLogprob],
    elapsed: f64,
    media: &crate::modality::MediaSpans,
    native_config: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    reasoning_expected: bool,
    streamed: Option<StreamedFinish<'_>>,
    stream_tail: Option<StreamTailMode>,
) -> Result<ChatReply> {
    chat_reply_inner(
        serving,
        tokenizer,
        req,
        id,
        stamp,
        ids,
        out,
        resume,
        stopped_by_id,
        eos,
        generated,
        logprob_request,
        logprob_entries,
        elapsed,
        media,
        true,
        native_config,
        reasoning_expected,
        streamed,
        stream_tail,
    )
}

pub(super) fn native_parser_config_take_schemas(
    plan: &mut crate::grammar_serve::ToolPlan,
    format: ember_core::tool_parser::NativeToolFormat,
    frame: ChoiceFrame,
) -> ember_core::tool_parser::ParserConfig {
    let dsml = matches!(
        format,
        ember_core::tool_parser::NativeToolFormat::Dsml { .. }
    );
    let mut config = ember_core::tool_parser::ParserConfig::new(format);
    config.reject_duplicate_parameters = true;
    config.declared_tools = Some(if plan.enforces_allowed_subset() {
        plan.callable().map(|decl| decl.name.clone()).collect()
    } else {
        plan.tools.iter().map(|decl| decl.name.clone()).collect()
    });
    config.selected_tool = plan.selected_name().map(str::to_string);
    config.require_call =
        (plan.required && frame != ChoiceFrame::RequiredAsAuto) || plan.selected_name().is_some();
    config.enforce_declared_tools = plan.enforces_allowed_subset();
    config.allow_parallel = plan.parallel.unwrap_or(true);
    config.schemas = Some(plan.take_parser_schemas());
    config.starts_in_tool_calls = frame == ChoiceFrame::CallBlock && dsml;
    if dsml {
        config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    }
    config
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogprobOutputMode {
    /// Materialize a `serde_json::Value` DOM inside `choices[0].logprobs`.
    Dom,
    /// Validate identically and serialize directly into `Vec<u8>` via
    /// `ChatContentWire::write_json_into` for buffered wire splicing.
    DeferredWire,
    /// Validate identically (`content_entries` + `ensure_finite` +
    /// `token_bytes_slice`) without materializing DOM or JSON bytes; the SSE
    /// finish tail only inspects `!choices[0]["logprobs"].is_null()`.
    ValidateOnly,
}

enum ProjectedLogprobs {
    None,
    Dom(serde_json::Value),
    DeferredWire(Vec<u8>),
    PresentOnly,
}

fn project_chat_logprobs(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    logprob_entries: &[TokenLogprob],
    start: usize,
    end: usize,
    request: &ChatLogprobRequest,
    mode: LogprobOutputMode,
    predecoded: Option<&IncrementalVisibleText>,
) -> Result<ProjectedLogprobs> {
    let projected = crate::logprobs_live::content_entries_borrowed_with_visible(
        tokenizer,
        out,
        logprob_entries,
        start,
        end,
        predecoded,
    )?;
    match mode {
        LogprobOutputMode::Dom => Ok(ProjectedLogprobs::Dom(projected_logprobs_value(
            projected.as_ref(),
            request,
            tokenizer,
        )?)),
        LogprobOutputMode::DeferredWire => {
            let wire =
                super::stream::projected_logprobs_wire(projected.as_ref(), request, tokenizer)?;
            let est = projected
                .len()
                .saturating_mul(request.plan.top.saturating_add(1))
                .saturating_mul(48)
                .saturating_add(32);
            let mut bytes = Vec::with_capacity(est);
            wire.write_json_into(&mut bytes);
            Ok(ProjectedLogprobs::DeferredWire(bytes))
        }
        LogprobOutputMode::ValidateOnly => {
            let _wire =
                super::stream::projected_logprobs_wire(projected.as_ref(), request, tokenizer)?;
            Ok(ProjectedLogprobs::PresentOnly)
        }
    }
}

/// One assistant turn before its chat or Responses envelope is chosen.
pub(super) struct ChatProjection {
    pub(super) finish: std::borrow::Cow<'static, str>,
    pub(super) message: serde_json::Value,
    text: String,
    response_logprobs: ProjectedLogprobs,
    pub(super) layout: ToolItemLayout,
    pub(super) reasoning_tokens: u64,
    pub(super) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    pub(super) stopped_by_string: bool,
    pub(super) tool_calls_count: u32,
    pub(super) frame_markers: u32,
}

impl ChatProjection {
    #[inline]
    pub(super) fn has_logprobs(&self) -> bool {
        !matches!(self.response_logprobs, ProjectedLogprobs::None)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project_chat_choice_with_streamed(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    out: &[u32],
    stopped_by_id: bool,
    logprob_request: Option<&ChatLogprobRequest>,
    logprob_entries: &[TokenLogprob],
    admitted: bool,
    stops: &[String],
    native_config: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    opens_thinking: bool,
    streamed: Option<StreamedFinish<'_>>,
    stream_tail: Option<StreamTailMode>,
) -> Result<ChatProjection> {
    let (pub_state, native_stream, streamed_reasoning_expected, cached_stops) = match streamed {
        Some(s) => (
            Some(s.publication),
            s.native,
            Some(s.reasoning_expected),
            s.cached_stops,
        ),
        None => (None, None, None, None),
    };
    // A prepared TP request may no longer carry `prompt` or `messages`.
    // Its parser config and reasoning preamble were both decided at admission.
    let parsed_tool_plan = if native_config.is_some() {
        None
    } else if admitted {
        crate::grammar_serve::tool_plan_admitted(req, false)
            .ok()
            .flatten()
    } else {
        crate::grammar_serve::tool_plan(req).ok().flatten()
    };
    // DSML needs the generated token's origin as well as its visible bytes:
    // the same spelling from plain BPE can be literal argument text.
    let want_provenance = native_config
        .as_deref()
        .is_some_and(|config| super::native::uses_dsml_provenance(config, tokenizer));
    let logprob_mode = if stream_tail.is_some() {
        LogprobOutputMode::ValidateOnly
    } else if admitted {
        LogprobOutputMode::DeferredWire
    } else {
        LogprobOutputMode::Dom
    };
    let matched_pub_state = pub_state.filter(|p| p.visible.matches_finalized(out, want_provenance));
    let added_owned: Option<Vec<std::ops::Range<usize>>>;
    let predecoded_owned: Option<IncrementalVisibleText> =
        if matched_pub_state.is_none() && !want_provenance && logprob_request.is_some() {
            let mut decoded = IncrementalVisibleText::default();
            decoded.reserve_for_ids(out.len());
            decoded.ingest(tokenizer, out, true)?;
            Some(decoded)
        } else {
            None
        };
    let (visible, added, reused_visible): (
        std::borrow::Cow<'_, str>,
        Option<&[std::ops::Range<usize>]>,
        bool,
    ) = if let Some(pub_state) = matched_pub_state {
        (
            std::borrow::Cow::Borrowed(pub_state.visible.text.as_str()),
            want_provenance.then_some(pub_state.visible.added.as_slice()),
            true,
        )
    } else if want_provenance {
        let mut decoded = IncrementalVisibleText::default();
        decoded.reserve_for_ids(out.len());
        decoded.ingest_native(tokenizer, out, true)?;
        added_owned = Some(decoded.added);
        (
            std::borrow::Cow::Owned(decoded.text),
            added_owned.as_deref(),
            false,
        )
    } else if let Some(decoded) = predecoded_owned.as_ref() {
        (std::borrow::Cow::Borrowed(decoded.text()), None, false)
    } else {
        (
            std::borrow::Cow::Owned(tokenizer.decode_visible(out)?),
            None,
            false,
        )
    };
    let predecoded_visible: Option<&IncrementalVisibleText> = if reused_visible {
        matched_pub_state.map(|p| &p.visible)
    } else {
        predecoded_owned.as_ref()
    };
    let visible_len = visible.len();
    let cached_base_close = if reused_visible {
        pub_state.and_then(|p| p.answer.finalized_close(out.len(), visible_len))
    } else {
        None
    };
    let compute_added_close =
        || super::render::collect_added_close_offsets(tokenizer, out, &visible, added);
    let stops_match_cached = reused_visible && cached_stops == Some(stops);

    // Zero-allocation SSE-tail fast path for plain (non-native, non-tool,
    // non-channel) streaming chat turns (including logprobs turns, validated
    // inline without allocating a DOM or JSON buffer): computes exact finish,
    // reasoning token count, and frame markers directly on borrowed slices
    // without allocating `content`, `reasoning_content`, or `text` Strings.
    if stream_tail.is_some()
        && native_config.is_none()
        && parsed_tool_plan.as_ref().is_none_or(|p| !p.constraining())
        && (tokenizer.special_id("<|channel>").is_none()
            || tokenizer.special_id("<channel|>").is_none())
    {
        let base_close = match cached_base_close {
            Some(close) => close,
            None => {
                let added_close = compute_added_close();
                ember_core::reasoning::reasoning_close_with_tokens(&visible, added_close.as_deref())
            }
        };
        let base_reasoning = base_close
            .map(|close| visible[..close.at].trim_end())
            .filter(|text| !text.is_empty());
        let unclosed_thinking = opens_thinking && base_close.is_none();
        let (answer_base, answer_slice, stopped_by_string, reasoning_tokens) = if unclosed_thinking
        {
            let cut = if stops_match_cached {
                pub_state
                    .and_then(|p| p.stops.finalized_cut(stops, 0, visible_len))
                    .unwrap_or_else(|| cut_at_stop(stops, &visible).map(str::len))
            } else {
                cut_at_stop(stops, &visible).map(str::len)
            };
            let end = cut.unwrap_or(visible_len);
            let preamble = &visible[..end];
            let tokens = if preamble.trim().is_empty() {
                0
            } else if cut.is_none() {
                out.len() as u64
            } else {
                visible_byte_token_end(tokenizer, out, end).map_or(0, |idx| (idx + 1) as u64)
            };
            (end, "", cut.is_some(), tokens)
        } else {
            let answer_raw = match base_close {
                Some(close) => visible[close.end()..].trim_start_matches('\n'),
                None => &visible,
            };
            let answer_base = visible_len - answer_raw.len();
            let cut = if stops_match_cached {
                pub_state
                    .and_then(|p| p.stops.finalized_cut(stops, answer_base, visible_len))
                    .unwrap_or_else(|| {
                        cut_at_stop(stops, answer_raw).map(|prefix| answer_base + prefix.len())
                    })
            } else {
                cut_at_stop(stops, answer_raw).map(|prefix| answer_base + prefix.len())
            };
            let answer_slice = match cut {
                Some(end) => &visible[answer_base..end],
                None => answer_raw,
            };
            let tokens = chat_reasoning_tokens_for_reply_from(
                tokenizer,
                out,
                base_close,
                base_reasoning.is_some(),
                base_reasoning,
            );
            (answer_base, answer_slice, cut.is_some(), tokens)
        };
        let response_logprobs = match logprob_request {
            Some(request) => project_chat_logprobs(
                tokenizer,
                out,
                logprob_entries,
                answer_base,
                answer_base + answer_slice.len(),
                request,
                logprob_mode,
                predecoded_visible,
            )?,
            None => ProjectedLogprobs::None,
        };
        let finish = if stopped_by_id || stopped_by_string {
            "stop"
        } else {
            "length"
        };
        let frame_markers = super::native::count_frame_markers(answer_slice);
        return Ok(ChatProjection {
            finish: std::borrow::Cow::Borrowed(finish),
            message: serde_json::Value::Null,
            text: String::new(),
            response_logprobs,
            layout: ToolItemLayout::default(),
            reasoning_tokens,
            anomaly: None,
            stopped_by_string,
            tool_calls_count: 0,
            frame_markers,
        });
    }

    if let Some(config) = native_config {
        let base_close = match cached_base_close {
            Some(close) => close,
            None => {
                let added_close = compute_added_close();
                ember_core::reasoning::reasoning_close_with_tokens(&visible, added_close.as_deref())
            }
        };
        let base_reasoning = base_close
            .map(|close| visible[..close.at].trim_end())
            .filter(|text| !text.is_empty());
        // The finish shares the lane's bytes, so it adopts the lane's latched
        // close decision: that is the only decision describing bytes already
        // published. The admission config already encodes the request's choice
        // frame, including `RequiredAsAuto` (`tool_choice: "required"` reads as
        // auto when thinking is on, as the official encoder renders it). A
        // non-streaming reply has no lane, so its probe below decides with that
        // same admission config: `stream` must not change the published answer.
        let can_reuse_close_split = reused_visible
            && streamed_reasoning_expected == Some(opens_thinking)
            && !config.starts_in_tool_calls;
        let split = base_close.filter(|&close| {
            if !opens_thinking {
                return false;
            }
            if can_reuse_close_split {
                if let Some(cached) = native_stream.as_deref().and_then(|n| n.close_split) {
                    return cached;
                }
            }
            super::native::native_close_is_boundary_with(&visible, close, added, || {
                // This probe starts at a marker in the output, never inside
                // a prompt-opened block. It keeps the admission choice frame,
                // `RequiredAsAuto` included, so a reply with no lane splits
                // exactly where a lane parsing the same bytes does.
                let mut open = (*config).clone();
                open.starts_in_tool_calls = false;
                Some(open)
            })
        });
        // Track the actual start in the original decode *before* the stop
        // shortens the suffix. Both the complete parse and any partial replay
        // must see the same token origins after stripping the preamble.
        let tool = if opens_thinking && split.is_none() {
            if reused_visible {
                pub_state
                    .and_then(|p| p.tool.finalized_tool(visible_len, added.is_some()))
                    .unwrap_or_else(|| super::native::native_tool_marker_marked(&visible, added))
            } else {
                super::native::native_tool_marker_marked(&visible, added)
            }
        } else {
            None
        };
        let base = split.map_or_else(
            || tool.unwrap_or(0),
            |close| visible_len - visible[close.end()..].trim_start_matches('\n').len(),
        );
        let cut = if stops_match_cached {
            pub_state
                .and_then(|p| p.stops.finalized_cut(stops, base, visible_len))
                .unwrap_or_else(|| {
                    cut_at_stop(stops, &visible[base..]).map(|prefix| base + prefix.len())
                })
        } else {
            cut_at_stop(stops, &visible[base..]).map(|prefix| base + prefix.len())
        };
        let end = cut.unwrap_or(visible_len);
        let stopped_by_string = cut.is_some();
        let (reasoning_slice, start) = if split.is_some() {
            (base_reasoning, base)
        } else if opens_thinking {
            let start = tool.unwrap_or(end);
            let preamble = &visible[..start];
            ((!preamble.trim().is_empty()).then_some(preamble), start)
        } else {
            (None, 0)
        };
        let answer = &visible[start..end];
        let response_logprobs = match logprob_request {
            Some(request) => project_chat_logprobs(
                tokenizer,
                out,
                logprob_entries,
                start,
                start + answer.len(),
                request,
                logprob_mode,
                predecoded_visible,
            )?,
            None => ProjectedLogprobs::None,
        };
        let pre_parsed = if reused_visible {
            native_stream.and_then(|n| n.take_reusable_parser(&config, start, end, added.is_some()))
        } else {
            None
        };
        let reply = super::native::native_tool_reply_inner(
            &serving.chat,
            config,
            answer,
            Some(start).zip(added),
            reasoning_slice,
            stopped_by_id,
            stopped_by_string,
            id,
            pre_parsed,
            stream_tail.is_some(),
            stream_tail.is_some_and(|mode| mode.tool_streamed),
        )?
        .expect("native_tool_reply_inner returns Some for Ok");
        let reasoning_for_count = match &reply.reasoning_text {
            super::native::NativeReasoningText::InMessage => reply
                .message
                .get("reasoning_content")
                .and_then(|value| value.as_str()),
            super::native::NativeReasoningText::None => None,
            super::native::NativeReasoningText::Base => reasoning_slice,
            super::native::NativeReasoningText::Owned(owned) => Some(owned.as_str()),
        };
        // A leading close marker only bounds `reasoning_tokens` when it
        // actually closed reasoning (`split.is_some()`), or when thinking was
        // closed at the prompt (`!opens_thinking`) and no native tool marker
        // precedes `base_close`, so a `</think>` literal inside tool arguments
        // never credits the enclosing tool call's tokens as reasoning.
        let valid_close = split.or_else(|| {
            (!opens_thinking)
                .then_some(base_close)
                .flatten()
                .filter(|close| {
                    super::native::native_tool_marker_marked(&visible, added)
                        .is_none_or(|tool_at| close.at < tool_at)
                })
        });
        let reasoning_tokens = chat_reasoning_tokens_for_reply_from(
            tokenizer,
            out,
            valid_close,
            valid_close.is_some() && base_reasoning.is_some(),
            reasoning_for_count,
        );
        return Ok(ChatProjection {
            finish: std::borrow::Cow::Owned(reply.finish),
            message: reply.message,
            text: reply.text,
            response_logprobs,
            layout: reply.layout,
            reasoning_tokens,
            anomaly: reply.anomaly,
            stopped_by_string,
            tool_calls_count: reply.tool_calls_count,
            frame_markers: reply.frame_markers,
        });
    }

    let added_close = compute_added_close();
    let (base_close, base_reasoning, base_answer) =
        split_answer_close_owned(tokenizer, out, visible.into_owned(), added_close.as_deref())?;
    let base_has_reasoning = base_reasoning.is_some();
    // Re-use the validated plan from above.
    let tool_plan = parsed_tool_plan.filter(|plan| plan.constraining());
    // When the rendered prompt opened `<think>` and generation ended (e.g. hit
    // `max_tokens` or EOS) without emitting a close marker, the unclosed text
    // belongs in `reasoning_content` with empty `content`, matching the
    // streaming projection, the native tool lane, the Gemma channel path, and
    // Flare's `ThinkReasoning::finish` (#2008).
    let unclosed_thinking =
        opens_thinking && base_close.is_none() && base_reasoning.is_none() && tool_plan.is_none();
    let (reasoning, start, answer, cut, stopped_by_string) = if unclosed_thinking {
        let mut reasoning_text = base_answer;
        let cut = cut_at_stop(stops, &reasoning_text).map(str::len);
        if let Some(end) = cut {
            reasoning_text.truncate(end);
        }
        let stopped_by_string = cut.is_some();
        let content_start = cut.unwrap_or(visible_len);
        let reasoning = (!reasoning_text.trim().is_empty()).then_some(reasoning_text);
        (
            reasoning,
            Some(content_start),
            String::new(),
            cut,
            stopped_by_string,
        )
    } else {
        // Where the stop came from: a stop id in the record, a client's
        // stop string, or the token budget running out.
        let start = visible_len.checked_sub(base_answer.len());
        let mut answer = base_answer;
        let cut = cut_at_stop(stops, &answer).map(str::len);
        if let Some(end) = cut {
            answer.truncate(end);
        }
        let stopped_by_string = cut.is_some();
        (base_reasoning, start, answer, cut, stopped_by_string)
    };
    let response_logprobs = match logprob_request {
        Some(request) => {
            let content_start = start.ok_or_else(|| {
                LogprobHttpError::invalid_output(
                    "answer content is not a suffix of the decoded token stream",
                )
            })?;
            project_chat_logprobs(
                tokenizer,
                out,
                logprob_entries,
                content_start,
                content_start + answer.len(),
                request,
                logprob_mode,
                predecoded_visible,
            )?
        }
        None => ProjectedLogprobs::None,
    };
    let mut layout = ToolItemLayout::default();
    let base_finish = if stopped_by_id || stopped_by_string {
        "stop"
    } else {
        "length"
    };
    let tool_call = tool_plan
        .as_ref()
        .and_then(|plan| crate::grammar_serve::parse_tool_call(plan, &answer));
    if tool_plan.is_some() && tool_call.is_none() && base_finish == "stop" {
        // The grammar ended normally, so its document is complete; an
        // answer that does not parse is an internal error, not a client
        // one.
        anyhow::bail!(
            "the tool-call grammar completed, but the answer is not one declared tool call"
        );
    }
    let (finish, message, text, tool_calls_count, frame_markers) = match tool_call {
        Some(call) => {
            layout.completed_calls = 1;
            (
                std::borrow::Cow::Borrowed("tool_calls"),
                crate::grammar_serve::tool_call_message(&call, &stamp.grammar_call_id()),
                String::new(),
                1u32,
                0u32,
            )
        }
        None => {
            let markers = super::native::count_frame_markers(&answer);
            let mut message = serde_json::Value::from_iter([
                ("role", serde_json::Value::from("assistant")),
                ("content", serde_json::Value::String(answer.clone())),
            ]);
            if let Some(r) = reasoning {
                message["reasoning_content"] = serde_json::Value::String(r);
            }
            (
                std::borrow::Cow::Borrowed(base_finish),
                message,
                answer,
                0u32,
                markers,
            )
        }
    };
    // The reasoning count follows the region `chat_reply` actually published:
    // a tool call with no `reasoning_content` has no reasoning region to report,
    // even if the model emitted a marker before the call. The count is always
    // present on Chat, with zero for an ordinary answer, matching the reference
    // `completion_tokens_details` contract.
    let published_reasoning = message
        .get("reasoning_content")
        .and_then(|value| value.as_str());
    let reasoning_tokens = if unclosed_thinking {
        if published_reasoning.is_none() {
            0
        } else if let Some(end) = cut {
            visible_byte_token_end(tokenizer, out, end).map_or(0, |idx| (idx + 1) as u64)
        } else {
            out.len() as u64
        }
    } else {
        chat_reasoning_tokens_for_reply_from(
            tokenizer,
            out,
            base_close,
            base_has_reasoning,
            published_reasoning,
        )
    };
    Ok(ChatProjection {
        finish,
        message,
        text,
        response_logprobs,
        layout,
        reasoning_tokens,
        anomaly: None,
        stopped_by_string,
        tool_calls_count,
        frame_markers,
    })
}

#[allow(clippy::too_many_arguments)]
fn chat_reply_inner(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    eos: EosPolicy,
    generated: usize,
    logprob_request: Option<&ChatLogprobRequest>,
    logprob_entries: &[TokenLogprob],
    elapsed: f64,
    media: &crate::modality::MediaSpans,
    defer_prompt_token_ids: bool,
    native_config: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    reasoning_expected: bool,
    streamed: Option<StreamedFinish<'_>>,
    stream_tail: Option<StreamTailMode>,
) -> Result<ChatReply> {
    let owned_stops;
    let stops: &[String] = match streamed.as_ref().and_then(|s| s.cached_stops) {
        Some(cached) => cached,
        None => {
            owned_stops = stop_strings(req);
            &owned_stops
        }
    };
    let ChatProjection {
        finish,
        message,
        text,
        response_logprobs,
        reasoning_tokens,
        anomaly,
        stopped_by_string,
        tool_calls_count,
        frame_markers,
        ..
    } = project_chat_choice_with_streamed(
        serving,
        tokenizer,
        req,
        id,
        stamp,
        out,
        stopped_by_id,
        logprob_request,
        logprob_entries,
        defer_prompt_token_ids,
        stops,
        native_config,
        reasoning_expected,
        streamed,
        stream_tail,
    )?;
    // Per-modality counts are additive to the documented usage shape: a
    // text-only request keeps exactly the fields every earlier release emitted.
    // For media, `prompt_tokens_details` gains the OpenAI field names and the
    // `ember` block carries the span breakdown a receipt can verify.
    let completion_tokens = chat_completion_tokens(eos, out.len(), generated);
    let build_full_usage = || {
        let mut usage = protocols::chat_usage(
            ids.len() as u64,
            completion_tokens as u64,
            resume.prefix_len as u64,
            reasoning_tokens,
        );
        if media.image_tokens > 0 {
            usage["prompt_tokens_details"]["image_tokens"] = serde_json::json!(media.image_tokens);
        }
        if media.audio_tokens > 0 {
            usage["prompt_tokens_details"]["audio_tokens"] = serde_json::json!(media.audio_tokens);
        }
        usage
    };
    if let Some(tail) = stream_tail {
        use serde_json::{Map, Value};
        let usage = if tail.include_usage {
            build_full_usage()
        } else {
            // Only `prompt_tokens`/`completion_tokens` (for `continuous_usage_stats`
            // and `include_timings`) and non-zero `reasoning_tokens` (for
            // `serve_log::reply_reasoning_tokens`) are ever read when
            // `!include_usage`; skip `prompt_tokens_details` and unused fields.
            let mut usage_map = Map::with_capacity(if reasoning_tokens > 0 { 3 } else { 2 });
            usage_map.insert("prompt_tokens".into(), Value::from(ids.len() as u64));
            usage_map.insert(
                "completion_tokens".into(),
                Value::from(completion_tokens as u64),
            );
            if reasoning_tokens > 0 {
                let mut details = Map::with_capacity(1);
                details.insert("reasoning_tokens".into(), Value::from(reasoning_tokens));
                usage_map.insert("completion_tokens_details".into(), Value::Object(details));
            }
            Value::Object(usage_map)
        };
        let ember = if tail.include_usage {
            super::wire::TypedEmberMeta::from_parts(serving, resume, elapsed).to_json_value(media)
        } else {
            Value::Object(Map::new())
        };
        // Move the projected fields: json! would serialize each owned subtree again.
        let logprobs_marker = match response_logprobs {
            ProjectedLogprobs::None => Value::Null,
            ProjectedLogprobs::Dom(v) => v,
            ProjectedLogprobs::DeferredWire(_) | ProjectedLogprobs::PresentOnly => {
                Value::Object(Map::new())
            }
        };
        let choice = Value::Object(Map::from_iter([
            ("message".into(), message),
            ("finish_reason".into(), Value::String(finish.into_owned())),
            ("logprobs".into(), logprobs_marker),
        ]));
        let resp = Value::Object(Map::from_iter([
            ("choices".into(), Value::Array(vec![choice])),
            ("usage".into(), usage),
            ("ember".into(), ember),
        ]));
        return Ok(ChatReply {
            body: resp,
            anomaly,
            stopped_by_string,
            deferred_prompt_token_ids: false,
            deferred_logprobs_json: None,
            tool_calls_count,
            frame_markers,
        });
    }
    use serde_json::{Map, Value};
    let usage = build_full_usage();
    let ember =
        super::wire::TypedEmberMeta::from_parts(serving, resume, elapsed).to_json_value(media);
    let (choice_logprobs, deferred_logprobs_json) = match response_logprobs {
        ProjectedLogprobs::None => (Value::Null, None),
        ProjectedLogprobs::Dom(logprobs) => (logprobs, None),
        ProjectedLogprobs::DeferredWire(bytes) => {
            // Non-null placeholder preserves `write_sse_tail_into`'s
            // `!choice0["logprobs"].is_null()` check for streaming replies that
            // did not take `StreamTailMode` (e.g. empty completion with
            // `!role_sent`), while `serialize_chat_reply_body_with_logprobs`
            // splices `bytes` directly onto the buffered HTTP wire.
            (Value::Object(Map::new()), Some(bytes))
        }
        ProjectedLogprobs::PresentOnly => (Value::Object(Map::new()), None),
    };
    let choice = Value::Object(Map::from_iter([
        ("index".into(), Value::from(0u64)),
        ("message".into(), message),
        ("text".into(), Value::String(text)),
        ("finish_reason".into(), Value::String(finish.into_owned())),
        ("logprobs".into(), choice_logprobs),
    ]));
    // Move projected subtrees directly (`json!` would re-serialize each owned Value).
    // `cached_tokens` lives in `prompt_tokens_details`, never at top level (docs/49).
    let mut resp = Value::Object(Map::from_iter([
        ("id".into(), Value::from(id)),
        ("object".into(), Value::from("chat.completion")),
        ("created".into(), Value::from(stamp.created())),
        ("model".into(), Value::from(serving.model_id.as_str())),
        ("choices".into(), Value::Array(vec![choice])),
        ("usage".into(), usage),
        ("ember".into(), ember),
    ]));
    // `return_token_ids` is a request-owned observation control
    // (`helios/src/server/observation.rs:31-38`; `http.rs:640-650` sets
    // `prompt_token_ids`, `choices[0].token_ids` and `reused_prompt_tokens`).
    // The buffered chat body can carry the same three fields without changing
    // content bytes or sampling.
    let return_token_ids = req
        .get("return_token_ids")
        .and_then(serde_json::Value::as_bool)
        == Some(true);
    let mut deferred_prompt_token_ids = false;
    if return_token_ids {
        if defer_prompt_token_ids {
            resp["prompt_token_ids"] = serde_json::Value::Null;
            deferred_prompt_token_ids = true;
        } else {
            resp["prompt_token_ids"] = serde_json::json!(ids);
        }
        resp["choices"][0]["token_ids"] = serde_json::json!(out);
        resp["reused_prompt_tokens"] = serde_json::json!(resume.prefix_len);
    }
    Ok(ChatReply {
        body: resp,
        anomaly,
        stopped_by_string,
        deferred_prompt_token_ids,
        deferred_logprobs_json,
        tool_calls_count,
        frame_markers,
    })
}

/// The Responses fields the reply adapter needs after the prompt has been built.
#[derive(Clone)]
pub(crate) struct ResponsesPlan {
    pub(crate) id: String,
    pub(crate) created_at: u64,
    pub(crate) metadata: serde_json::Value,
    pub(crate) parallel_tool_calls: bool,
    pub(crate) tool_choice: ResponsesToolChoice,
    pub(crate) tools: Option<std::sync::Arc<[serde_json::Value]>>,
}

impl ResponsesPlan {
    pub(crate) fn stream(&self, model: &str) -> ResponsesStream {
        let stream = ResponsesStream::new(
            self.id.clone(),
            self.created_at,
            model,
            self.metadata.clone(),
            self.parallel_tool_calls,
            self.tool_choice.clone(),
        );
        match &self.tools {
            Some(tools) => stream.with_tools(tools.clone()),
            None => stream,
        }
    }
}

/// A chat or completion request, parsed and tokenized: the part of a request that does
/// not touch the device. A batch parses every request this way first, then prefills and
/// decodes them together.
pub(crate) struct ChatInput {
    pub ids: Arc<Vec<u32>>,
    pub budget: i64,
    /// `ignore_eos`/`min_tokens`; a request-level stop policy (`docs/186`).
    pub eos: EosPolicy,
    /// Validated `stop_token_ids`/`stop_token_sequences` sequences. Single-id
    /// sequences are merged into the lane's terminal check; longer sequences
    /// are matched on the published token stream.
    pub token_stops: Vec<Vec<u32>>,
    pub sampling: ember_core::stage::Sampling,
    pub logprobs: Option<ChatLogprobRequest>,
    /// A grammar request's live state; `None` is unconstrained.
    pub grammar: Option<crate::grammar_serve::GrammarLane>,
    /// Speculative packed-mask structured output request (`response_format`),
    /// compiled at admission when attested packed grammar masks are active.
    pub packed_grammar: Option<ember_core::grammar::GrammarRequest>,
    /// Whether a tool call is grammar-constrained: content deltas are
    /// suppressed and the reply is the call, never streamed as text.
    pub tool: bool,
    /// A native-family tool request. The parser is created per lane; this is
    /// the immutable request plan (format, declared names, choice, bounds).
    pub native: Option<Arc<ember_core::tool_parser::ParserConfig>>,
    /// Whether the rendered prompt enables reasoning, so a streaming logprob
    /// projection must withhold content until the reasoning marker appears.
    pub reasoning_expected: bool,
    /// The last whole page at or before the last token a replay of this
    /// conversation reproduces ([`session_prompt_span`]). `0` when the prompt
    /// has no whole page there. When `shared_head` is true, holds the shared
    /// harness preamble boundary so cold admissions publish the preamble first
    /// (`#1032`).
    pub session_boundary: usize,
    /// This conversation's own whole-page pre-reasoning boundary
    /// (`session_prompt_span`) before `shared_head_choice` swaps in a shorter
    /// shared preamble. Warm admissions (`prefix_len >= session_boundary`)
    /// promote back to `own_session_boundary` (or `replay_anchor` under
    /// `--exact-continue`) so thinking-mode first turns never checkpoint past
    /// an open `<think>` tag.
    pub own_session_boundary: usize,
    /// Exact (possibly unaligned) pre-reasoning / pre-forced-prefix token
    /// count (`0 < replay_anchor < ids.len()`) when the renderer published an
    /// interior replay boundary strictly before the prompt end; `0` otherwise.
    pub replay_anchor: usize,
    /// Qualifying whole-page structural anchor (`>= STRUCTURAL_SHARED_MIN_PAGES`
    /// pages, preferring `shared_context_end` over `leading_system_end`) for
    /// single-pass dual-checkpoint prefill (`0` when absent).
    pub structural_shared_boundary: usize,
    /// Whether this request may checkpoint its prompt's exact end under
    /// `--exact-continue`: the boot flag is on and the renderer's
    /// `continues_marker` evidence held (under these render options the
    /// reply's assistant message re-renders with the marker the generation
    /// tail ends with, and no forced tool-call prefix follows). `false` for a
    /// literal prompt. The ladder, the store and the finalizer read it through
    /// [`Serving::prefix_exact`].
    pub exact_end_ok: bool,
    /// Whether `session_boundary` is the harness preamble every new
    /// conversation shares (a first turn whose private task tail is strictly
    /// smaller than that preamble), not this conversation's own boundary.
    /// Under `--exact-continue` such a turn stores the head rather than its
    /// exact end until the head is resident ([`Serving::keeps_exact_end`]).
    pub shared_head: bool,
    pub images: Vec<ember_core::VisionInputs>,
    pub audio: Option<ember_core::audio::AudioInputs>,
    /// The rendered prompt's per-modality spans, already validated against the
    /// token ids. Empty for text-only requests.
    pub media: crate::modality::MediaSpans,
    pub streaming: bool,
    /// Whether the stream asked for a usage chunk before `[DONE]`
    /// (`stream_options: {include_usage: true}`).
    pub include_usage: bool,
    /// Whether this request opted into per-request server-side `timings`
    /// (`"timings": true`, `"include_timings": true`, or `X-Ember-Timings`).
    pub include_timings: bool,
    /// Whether the client asked for cumulative counts during generation
    /// (`continuous_usage_stats` together with `include_usage`).
    pub continuous_usage_stats: bool,
    /// The request-level test switches this request asked for
    /// (`--allow-test-requests`); [`TestControls::default`] otherwise.
    pub test: TestControls,
    /// Optional request-level prefix-cache namespace salt (`"cache_salt"` and/or
    /// `X-Ember-Cache-Salt`). `None` keeps the boot's default serving namespace
    /// byte-for-byte.
    pub cache_salt: Option<crate::prefix_cache::CacheSalt>,
    /// Optional fail-fast prefix-cache admission guard
    /// (`X-Ember-Require-Exact-Prefix` / `X-Ember-Min-Cached-Tokens` or JSON).
    pub prefix_requirement: PrefixRequirement,
    /// Requested choice count (`n`, validated in `1..=MAX_CHAT_CHOICES`; `1` by default).
    pub n: usize,
}

impl ChatInput {
    /// Clones this input when unconstrained (`grammar.is_none()`), returning `None`
    /// for grammar-constrained requests whose state cannot be shared across ranks.
    pub(crate) fn try_clone_without_grammar(&self) -> Option<Self> {
        if self.grammar.is_some() || self.packed_grammar.is_some() {
            return None;
        }
        Some(Self {
            ids: Arc::clone(&self.ids),
            budget: self.budget,
            eos: self.eos,
            token_stops: self.token_stops.clone(),
            sampling: self.sampling.clone(),
            logprobs: self.logprobs.clone(),
            grammar: None,
            packed_grammar: None,
            tool: self.tool,
            native: self.native.clone(),
            reasoning_expected: self.reasoning_expected,
            session_boundary: self.session_boundary,
            own_session_boundary: self.own_session_boundary,
            replay_anchor: self.replay_anchor,
            structural_shared_boundary: self.structural_shared_boundary,
            exact_end_ok: self.exact_end_ok,
            shared_head: self.shared_head,
            images: self.images.clone(),
            audio: self.audio.clone(),
            media: self.media.clone(),
            streaming: self.streaming,
            include_usage: self.include_usage,
            include_timings: self.include_timings,
            continuous_usage_stats: self.continuous_usage_stats,
            test: self.test,
            cache_salt: self.cache_salt,
            prefix_requirement: self.prefix_requirement,
            n: self.n,
        })
    }
}

/// Whether this row owns an encoder tower and must take the single path instead of
/// joining a decode batch. A batch may contain any mix of text and tower rows: the
/// text rows wait in `lives`, while each tower row runs inline and its page-0 write
/// invalidates their stored prefix hits.
pub(crate) fn batch_row_is_tower(input: &ChatInput) -> bool {
    !input.images.is_empty() || input.audio.is_some()
}

/// Stage the accepted-token word a reference package validates but never names.
///
/// The maintenance kernel decides whether a state command is valid from a raw slot and
/// an accepted count: init and restore need `accepted == 1`, a snapshot needs `0`
/// (`ignition/recipes/qwen38/contract.py`, and `_stage` in `maintenance.py`). A package
/// built after the contract learned about them declares `state_accepted_tokens` as an
/// input; one built before that has no such buffer and the kernel reads the word 512
/// bytes past `state_num_ops`, where unwritten it is zero.
///
/// The word at +1024 is **not** part of the command block: on the Qwen3.5-0.8B package
/// that address is the `frame_index` buffer, so writing a raw slot there relocated every
/// completion record and made a refused init look accepted. Only +512 is written here.
pub(crate) fn state_word_override(s: &Session, graph: &str) -> Option<(u64, [u8; 4])> {
    let declared = ember_core::RequestFrame::address(&s.dir, "state_qsa_slots").is_some()
        || ember_core::RequestFrame::address(&s.dir, "state_accepted_tokens").is_some();
    if declared {
        return None;
    }
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, "state_num_ops")?;
    let base = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .map(|a| a.va)?;
    let snapshot = graph.starts_with("snapshot");
    let accepted: i32 = i32::from(!snapshot);
    Some((base + off + 512, accepted.to_le_bytes()))
}

pub(crate) fn stage_state_words(s: &mut Session, graph: &str, slot: i64) -> Result<()> {
    let _ = slot;
    if let Some((va, bytes)) = state_word_override(s, graph) {
        s.cuda.copy_htod(va, &bytes)?;
    }
    Ok(())
}

/// The one client-sampling control whose JSON type is not enough to prove it
/// can be staged: the seed is a `u64` in the official runtime
/// (`helios/src/server/request.rs:553-565`, commit `18b16e17`). Its `integer()`
/// does **not** filter `null` (unlike every float control), so `{"seed": null}`
/// is a 400, not the package default. A negative integer is an integer for the
/// wire type but not a seed.
///
/// Numeric sampling ranges are not typed here: the resolver owns them. On a
/// package with no declared temperature range the official clamp-or-pin rule
/// applies; on one that declares a range, `ember_core::SamplingPolicy`
/// returns the named refusal that `chat_input` preserves as a 400.
pub(crate) fn sampling_value_errors(req: &serde_json::Value) -> Vec<String> {
    let mut errors = Vec::new();
    if let Some(value) = req.get("seed") {
        if value.is_null() || (value.as_i64().is_none() && value.as_u64().is_none()) {
            errors.push("seed must be a non-negative integer".to_string());
        } else if value.as_i64().is_some_and(|seed| seed < 0) {
            errors.push(format!("seed = {value} must be a non-negative integer"));
        }
    }
    errors
}

/// Request controls this build cannot honor, with the reason each is refused
/// rather than silently ignored (`docs/49-http-request-controls.md`). A control
/// set to its neutral value (`n: 1`, `ignore_eos: false`, `logprobs: null`) is a
/// no-op and stays accepted.
#[cfg(test)]
pub(crate) fn request_control_errors(req: &serde_json::Value) -> Vec<String> {
    request_control_errors_with(req, false)
}

/// [`request_control_errors`] with the server's benchmark gate. Without
/// `--allow-ignore-eos`, `ignore_eos: true` and a non-zero `min_tokens` keep the
/// typed refusal; with it, both are accepted by name (`docs/186`).
#[cfg(test)]
pub(crate) fn request_control_errors_with(
    req: &serde_json::Value,
    allow_ignore_eos: bool,
) -> Vec<String> {
    request_control_errors_for(req, allow_ignore_eos, false, false)
}

/// [`request_control_errors_with`] for a route that knows its frontend.
/// `/v1/chat/completions` passes `dsml`, so a DSV41 package refuses the
/// `chat_template_kwargs.thinking`/`.preserve_thinking` spellings by name.
/// The top-level `thinking` object is a control on every protocol: DeepSeek's
/// Chat Completions API documents it, and the clients send it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn request_control_errors_for(
    req: &serde_json::Value,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    dsml: bool,
) -> Vec<String> {
    request_control_errors_inner(
        req,
        allow_ignore_eos,
        allow_test_requests,
        dsml,
        false,
        true,
    )
    .0
}

fn request_control_errors_inner(
    req: &serde_json::Value,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    dsml: bool,
    skip_stop_surface: bool,
    allow_multi_choice: bool,
) -> (Vec<String>, Option<TestControls>, Option<ReasoningControls>) {
    let mut errors = Vec::new();
    // The request-level test switches are a namespace, not one control: a boot
    // that did not opt in refuses the object whatever it carries, so a neutral
    // value cannot be used to probe for the switch.
    let parsed_test = match TestControls::parse(req, allow_test_requests) {
        Ok(controls) => Some(controls),
        Err(error) => {
            errors.push(error);
            None
        }
    };
    if !skip_stop_surface {
        if let Err(error) = validate_stop_surface(req, false) {
            errors.push(error.to_string());
        }
    }
    let present_non_null = |name: &str| req.get(name).is_some_and(|v| !v.is_null());
    if let Some(n) = req.get("n").and_then(|v| v.as_i64()) {
        if !allow_multi_choice {
            if n != 1 {
                errors.push(format!(
                    "n = {n}: this server answers one completion per request"
                ));
            }
        } else if n < 1 {
            errors.push(format!("n = {n}: n must be at least 1"));
        } else if n > MAX_CHAT_CHOICES as i64 {
            errors.push(format!(
                "n = {n}: at most {MAX_CHAT_CHOICES} choices are supported per request"
            ));
        }
    }
    // `seed`, `store`, `return_token_ids`, `functions`, `function_call`,
    // `web_search_options` and the token-stop controls are request-owned in the
    // official decoder, which rejects only `logit_bias` and `guided_json`
    // (`helios/src/server/protocol/decode.rs:662-667`). They are accepted here;
    // `seed` is carried in the sampling block for milestone CONFSAMPLING and
    // the token stops are validated by `stop_control_errors`.
    if let Some(bias) = req.get("logit_bias").filter(|v| !v.is_null()) {
        if !bias.as_object().is_some_and(serde_json::Map::is_empty) {
            errors.push(
                "logit_bias is not supported: no graph binds a per-token bias input, so a bias \
                 could not reach the sampler"
                    .to_string(),
            );
        }
    }
    if present_non_null("reasoning") {
        errors.push(
            "reasoning is not supported: the OpenRouter reasoning object is not parsed; use \
             reasoning_effort, thinking or chat_template_kwargs"
                .to_string(),
        );
    }
    // Output modalities other than text would need an audio/video decoder and
    // a response shape this route does not have. The neutral `["text"]` stays
    // accepted so a client that always sends the field works.
    if let Some(modalities) = req.get("modalities").and_then(|v| v.as_array()) {
        if modalities.iter().any(|mode| mode.as_str() != Some("text")) {
            errors.push(format!(
                "modalities {modalities:?} are not supported: only text output is served"
            ));
        }
    }
    if !allow_ignore_eos && req.get("ignore_eos").and_then(|v| v.as_bool()) == Some(true) {
        errors.push(
            "ignore_eos = true is not supported: the package's stop ids are honoured by the \
             sampler and the host loop alike"
                .to_string(),
        );
    }
    if req.get("continue_final_message").and_then(|v| v.as_bool()) == Some(true) {
        errors.push(
            "continue_final_message = true is not supported: the chat template renders whole \
             turns, not a continuation of the last one"
                .to_string(),
        );
    }
    if !allow_ignore_eos {
        if let Some(min_tokens) = req.get("min_tokens").and_then(|v| v.as_u64()) {
            if min_tokens > 0 {
                errors.push(format!(
                    "min_tokens = {min_tokens} is not supported: EOS suppression is only \
                     enabled by --allow-ignore-eos"
                ));
            }
        }
    }
    errors.extend(stream_option_errors(req));
    errors.extend(type_errors(req));
    let (reasoning_errs, parsed_reasoning) = reasoning_control_errors_inner(req, dsml);
    errors.extend(reasoning_errs);
    errors.extend(sampling_value_errors(req));
    errors.extend(budget_control_errors(req));
    (errors, parsed_test, parsed_reasoning)
}

/// `stream_options` carries one option today; anything else in it is refused
/// rather than dropped, because a dropped option looks like accepted behavior.
pub(crate) fn stream_option_errors(req: &serde_json::Value) -> Vec<String> {
    let Some(opts) = req.get("stream_options").filter(|value| !value.is_null()) else {
        return Vec::new();
    };
    let Some(obj) = opts.as_object() else {
        return vec!["stream_options must be an object".to_string()];
    };
    let mut errors = Vec::new();
    for (key, value) in obj {
        match key.as_str() {
            // Both options are request-owned in the official decoder
            // (`helios/src/server/observation.rs:31-49`). `continuous_usage_stats`
            // is meaningful only with `include_usage: true`; the pair is read by
            // `request_include_usage`/`request_continuous_usage`.
            "include_usage" | "continuous_usage_stats" => {
                if !value.is_boolean() && !value.is_null() {
                    errors.push(format!("stream_options.{key} must be a boolean"));
                }
            }
            _ => errors.push(format!(
                "stream_options.{key} is not supported: only include_usage and \
                 continuous_usage_stats are read"
            )),
        }
    }
    errors
}

/// `max_completion_tokens` is the current name for `max_tokens`; both are read,
/// and disagreeing values are refused instead of picking one quietly.
pub(crate) fn budget_control_errors(req: &serde_json::Value) -> Vec<String> {
    let mut errors = Vec::new();
    let mt = req.get("max_tokens");
    let mct = req.get("max_completion_tokens");
    for (name, raw) in [("max_tokens", mt), ("max_completion_tokens", mct)] {
        let Some(v) = raw else {
            continue;
        };
        if let Some(value) = v.as_i64() {
            if value <= 0 {
                errors.push(format!(
                    "{name} must be a positive integer (got {value}); the runtime                      would otherwise clamp it to one token"
                ));
                continue;
            }
        }
        if let Some(value) = v.as_u64() {
            if value == 0 {
                errors.push(format!(
                    "{name} must be a positive integer (got {value}); the runtime                      would otherwise clamp it to one token"
                ));
            } else if value > i32::MAX as u64 {
                // `helios/src/server/request.rs:438-452`: the limit is read as
                // u64, narrowed to u32 (a 400 on overflow), then required to be
                // 1..=i32::MAX. Both refusals are 400 invalid_request.
                errors.push(format!(
                    "{name} = {value} is outside the supported output limit 1..=2147483647 tokens"
                ));
            }
        }
    }
    match (mt.and_then(|v| v.as_i64()), mct.and_then(|v| v.as_i64())) {
        (Some(a), Some(b)) if a != b && a > 0 && b > 0 => {
            errors.push("max_tokens and max_completion_tokens disagree; send one".to_string())
        }
        _ => {}
    }
    errors
}

/// Whether the stream asked for a usage chunk before `[DONE]`
/// (`stream_options: {include_usage: true}`).
pub(crate) fn request_include_usage(req: &serde_json::Value) -> bool {
    req.get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Whether the stream asked for cumulative usage on every chunk
/// (`stream_options: {continuous_usage_stats: true}`). Like the reference
/// reader, the option is effective only when `include_usage` is also true.
pub(crate) fn request_continuous_usage(req: &serde_json::Value) -> bool {
    request_include_usage(req)
        && req
            .get("stream_options")
            .and_then(|o| o.get("continuous_usage_stats"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
}

/// The effective output budget.
///
/// An explicit control is used as sent (range and type errors are refused
/// earlier) and lowered to the remaining declared window.
/// An **omitted** control runs until stop, EOS or the remaining window this
/// boot backs: `window - prompt_len`, where `window` is the declared context
/// lowered to the mapped KV (`Serving::request_window_tokens`). That is the
/// value the card advertises as
/// `default_max_tokens` and caps the reservation to (`docs/91`, `docs/414`). A
/// prompt that fills the window has no room for any output and is refused as an
/// invalid output limit.
///
/// `declared` is the contract the refusal names; `window` is the bound the
/// request is served. They differ when the boot's mapped KV is narrower than
/// the declared context, and the refusal then states both instead of presenting
/// the mapped value as declared. `window == 0` means neither the package nor the
/// boot states a window: a contract boot refuses it, and a template boot is
/// bounded only by the page window and the wire limit.
pub(crate) fn effective_budget(
    explicit: Option<i64>,
    cap: Option<i64>,
    declared: u64,
    window: u64,
    prompt_len: usize,
    contract: bool,
) -> Result<i64> {
    if let Some(value) = explicit {
        return Ok(cap.map_or(value, |cap| value.min(cap)));
    }
    if contract && declared == 0 {
        anyhow::bail!(
            "--contract requires a parsed, nonzero declared context; a package that \
             declares none cannot silently skip the output-budget cap"
        );
    }
    let remaining = if window == 0 {
        i64::from(i32::MAX)
    } else {
        window.saturating_sub(prompt_len as u64) as i64
    };
    if remaining <= 0 {
        if declared != 0 && declared != window {
            anyhow::bail!(
                "output limit: the prompt fills the served {window}-token window (the \
                 package declares {declared}; this boot's KV backs {window}), leaving no \
                 room for an answer; shorten the prompt or send max_tokens within the window"
            );
        }
        if declared == 0 {
            anyhow::bail!(
                "output limit: the prompt fills the {window}-token window this boot backs, \
                 leaving no room for an answer; shorten the prompt or send max_tokens \
                 within the window"
            );
        }
        anyhow::bail!(
            "output limit: the prompt fills the package's declared {declared}-token \
             context, leaving no room for an answer; shorten the prompt or send \
             max_tokens within the window"
        );
    }
    Ok(cap.map_or(remaining, |cap| cap.min(remaining)))
}

/// Request-surface refusals decided before the logprob contract is parsed.
/// Precedence is route, then template replay; each is a pre-admission
/// `invalid_request` even on a package that declares no logprob buffers.
/// An MTP boot is not a refusal: the request is routed to the dense arm.
pub(crate) fn logprob_surface_refusal(
    path: &str,
    req: &serde_json::Value,
    contract: bool,
) -> Option<&'static str> {
    if !has_logprob_control(req) {
        return None;
    }
    if path != "/v1/chat/completions" {
        return Some(
            "generation logprobs are supported only by the chat completions and legacy \
             completions routes; this route is not a generation-logprob surface",
        );
    }
    if !contract {
        return Some(
            "generation logprobs require contract serving; restart ember serve with --contract",
        );
    }
    None
}

/// The two bindings flarepack PR #49's scored-prefill (prompt logprob)
/// surface names. The output table is `int32[frames, capacity, 3 + 2*K]`:
/// word 0 is the scored target id, word 1 its FP32 bits, word 2 its rank,
/// then `K` `(id, bits)` pairs.
pub(crate) const PROMPT_TARGET_BUFFER: &str = "prompt_target_tokens";
pub(crate) const PROMPT_LOGPROBS_BUFFER: &str = "prompt_logprobs";
/// `GraphOperation::ScoredPrefill` (`ember_core::contract::kind_name`).
pub(crate) const SCORED_PREFILL_KIND: u64 = 12;
/// Words before the first ranked pair in one `prompt_logprobs` row.
pub(crate) const PROMPT_LOGPROB_PREFIX_WORDS: usize = 3;
/// The protocol maximum for both `top_logprobs` and the scored surface's K.
pub(crate) const MAX_PROMPT_TOP_LOGPROBS: usize = 20;
/// One `ValueSource` enum value from the signed graph contract.
pub(crate) const PROMPT_TARGET_SOURCE: u64 = 39;

/// What a package declares for scored-prefill logprobs.
///
/// PR #49 emits the bindings and graph slots but no node that writes
/// `prompt_logprobs` (docs/87). Detecting the declaration separately from the
/// generation capability lets the request surface name exactly what is absent
/// instead of answering the generic `logprobs_unavailable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PromptLogprobSurface {
    /// Neither binding nor a `logprob{capacity}` graph is declared. This is
    /// every package ember served before PR #49 and must keep its old answer.
    Absent,
    /// Both bindings and at least one scored-prefill graph are declared and
    /// shape-checked. Serving still requires a graph that writes the output.
    Declared(PromptLogprobGeometry),
    /// Part or all of the declaration is present but does not form the
    /// surface PR #49 specifies. Ordinary requests still serve; logprob
    /// requests name this defect.
    Malformed(String),
}

/// The shape-checked scored-prefill declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptLogprobGeometry {
    /// Positions the shared table covers; the largest scored capacity.
    pub(crate) capacity: usize,
    /// Double-buffered frames.
    pub(crate) frames: usize,
    /// `int32` words per scored position (`3 + 2*top_k`).
    pub(crate) fields: usize,
    /// Alternatives stored per position.
    pub(crate) top_k: usize,
    /// `logprob{capacity}` graph names, ascending by capacity.
    pub(crate) graphs: Vec<String>,
}

impl PromptLogprobSurface {
    /// Derive the declaration from the plan's scheduler buffers and the
    /// package's signed graph contracts. This is the consumer mirror of
    /// flarepack's `LogprobReport`: names, shapes, the derived word width and
    /// the `prompt_target_tokens` input at `ValueSource` 39. It does not claim
    /// that any node writes the output; that is the producer gap docs/87
    /// records.
    pub(crate) fn from_parts(buffers: &[BufferBinding], graphs: &[GraphContract]) -> Self {
        let target = buffers.iter().find(|b| b.name == PROMPT_TARGET_BUFFER);
        let output = buffers.iter().find(|b| b.name == PROMPT_LOGPROBS_BUFFER);
        let scored: Vec<&GraphContract> = graphs
            .iter()
            .filter(|g| g.kind == SCORED_PREFILL_KIND)
            .collect();
        if target.is_none() && output.is_none() && scored.is_empty() {
            return Self::Absent;
        }
        let (Some(target), Some(output)) = (target, output) else {
            return Self::Malformed(format!(
                "the scored-prefill surface needs both {PROMPT_TARGET_BUFFER} and \
                 {PROMPT_LOGPROBS_BUFFER}"
            ));
        };
        if scored.is_empty() {
            return Self::Malformed(format!(
                "{PROMPT_TARGET_BUFFER}/{PROMPT_LOGPROBS_BUFFER} are declared without a \
                 logprob{{capacity}} graph"
            ));
        }
        if target.dtype != "int32" || target.shape.len() != 1 || target.shape[0] == 0 {
            return Self::Malformed(format!(
                "{PROMPT_TARGET_BUFFER} must be int32 [capacity]; got {} {:?}",
                target.dtype, target.shape
            ));
        }
        let capacity = target.shape[0] as usize;
        if output.dtype != "int32"
            || output.shape.len() != 3
            || output.shape[0] != 2
            || output.shape[1] as usize != capacity
        {
            return Self::Malformed(format!(
                "{PROMPT_LOGPROBS_BUFFER} must be int32 [2, {capacity}, fields]; got {} {:?}",
                output.dtype, output.shape
            ));
        }
        let frames = output.shape[0] as usize;
        let fields = output.shape[2] as usize;
        if !(PROMPT_LOGPROB_PREFIX_WORDS + 2
            ..=PROMPT_LOGPROB_PREFIX_WORDS + 2 * MAX_PROMPT_TOP_LOGPROBS)
            .contains(&fields)
            || fields.is_multiple_of(2)
        {
            return Self::Malformed(format!(
                "{PROMPT_LOGPROBS_BUFFER} fields {fields} is not 3 + 2*top_k for \
                 top_k 1..={MAX_PROMPT_TOP_LOGPROBS}"
            ));
        }
        let mut names = Vec::with_capacity(scored.len());
        for graph in scored {
            let Some(scored_capacity) = graph
                .name
                .strip_prefix("logprob")
                .and_then(|rest| rest.parse::<usize>().ok())
            else {
                return Self::Malformed(format!(
                    "scored-prefill graph {} is not named logprob{{capacity}}",
                    graph.name
                ));
            };
            if scored_capacity == 0 || scored_capacity > capacity {
                return Self::Malformed(format!(
                    "scored-prefill graph {} covers {scored_capacity} positions, outside the \
                     declared capacity {capacity}",
                    graph.name
                ));
            }
            if !graph.inputs.iter().any(|input| {
                input.name == PROMPT_TARGET_BUFFER && input.source == PROMPT_TARGET_SOURCE
            }) {
                return Self::Malformed(format!(
                    "scored-prefill graph {} does not bind {PROMPT_TARGET_BUFFER} from \
                     ValueSource {PROMPT_TARGET_SOURCE}",
                    graph.name
                ));
            }
            names.push((scored_capacity, graph.name.clone()));
        }
        names.sort_unstable();
        Self::Declared(PromptLogprobGeometry {
            capacity,
            frames,
            fields,
            top_k: (fields - PROMPT_LOGPROB_PREFIX_WORDS) / 2,
            graphs: names.into_iter().map(|(_, name)| name).collect(),
        })
    }
}

/// A typed 400 for a scored-prefill request that this build cannot serve.
/// Kept separate from `LogprobHttpError` because the latter owns the
/// generation-table contract and its constructors are private to
/// `logprobs_serve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptLogprobRefusal {
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl PromptLogprobRefusal {
    pub(crate) fn invalid(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub(crate) fn status(&self) -> &'static str {
        "400 Bad Request"
    }

    pub(crate) fn error_type(&self) -> &'static str {
        "invalid_request_error"
    }

    pub(crate) fn code(&self) -> &'static str {
        self.code
    }

    pub(crate) fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for PromptLogprobRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PromptLogprobRefusal {}

/// Whether the body asks for log probabilities. A neutral spelling is absent:
/// `logprobs: false`, `top_logprobs: 0` and an empty `logprob_token_ids` are the
/// values clients send when a feature toggle is off, and treating them as a
/// request made a non-contract server answer 400 before parsing. A malformed
/// value is not neutral; it falls through to the protocol parser's typed 400.
pub(crate) fn has_logprob_control(req: &serde_json::Value) -> bool {
    let logprobs = req.get("logprobs").and_then(serde_json::Value::as_bool) == Some(true);
    let top_logprobs = req
        .get("top_logprobs")
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|top| top > 0);
    let selection = req
        .get("logprob_token_ids")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|ids| !ids.is_empty());
    // `prompt_logprobs` is a vLLM extension where 0 is meaningful (chosen
    // token only), so any non-null integer stays a request.
    let prompt_logprobs = req
        .get("prompt_logprobs")
        .is_some_and(|value| !value.is_null());
    logprobs || top_logprobs || selection || prompt_logprobs
}

/// Validate a logprob request against a declared or malformed scored-prefill
/// surface. `None` is a request with no logprob control.
///
/// Protocol type/range failures win over the package's surface state, matching
/// the generation parser; the surface state then wins over any response-
/// shaping concern. Every branch is a named 400: the surface exists in the
/// package but PR #49 emits no node that writes it (docs/87).
pub(crate) fn prompt_logprob_refusal(
    req: &serde_json::Value,
    surface: &PromptLogprobSurface,
) -> Option<PromptLogprobRefusal> {
    if matches!(surface, PromptLogprobSurface::Absent) || !has_logprob_control(req) {
        return None;
    }
    let logprobs = match req.get("logprobs") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(value)) => Some(*value),
        Some(_) => {
            return Some(PromptLogprobRefusal::invalid(
                "invalid_request",
                "logprobs must be a boolean",
            ))
        }
    };
    let top = match optional_scored_top(req, "top_logprobs") {
        Ok(value) => value,
        Err(refusal) => return Some(refusal),
    };
    let prompt_top = match optional_scored_top(req, "prompt_logprobs") {
        Ok(value) => value,
        Err(refusal) => return Some(refusal),
    };
    let stream = req
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if prompt_top.is_some() && stream {
        return Some(PromptLogprobRefusal::invalid(
            "invalid_request",
            "prompt_logprobs are not available when stream=true; use echo with logprobs",
        ));
    }
    if top == Some(0) || prompt_top == Some(0) {
        return Some(PromptLogprobRefusal::invalid(
            "top_logprobs_must_be_positive",
            "top_logprobs = 0 asks for no alternatives; the scored-prefill surface \
             requires 1 through 20",
        ));
    }
    if top.is_some() && logprobs != Some(true) {
        return Some(PromptLogprobRefusal::invalid(
            "invalid_request",
            "top_logprobs requires logprobs: true",
        ));
    }
    if req
        .get("logprob_token_ids")
        .is_some_and(|value| !value.is_null())
    {
        if logprobs != Some(true) {
            return Some(PromptLogprobRefusal::invalid(
                "invalid_request",
                "logprob_token_ids requires logprobs: true",
            ));
        }
        return Some(PromptLogprobRefusal::invalid(
            "logprob_token_ids_unavailable",
            "the scored-prefill surface has no explicit token-id selection inputs",
        ));
    }
    if logprobs != Some(true) && prompt_top.is_none() {
        return None;
    }
    if logprobs == Some(true) && top.is_none() {
        return Some(PromptLogprobRefusal::invalid(
            "top_logprobs_required",
            "top_logprobs must be an integer from 1 through 20 when the package serves \
             the scored-prefill surface; send it with logprobs: true",
        ));
    }
    if req
        .get("response_format")
        .is_some_and(|value| !value.is_null())
    {
        return Some(PromptLogprobRefusal::invalid(
            "logprobs_grammar_unsupported",
            "logprobs with response_format are not supported on the scored-prefill surface: \
             the surface has no producer and the structured-output grammar is staged on the \
             same prefill launch, which this build does not claim",
        ));
    }
    match surface {
        PromptLogprobSurface::Declared(geometry) => Some(PromptLogprobRefusal::invalid(
            "logprobs_surface_unproduced",
            format!(
                "this package declares the scored-prefill logprob surface \
                 ({PROMPT_TARGET_BUFFER} int32[{}], {PROMPT_LOGPROBS_BUFFER} int32[{}, {}, {}], \
                 {}), but no emitted graph node writes {PROMPT_LOGPROBS_BUFFER}: flarepack \
                 PR #49 emits the bindings and graph slots without the device-side \
                 log-softmax/top-K reduction. Ember cannot serve logprobs from this package \
                 until the packager fills the table; use a package that declares \
                 completion_logprobs/logprob_requested instead",
                geometry.capacity,
                geometry.frames,
                geometry.capacity,
                geometry.fields,
                geometry.graphs.join(", "),
            ),
        )),
        PromptLogprobSurface::Malformed(detail) => Some(PromptLogprobRefusal::invalid(
            "logprobs_surface_malformed",
            format!("the package's scored-prefill logprob surface is malformed: {detail}"),
        )),
        PromptLogprobSurface::Absent => None,
    }
}

/// One optional `top_logprobs`-shaped control: absent/null is `None`, an
/// integer in `0..=20` is `Some`, and everything else is a named 400.
pub(crate) fn optional_scored_top(
    req: &serde_json::Value,
    name: &str,
) -> std::result::Result<Option<i64>, PromptLogprobRefusal> {
    let Some(value) = req.get(name).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some(value) = value.as_i64() else {
        return Err(PromptLogprobRefusal::invalid(
            "invalid_request",
            format!("{name} must be an integer from 1 through {MAX_PROMPT_TOP_LOGPROBS}"),
        ));
    };
    if value < 0 || value > MAX_PROMPT_TOP_LOGPROBS as i64 {
        return Err(PromptLogprobRefusal::invalid(
            "top_logprobs_out_of_range",
            format!(
                "{name} = {value} is outside the protocol's 0..={MAX_PROMPT_TOP_LOGPROBS}; \
                 the scored-prefill surface serves 1..={MAX_PROMPT_TOP_LOGPROBS}"
            ),
        ));
    }
    Ok(Some(value))
}

/// The request seam: generation-capability parse plus the scored-prefill
/// declaration. A generation surface (the QAD packs) keeps its existing path;
/// a prompt-only package is refused by name before any admission or SSE work.
#[cfg(test)]
pub(crate) fn chat_input_logprobs_with_surface(
    path: &str,
    req: &serde_json::Value,
    contract: bool,
    geometry: Option<&LogprobGeometry>,
    prompt: &PromptLogprobSurface,
) -> Result<Option<ChatLogprobRequest>> {
    chat_input_logprobs_with_claim(path, req, contract, geometry, None, prompt)
}

/// [`chat_input_logprobs_with_surface`] plus the boot's signed-producer verdict.
/// The verdict is consulted only after route/template and protocol parsing,
/// and only for a generation request; a declared-but-unproven table is a named
/// 400, not a generic "not available" and not an empty distribution.
pub(crate) fn chat_input_logprobs_with_claim(
    path: &str,
    req: &serde_json::Value,
    contract: bool,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
    prompt: &PromptLogprobSurface,
) -> Result<Option<ChatLogprobRequest>> {
    if let Some(message) = logprob_surface_refusal(path, req, contract) {
        anyhow::bail!(message);
    }
    if geometry.is_none() {
        // Protocol ranges/types win over the scored-prefill surface's own
        // named refusals: `top_logprobs=21` is invalid_request on every
        // package, including a declared or malformed prompt surface.
        crate::logprobs_serve::validate_chat_logprobs_protocol_request(req)
            .map_err(anyhow::Error::new)?;
        if let Some(refusal) = prompt_logprob_refusal(req, prompt) {
            return Err(anyhow::Error::new(refusal));
        }
    }
    crate::logprobs_serve::parse_chat_logprobs_with_surface(req, geometry, surface)
        .map_err(anyhow::Error::new)
}

/// The pre-admission structured-output refusals: template replay, then a package
/// with no validated grammar claim. Unconstrained requests on that package still
/// serve; only the grammar request is refused.
#[cfg(test)]
pub(crate) fn grammar_request_refusal(
    contract: bool,
    has_grammar_engine: bool,
    speculation: Speculation,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    grammar_request_refusal_for(contract, has_grammar_engine, false, speculation)
}

pub(crate) fn grammar_request_refusal_for(
    contract: bool,
    has_grammar_engine: bool,
    has_packed_grammar: bool,
    speculation: Speculation,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    if !contract {
        return Some(crate::grammar_serve::GrammarRefusal::invalid(
            "structured output requires contract serving; restart ember serve with --contract",
        ));
    }
    if has_packed_grammar && matches!(speculation, Speculation::On | Speculation::Only) {
        return None;
    }
    if !has_grammar_engine {
        return Some(crate::grammar_serve::GrammarRefusal::unsupported(
            "this package does not declare a grammar consumer, so structured output cannot \
             be offered; unconstrained requests are still served",
        ));
    }
    match speculation {
        Speculation::Off => None,
        Speculation::On => Some(crate::grammar_serve::GrammarRefusal::invalid(
            "structured output is not supported with the speculative serving path; \
             unconstrained requests are still served",
        )),
        Speculation::Only => Some(crate::grammar_serve::GrammarRefusal::invalid(
            "structured output is not supported with the speculative boot, and this package \
             has no dense decode graphs to serve it (it was exported for speculative decoding \
             only); unconstrained requests are still served",
        )),
    }
}

/// The pre-header boot refusals of the completion-group driver, in priority
/// order, each naming its escape; pinned by test.
pub(crate) fn completion_group_boot_refusal(
    multi_rank: bool,
    speculation: Speculation,
    contract: bool,
) -> Option<CompletionGroupRefusal> {
    if multi_rank {
        return Some(CompletionGroupRefusal::Protocol(
            ProtocolError::bad_request(
                "multiple prompts and n > 1 are not served by a multi-rank world: the \
                 completion-group driver has no step plan to agree a refused state; send \
                 one prompt per request",
            ),
        ));
    }
    match speculation {
        Speculation::Off => {}
        Speculation::On => {
            return Some(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request(
                    "multiple prompts and n > 1 are not supported with the speculative \
                     serving path; send one prompt per request",
                ),
            ));
        }
        Speculation::Only => {
            return Some(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request(
                    "multiple prompts and n > 1 are not supported with the speculative boot, \
                     and this package has no dense decode graphs to serve them (it was \
                     exported for speculative decoding only); send one prompt per request \
                     with n = 1",
                ),
            ));
        }
    }
    if !contract {
        return Some(CompletionGroupRefusal::Protocol(
            ProtocolError::bad_request(
                "multiple prompts and n > 1 require contract serving; restart ember serve \
                 with --contract",
            ),
        ));
    }
    None
}

/// Routes whose request body may carry a generation constraint. `/v1/messages`
/// is included because `messages_chat_body` maps `output_config.format` onto
/// the same `response_format` control; the Ollama generation rows are included
/// because their planner maps `format` onto the same control. `/v1/completions`
/// and `/v1/responses` keep their own refusal paths.
pub(crate) fn structured_output_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions" | "/v1/messages" | "/api/chat" | "/api/generate"
    )
}

/// A raw `prompt` token array, or `None` when the request uses prompt text.
///
/// Every id is checked before anything is staged: silently dropping a
/// non-integer and casting a too-large one used to put an id outside the
/// package's vocabulary into the prefill buffer, which faulted the CUDA
/// context on the gate package. Empty arrays are refused too, matching the
/// official runtime's `prompt must be text or a nonempty prompt/token array`;
/// accepting one produced a 200 with zero prompt and zero completion tokens.
pub(crate) fn raw_prompt_ids(req: &serde_json::Value, vocab: usize) -> Result<Option<Vec<u32>>> {
    let Some(value) = req.get("prompt").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some(items) = value.as_array() else {
        if value.is_string() {
            return Ok(None);
        }
        anyhow::bail!("prompt must be text or a nonempty prompt/token array");
    };
    if items.is_empty() {
        anyhow::bail!("prompt must be text or a nonempty prompt/token array");
    }
    // A batched `[[id, ...]]` prompt names the same single completion this
    // server answers; the first (and only supported) row is the prompt.
    let inner = match items.first() {
        Some(serde_json::Value::Array(_)) => {
            if items.len() > 1 {
                anyhow::bail!(
                    "prompt batches are not supported; send one prompt, not {}",
                    items.len()
                );
            }
            items[0].as_array().expect("the first item is an array")
        }
        _ => items,
    };
    if inner.is_empty() {
        anyhow::bail!("token prompts cannot be empty");
    }
    let mut ids = Vec::with_capacity(inner.len());
    for item in inner {
        let id = item
            .as_u64()
            .filter(|id| *id <= u32::MAX as u64)
            .ok_or_else(|| anyhow::anyhow!("prompt token IDs must be uint32"))?;
        let id = id as u32;
        if id as usize >= vocab {
            anyhow::bail!("token prompt must contain valid vocabulary IDs");
        }
        ids.push(id);
    }
    Ok(Some(ids))
}

/// The ids of a text completion with no tokens. The official runtime uses the
/// package's BOS token and refuses a package that does not carry one; a
/// zero-token prefill is not an answer.
pub(crate) fn packaged_bos(
    tokenizer: &ember_core::Tokenizer,
    frontend: &ember_core::FrontendSettings,
) -> Option<u32> {
    // The official runtime resolves `bos_token_id` from the package's own
    // `TokenizerSettings.bos_token` (`helios/src/frontend/mod.rs:458-462`);
    // the spellings below are the legacy fallback for packages that predate
    // that field. Gemma uses `<bos>`, Mistral/SentencePiece uses `<s>`,
    // Llama 3 uses `<|begin_of_text|>`, and DeepSeek V4.1 uses
    // `<｜begin▁of▁sentence｜>`.
    frontend
        .tokenizer
        .bos_token
        .as_deref()
        .and_then(|spelling| tokenizer.special_id(spelling))
        .or_else(|| {
            [
                "<bos>",
                "<s>",
                "<|begin_of_text|>",
                "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
            ]
            .into_iter()
            .find_map(|spelling| tokenizer.special_id(spelling))
        })
}

pub(crate) fn empty_completion_prompt(
    tokenizer: &ember_core::Tokenizer,
    frontend: &ember_core::FrontendSettings,
) -> Result<Vec<u32>> {
    packaged_bos(tokenizer, frontend)
        .map(|id| vec![id])
        .ok_or_else(|| anyhow::anyhow!("empty prompt requires a packaged BOS token"))
}

/// A literal completion's prompt ids, exactly as the official runtime builds
/// them: `frontend.encode(text, true)` for text, and the packaged BOS for an
/// empty prompt (`helios/src/server/request.rs:221-237`). A declared DeepSeek
/// V4.1 encoder uses the checkpoint tokenizer's own post-processor, which adds
/// no BOS; the legacy families keep the packaged-BOS prefix their tokenizer
/// post-processor would add.
pub(crate) fn literal_completion_prompt(
    tokenizer: &ember_core::Tokenizer,
    frontend: &ember_core::FrontendSettings,
    prompt: &str,
) -> Result<Vec<u32>> {
    let ids = tokenizer.encode(prompt)?;
    if ids.is_empty() {
        return empty_completion_prompt(tokenizer, frontend);
    }
    if frontend.prompt_encoder == Some(2) {
        return Ok(ids);
    }
    let mut ids = ids;
    if let Some(bos) = packaged_bos(tokenizer, frontend) {
        if ids.first() != Some(&bos) {
            ids.insert(0, bos);
        }
    }
    Ok(ids)
}

/// The completion route has no messages and no template: a missing or null
/// `prompt` is a request error, not a BOS-only completion. The official runtime
/// says so; ember used to fall through to an empty text prompt.
pub(crate) fn require_completion_prompt(req: &serde_json::Value, path: &str) -> Result<()> {
    if matches!(path, "/v1/completions" | "/api/generate")
        && req.get("prompt").filter(|value| !value.is_null()).is_none()
    {
        anyhow::bail!("prompt must be text or a nonempty prompt/token array");
    }
    Ok(())
}

/// The chat template cannot render a conversation with no messages, and the
/// route has no other prompt source. The official runtime refuses that request;
/// falling back to a synthetic user turn would answer a prompt the client never
/// sent.
pub(crate) fn reject_empty_conversation(
    req: &serde_json::Value,
    path: &str,
    has_raw_ids: bool,
) -> Result<()> {
    if !matches!(path, "/v1/chat/completions" | "/api/chat") || has_raw_ids {
        return Ok(());
    }
    let Some(messages) = req.get("messages").filter(|value| !value.is_null()) else {
        anyhow::bail!("messages must be an array");
    };
    let Some(messages) = messages.as_array() else {
        anyhow::bail!("messages must be an array");
    };
    if messages.is_empty() {
        anyhow::bail!(
            "Cannot apply chat template to an empty conversation. Provide at least one message."
        );
    }
    Ok(())
}

/// Final guard for both raw and rendered prompts: an id outside the packaged
/// vocabulary cannot be staged (the prefill would read past the token table).
/// Return the largest id (zero for an empty prompt) so subsequent guards can
/// rule out unreachable media/control ids without rereading the history.
pub(crate) fn validate_prompt_ids(ids: &[u32], vocab: usize) -> Result<u32> {
    let max = ids.iter().copied().max();
    if max.is_some_and(|id| id as usize >= vocab) {
        anyhow::bail!("token prompt must contain valid vocabulary IDs");
    }
    Ok(max.unwrap_or(0))
}

/// Refuse a prompt that carries a token the package's frontend excludes.
///
/// `FrontendContract.rejected_tokens` is the official runtime's input guard
/// (`helios/src/model/prompt.rs:45-50`). A text-only DeepSeek V4.1 package
/// names the image placeholder (129264): the package has no vision tower, so
/// a prompt that still contains the placeholder must be refused instead of
/// staged as text. The guard runs after image spans are expanded, so a
/// vision package that declares the same placeholder for other reasons is
/// not refused on a legitimate image request.
pub(crate) fn refuse_rejected_prompt_tokens(ids: &[u32], rejected: &[u32]) -> Result<()> {
    if let Some(token) = rejected.iter().find(|token| ids.contains(token)) {
        anyhow::bail!(
            "the prompt contains token {token}, which the package's frontend contract \
             excludes (FrontendContract.rejected_tokens)"
        );
    }
    Ok(())
}

/// The `chat_input` refusal for an explicit `tools: []` on a package whose own
/// template can serve tools. Kept as a pure seam so the X6 admission row is
/// tested without a device or a `Serving` value.
pub(crate) fn native_empty_tools_refusal(
    plan: Option<&crate::grammar_serve::ToolPlan>,
    native_available: bool,
) -> Result<(), crate::grammar_serve::GrammarRefusal> {
    if plan.is_some_and(|plan| plan.tools.is_empty()) && native_available {
        return Err(crate::grammar_serve::GrammarRefusal::invalid(
            "tools must declare at least one function",
        ));
    }
    Ok(())
}

/// `parallel_tool_calls: false` is not a variable in the shipped checkpoint
/// template. `chat_input` states the policy in the first system turn, creating
/// one when the conversation has no system message. The reference does the same
/// for `tool_choice: required`; putting it first makes it part of the system
/// contract rather than a suffix after a user turn.
pub(crate) fn apply_native_parallel_policy(
    messages: &mut Vec<ember_core::Message>,
    plan: &crate::grammar_serve::ToolPlan,
) {
    if plan.parallel != Some(false) {
        return;
    }
    let policy = "Call at most one function.";
    match messages.first_mut() {
        Some(message) if message.role == "system" => {
            message.content = format!("{policy}\n\n{}", message.content);
        }
        _ => messages.insert(0, ember_core::Message::system(policy)),
    }
}

/// The `response_format` value a native prompt renders.
///
/// A text, regex or absent format adds nothing. `json_object` renders its
/// marker object (`helios/src/server/request.rs:166-168`). A `json_schema`
/// format is not a frontend option: the official runtime appends it to the
/// leading system turn as an instruction before rendering
/// (`helios/src/server/request.rs:155-176`), which
/// [`request_messages_for_dsml`] does.
pub(crate) fn prompt_response_format(req: &serde_json::Value) -> Option<serde_json::Value> {
    let format = req.get("response_format")?;
    match format.get("type").and_then(|value| value.as_str()) {
        Some("json_object") => Some(serde_json::json!({"type": "json_object"})),
        _ => None,
    }
}

/// Whether the prompt that `chat_input` rendered opens a reasoning block.
///
/// This is deliberately *one* function for the render gate and the reasoning
/// split. The renderer forces thinking off for a literal prompt (there is no
/// template), a legacy tool grammar, and a non-DSML native tool turn; the
/// DSML native tool turn follows the request's `thinking` control. The gate
/// must use the same decision, or a turn with the serving default set to
/// thinking would withhold its JSON waiting for a `</think>` the prompt never
/// opened.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn reasoning_preamble_expected(
    chat: &crate::chat_frontend::ChatFrontend,
    literal_prompt: bool,
    legacy_tool: bool,
    native_tool: bool,
    req: &serde_json::Value,
    boot_thinking: Option<bool>,
) -> Result<bool> {
    let force_off = literal_prompt || legacy_tool || (native_tool && !chat.is_dsml());
    let thinking = if force_off {
        Some(false)
    } else {
        // Follow the same controls the renderer applies, including the
        // DSML-recipe effort aliases.
        let mut opts = ember_core::RenderOptions {
            enable_thinking: boot_thinking,
            ..ember_core::RenderOptions::default()
        };
        apply_reasoning_controls(&mut opts, req, chat.is_dsml())?;
        opts.enable_thinking
    };
    Ok(chat.prompt_opens_thinking(thinking))
}

fn reasoning_preamble_expected_from(
    chat: &crate::chat_frontend::ChatFrontend,
    literal_prompt: bool,
    legacy_tool: bool,
    native_tool: bool,
    controls: &ReasoningControls,
    boot_thinking: Option<bool>,
) -> Result<bool> {
    let force_off = literal_prompt || legacy_tool || (native_tool && !chat.is_dsml());
    let thinking = if force_off {
        Some(false)
    } else {
        let mut opts = ember_core::RenderOptions {
            enable_thinking: boot_thinking,
            ..ember_core::RenderOptions::default()
        };
        apply_reasoning_controls_from(&mut opts, controls, chat.is_dsml())?;
        opts.enable_thinking
    };
    Ok(chat.prompt_opens_thinking(thinking))
}

/// How the DSML prompt frames the request's tool choice ([`ChoiceFrame`]).
///
/// Thinking off: a required or named `tool_choice` ends the prompt inside an
/// opened call block, so the model can only continue with an invoke. The
/// official encoder does this for `required` (`helios/src/frontend/
/// deepseek.rs:275-280`, `helios/src/model/prompt.rs:356-372`). A named choice
/// gets the same block: its declarations are already filtered to the named
/// tool. Thinking on: the model opens a reasoning block before any call, so
/// nothing is forced. `required` is then `auto`, as in the official encoder,
/// and a named choice is still enforced at completion, as official does.
pub(crate) fn choice_frame(
    dsml: bool,
    plan: &crate::grammar_serve::ToolPlan,
    opts: &ember_core::RenderOptions,
) -> ChoiceFrame {
    let thinking = opts
        .enable_thinking
        .unwrap_or(opts.style.thinking_by_default);
    let named = plan.selected_name().is_some();
    match (dsml, thinking) {
        (true, false) if plan.required || named => ChoiceFrame::CallBlock,
        (true, true) if plan.required && !named => ChoiceFrame::RequiredAsAuto,
        _ => ChoiceFrame::Open,
    }
}

/// [`choice_frame`] for a chat request rendered from `render`, the serving
/// defaults: the same controls `chat_input` applies before
/// [`prepare_native_render`]. A literal token prompt is not rendered, so its
/// choice stays [`ChoiceFrame::Open`].
#[cfg(test)]
pub(crate) fn native_choice_frame(
    chat: &crate::chat_frontend::ChatFrontend,
    render: &ember_core::RenderOptions,
    plan: &crate::grammar_serve::ToolPlan,
    req: &serde_json::Value,
) -> Result<ChoiceFrame> {
    if req.get("prompt").is_some_and(|prompt| prompt.is_array()) {
        return Ok(ChoiceFrame::Open);
    }
    let mut opts = render.clone();
    apply_reasoning_controls(&mut opts, req, chat.is_dsml())?;
    Ok(choice_frame(chat.is_dsml(), plan, &opts))
}

/// The declarations and render inputs `render_native_prompt` derives from the
/// request's tool and format controls.
///
/// Canonical declarations can be borrowed from the validated request.
struct NativeRenderPlan<'a> {
    key: crate::prompt_token_cache::RenderKey<'a>,
    /// How the render framed the tool choice; the parser plan consumes it.
    frame: ChoiceFrame,
}

/// Apply the request's native tool and format controls to `opts` and return
/// the declarations and render key the call will use.
///
/// The DSML scoping is intentional: only that frontend's prompt is justified
/// by the production recipe. A named `tool_choice` filters declarations and
/// `response_format` renders only there; the other native templates keep the
/// whole tool list and their prior options.
enum NativeToolsInput<'a> {
    FromReq,
    RawSlice(&'a [serde_json::Value]),
    Precomputed(&'a [serde_json::Value]),
    SharedDsml(Arc<[serde_json::Value]>),
}

fn prepare_native_render<'a>(
    chat: &crate::chat_frontend::ChatFrontend,
    plan: Option<&crate::grammar_serve::ToolPlan>,
    req: &'a serde_json::Value,
    tools_input: NativeToolsInput<'a>,
    opts: &mut ember_core::RenderOptions,
) -> NativeRenderPlan<'a> {
    let dsml = chat.is_dsml();
    let declarations = plan.map_or_else(Default::default, |plan| match tools_input {
        NativeToolsInput::Precomputed(decls) => {
            crate::prompt_token_cache::RenderTools::Borrowed(decls)
        }
        NativeToolsInput::SharedDsml(decls) => {
            crate::prompt_token_cache::RenderTools::Shared(decls)
        }
        NativeToolsInput::RawSlice(raw) => crate::prompt_token_cache::RenderTools::from_cow(
            plan.render_declarations_from_slice(Some(raw), dsml),
        ),
        NativeToolsInput::FromReq => {
            crate::prompt_token_cache::RenderTools::from_cow(plan.render_declarations(req, dsml))
        }
    });
    let frame = plan.map_or(ChoiceFrame::Open, |plan| choice_frame(dsml, plan, opts));
    if plan.is_some() {
        opts.tool_choice_required = frame == ChoiceFrame::CallBlock;
    }
    if dsml {
        opts.response_format = prompt_response_format(req);
    }
    // The key names everything except the messages that can change the
    // rendered bytes. `Case::from_serving` resolves thinking and drop-thinking
    // from these options; the declarations and format are copied into the
    // leading system turn.
    let key = crate::prompt_token_cache::RenderKey {
        thinking: opts
            .enable_thinking
            .unwrap_or(opts.style.thinking_by_default),
        drop_thinking: !opts.preserve_thinking.unwrap_or(false),
        effort: opts.reasoning_effort.clone(),
        tool_choice_required: opts.tool_choice_required,
        response_format: opts.response_format.clone(),
        tools: declarations,
    };
    NativeRenderPlan { key, frame }
}

/// Render one native frontend prompt with the request's tool and format
/// controls. Shared by `/tokenize` and the conformance harness so they do not
/// reimplement the renderer path.
///
/// Production `chat_input` calls [`prepare_native_render`] itself because it
/// also keys the rendered prefix for the admission render cache.
pub(crate) fn render_native_prompt(
    chat: &crate::chat_frontend::ChatFrontend,
    messages: &[ember_core::Message],
    plan: Option<&crate::grammar_serve::ToolPlan>,
    req: &serde_json::Value,
    opts: &mut ember_core::RenderOptions,
) -> Result<ember_core::dsml::RenderedPrompt, crate::grammar_serve::GrammarRefusal> {
    let prepared = prepare_native_render(chat, plan, req, NativeToolsInput::FromReq, opts);
    chat.render_prompt(messages, plan.map(|_| prepared.key.tools.as_ref()), opts)
}

/// A JSON integer as the `i128` the official `top_k` clamp uses. A JSON
/// float is not an integer here (`request.rs:510-522` rejects it with
/// "top_k must be an integer").
pub(crate) fn json_integer(value: &serde_json::Value) -> Option<i128> {
    value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
}

pub(crate) fn chat_input(
    serving: &Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    path: &str,
) -> Result<ChatInput> {
    chat_input_with(serving, tokenizer, req, path)
}

pub(crate) fn chat_input_with<C: super::dp_ep_prep::ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    path: &str,
) -> Result<ChatInput> {
    match chat_input_with_raw(serving, tokenizer, req, path, None, false)? {
        super::raw_body_cache::ChatInputRawOutcome::Admitted(input, _) => Ok(input),
        super::raw_body_cache::ChatInputRawOutcome::Fallback => {
            unreachable!("chat_input_with_raw without prematched data never returns Fallback")
        }
    }
}

pub(crate) fn chat_input_with_raw<C: super::dp_ep_prep::ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    path: &str,
    prematched: Option<&super::raw_body_cache::PrematchedChatRaw>,
    record_raw_hint: bool,
) -> Result<super::raw_body_cache::ChatInputRawOutcome> {
    let pm_msgs = prematched.and_then(|p| p.messages.as_ref());
    let pm_tools = prematched.and_then(|p| p.tools.as_ref());
    // The handler may receive `/v1/chat/completions?trace=1` or an alias
    // spelling (`/chat/completions`); neither the query nor the spelling is
    // part of any route decision. Normalize once here, not per caller, so
    // structured output, logprobs, tools and conversation checks see the
    // canonical path on the single path and on both batch seams alike.
    let path = canonical_route(path.split('?').next().unwrap_or(path));
    // This is deliberately the first request-specific parse: protocol/capability
    // failures retain their docs/35 code and happen before tokenization,
    // admission, GPU work or an SSE header. Route, template replay and MTP are
    // surface decisions and precede the package capability check.
    let logprobs = chat_input_logprobs_with_claim(
        path,
        req,
        serving.contract(),
        serving.logprob_geometry(),
        serving.logprob_surface_error(),
        serving.prompt_logprob_surface(),
    )?;
    let grammar_schema =
        crate::grammar_serve::response_format_schema(req).map_err(anyhow::Error::new)?;
    // The official string-stop rules are validated before rendering or GPU
    // work (`helios/src/server/request.rs:315-322`). Shape errors are already
    // refused by `request_control_errors_with`; grammar-constrained answers
    // cannot be cut by a client stop.
    validate_stop_surface(req, grammar_schema.is_some())?;
    // Structural tool validation precedes every capability check: a malformed
    // `tools` body names its offender even on a package that cannot serve tools.
    let allow_tools_with_response_format = serving.chat().is_dsml()
        && serving.packed_grammar_engine().is_some()
        && matches!(
            serving.speculation_mode(),
            super::speculative_only::Speculation::On | super::speculative_only::Speculation::Only
        );
    let tool_plan = if let Some(cached_tools) = pm_tools {
        cached_tools.plan_from_controls_for(req, allow_tools_with_response_format)
    } else if serving.chat().is_native() {
        serving
            .native_schemas()
            .plan_for(req, allow_tools_with_response_format)
    } else {
        crate::grammar_serve::tool_plan(req)
    }
    .map_err(anyhow::Error::new)?;
    let new_tool_call_ids = if let Some(pm) = pm_msgs {
        crate::grammar_serve::validate_tool_history_suffix(
            &pm.seen_tool_call_ids,
            pm.prefix_len,
            &pm.suffix,
        )
        .map_err(anyhow::Error::new)?
    } else {
        crate::grammar_serve::validate_tool_history(req).map_err(anyhow::Error::new)?;
        Vec::new()
    };
    if grammar_schema.is_some() && !structured_output_route(path) {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(
                "structured output is supported only by the chat completions and messages routes",
            ),
        ));
    }
    if tool_plan
        .as_ref()
        .is_some_and(|plan| plan.constraining() || plan.required || plan.selected_name().is_some())
    {
        if let Some(refusal) = crate::grammar_serve::tool_route_refusal(path) {
            return Err(anyhow::Error::new(refusal));
        }
    }
    // A shipped native template owns its tool syntax. A legacy renderer keeps
    // the JSON grammar (and its one-call/stop/history refusals). The two paths
    // never mix: a native request is not grammar-constrained to JSON and a
    // legacy request never claims a native parser.
    let constraining_plan = tool_plan.as_ref().filter(|plan| plan.constraining());
    let native_format = constraining_plan.and_then(|_| serving.chat().native_format());
    let native_plan = constraining_plan.filter(|_| native_format.is_some());
    let legacy_tool = constraining_plan.filter(|_| native_format.is_none());
    let tool_constrained = legacy_tool.is_some();
    // The pre-registered X6 row requires `tools: []` to be a typed request
    // error on a package that can serve tools; a neutral empty declaration is
    // otherwise indistinguishable from "no tools" to a client that meant to
    // offer a menu. Packages with no tool surface keep their capability refusal.
    if let Err(refusal) = native_empty_tools_refusal(
        tool_plan.as_ref(),
        serving.chat().native_format().is_some() && serving.chat().refusal().is_none(),
    ) {
        return Err(anyhow::Error::new(refusal));
    }
    // A constrained answer is only schema-valid if the grammar, not a client
    // stop, ended it. Native tool lanes are not grammar-constrained and keep
    // stop-string composition; the JSON grammar and response_format paths keep
    // PR195's structural refusal.
    let constrained = grammar_schema.is_some() || legacy_tool.is_some();
    if constrained {
        if let Some(reason) = structured_stop_refusal(true, &stop_strings(req)) {
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(reason),
            ));
        }
    }
    if let Some(plan) = native_plan {
        if !serving.contract() {
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "native tool calls require --contract serving; template replay has no \
                     parser lane",
                ),
            ));
        }
        if let Some(refusal) = serving.chat().refusal() {
            return Err(anyhow::Error::new(refusal.clone()));
        }
        if plan.neutral() {
            // Unreachable: neutral plans never constrain. Kept explicit so a
            // future widening cannot send an empty declaration to a parser.
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "an empty tools declaration is not a tool request",
                ),
            ));
        }
    } else if let Some(plan) = legacy_tool {
        if serving.render().style.format != ember_core::chat::ChatFormat::ImStart {
            // Only the im_start template has a place for the tool block; another
            // family's markers carry no role the model was trained to read a tool
            // contract from, so a silent text-only answer would be a lie.
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "this package's chat template has no tool block, so tool calls cannot be \
                     offered; unconstrained requests are still served",
                ),
            ));
        }
        if plan.parallel == Some(true) {
            // The legacy JSON grammar emits exactly one call. The native
            // families implement both the opt-in and the opt-out; this path
            // must not claim them.
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "parallel_tool_calls = true is not supported by this package's JSON \
                     tool grammar",
                ),
            ));
        }
        if crate::grammar_serve::non_empty_stop(req) {
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "stop cannot be combined with tools: a stop string would cut the enforced \
                     tool-call JSON",
                ),
            ));
        }
    }
    // A native family renders tool history through its own template; a legacy
    // text renderer has no such block, so it keeps the typed refusal instead of
    // silently dropping earlier calls and results.
    if !serving.chat().is_native() {
        if let Some(refusal) = crate::grammar_serve::tool_history_refusal(req) {
            return Err(anyhow::Error::new(refusal));
        }
    }
    let schema = match legacy_tool {
        // One grammar per request: `tool_plan` already refused a combination
        // with `response_format`.
        Some(plan) => Some(crate::grammar_serve::tool_grammar(plan)),
        None => grammar_schema,
    };
    let (grammar, packed_grammar) = match schema {
        Some(schema) => {
            let use_packed = legacy_tool.is_none()
                && serving.packed_grammar_engine().is_some()
                && matches!(
                    serving.speculation_mode(),
                    super::speculative_only::Speculation::On
                        | super::speculative_only::Speculation::Only
                );
            if let Some(refusal) = grammar_request_refusal_for(
                serving.contract(),
                serving.grammar().is_some(),
                use_packed,
                serving.speculation_mode(),
            ) {
                return Err(anyhow::Error::new(refusal));
            }
            if use_packed {
                let engine = serving.packed_grammar_engine().expect("checked above");
                let req = crate::grammar_serve::compile_speculative_grammar(engine, schema)
                    .map_err(anyhow::Error::new)?;
                (None, Some(req))
            } else {
                let boot = serving.grammar().expect("checked above");
                let lane = crate::grammar_serve::GrammarLane::new(&boot.engine, schema)
                    .map_err(anyhow::Error::new)?;
                (Some(lane), None)
            }
        }
        None => (None, None),
    };
    let dsml_frontend = serving.chat().is_dsml();
    let base_path = path.split('?').next().unwrap_or(path);
    let allow_multi_choice = matches!(base_path, "/v1/chat/completions" | "/chat/completions");
    let (controls, parsed_test, parsed_reasoning) = request_control_errors_inner(
        req,
        serving.allow_ignore_eos(),
        serving.allow_test_requests(),
        dsml_frontend,
        true,
        allow_multi_choice,
    );
    if !controls.is_empty() {
        // A typed refusal keeps the named control on the wire. A plain anyhow
        // message goes through `safe_request_message`, which replaces any
        // detail containing a slash with "invalid request" (the advice here
        // often names `tools/tool_calls`), so the client would not learn which
        // field it must change.
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(format!(
                "unsupported request control(s): {}",
                controls.join("; ")
            )),
        ));
    }
    // The control pass above already validated and parsed `ember_test` and
    // reasoning controls; reuse them without re-walking `req`.
    let test = parsed_test
        .unwrap_or_default()
        // The boot self-test's requests are internal traffic. The gate admits
        // nothing else during its window, so this makes every admitted
        // request take the cacheless single path exactly as
        // `ember_test {session_cache: false}` does.
        .self_test_window(crate::serve::self_test::window_active(serving.self_test()));
    let parsed_reasoning = parsed_reasoning.unwrap_or_default();
    // The cache bypass and the dense arm are single-path contract features.
    // A template-replay boot has a different ladder and its own legacy prefix
    // cache, so accepting the fields there would silently ignore them. The
    // self-test is not a client control: it runs on every boot and must not
    // be refused by a template-replay package.
    if test.needs_single_path() && !serving.contract() && !test.is_self_test() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(
                "ember_test.session_cache and ember_test.mtp require --contract serving: the \
                 template-replay path has no contract staging and its legacy prefix cache \
                 cannot honour the bypass",
            ),
        ));
    }
    // The spelled effort must be renderable by this package's template, not
    // merely by some frontend: a numeric budget on a legacy frontend is a
    // named 400 here, before the render gate (and never an unwinding expect).
    if let Some(refusal) = reasoning_budget_refusal_from(&parsed_reasoning, dsml_frontend) {
        return Err(anyhow::Error::new(refusal));
    }
    let eos = EosPolicy::new(
        req.get("ignore_eos")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        req.get("min_tokens")
            .and_then(serde_json::Value::as_u64)
            .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX)),
    );
    if packed_grammar.is_some() && (eos.ignore_eos || eos.min_tokens > 0) {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(
                "ignore_eos and min_tokens cannot be combined with speculative response_format",
            ),
        ));
    }
    require_completion_prompt(req, path)?;
    // A raw-token prompt: `prompt: [id, id, ...]`, or the batched
    // `[[id, ...]]` shape OpenAI clients send. This is the only way to ask for
    // the exact ids a capture staged - re-encoding text cannot reproduce them
    // (a template adds tokens, and a tokenizer may merge differently), which is
    // what a parity comparison against the publisher's own frame needs.
    let prompt_vocab = match serving.contracts().model.vocabulary {
        0 => tokenizer.id_bound(),
        n => usize::try_from(n).unwrap_or(usize::MAX),
    };
    // The official stop contract is checked before tokenization/admission:
    // four nonempty strings totaling 4096 bytes, sixteen nonempty token
    // sequences of 64 in-vocabulary ids, and no mixing
    // (`helios/src/server/stops.rs:14-33,63-77`).
    let token_stops = request_token_stops(req).map_err(|message| {
        anyhow::Error::new(crate::grammar_serve::GrammarRefusal::invalid(message))
    })?;
    let stop_errors = stop_control_errors(req, &token_stops, prompt_vocab, constrained);
    if !stop_errors.is_empty() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(stop_errors.join("; ")),
        ));
    }
    let prompt_ids = raw_prompt_ids(req, prompt_vocab)?;
    // A raw-id chat request has its prompt without a messages array; only the
    // template-rendered path needs a conversation.
    if pm_msgs.is_none() {
        reject_empty_conversation(req, path, prompt_ids.is_some())?;
    }
    // Only literal completions and an empty lowered conversation need a
    // fallback. A nonempty user string is itself a retained message, so
    // searching the replayed history for it cannot supply that fallback.
    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    // The package's declared defaults and ranges, or Ember's fallback. The
    // resolver is the official `sampling_parameters`, except for temperature:
    // a package that declares a temperature range is a client contract, so a
    // non-zero value outside it is a typed 400 rather than a clamp. A package
    // with no declared range keeps the official clamp-or-pin rule. `--greedy`
    // is the explicit Ember-only test switch; it is off by default and
    // documented as such.
    let sampling_request = ember_core::SamplingRequest {
        seed: req.get("seed").and_then(|v| v.as_u64()),
        temperature: req.get("temperature").and_then(|v| v.as_f64()),
        top_k: req.get("top_k").and_then(json_integer),
        top_p: req.get("top_p").and_then(|v| v.as_f64()),
        min_p: req.get("min_p").and_then(|v| v.as_f64()),
        repetition_penalty: req.get("repetition_penalty").and_then(|v| v.as_f64()),
        presence_penalty: req.get("presence_penalty").and_then(|v| v.as_f64()),
        frequency_penalty: req.get("frequency_penalty").and_then(|v| v.as_f64()),
    };
    let policy = serving.model_defaults().policy(serving.defaults());
    let mut sampling = policy
        .resolve(&sampling_request)
        // Preserve the resolver's named refusal (the declared temperature
        // window) instead of letting `safe_request_message` replace it.
        .map_err(|message| anyhow::Error::new(crate::serve::SamplingRefusal::new(message)))?
        .sampling;
    if serving.greedy() || test.forces_greedy() {
        sampling.make_greedy();
    }
    // A raw `temperature: 0` is a per-request greedy lane only on the DSV41
    // `temperature-range` export; every other package keeps its clamp/pin
    // result. The server-wide `--greedy` switch and the request's
    // `ember_test.greedy` above are independent of it.
    if policy.zero_is_greedy(&sampling_request) {
        sampling.make_greedy();
    }
    // Admission first: an unsupported mixture or an unknown content-part tag
    // is refused by name before an image is decoded or a WAV is parsed. The
    // scan counts both image carriers and the one audio segment; the package
    // capability check for audio lives here, while image capability keeps its
    // existing `request_images` refusal.
    let modalities = if let Some(pm) = pm_msgs {
        crate::modality::admit_request_with_messages_offset(
            req,
            Some(&pm.suffix),
            pm.prefix_len,
            serving.contract(),
            serving.contracts().model.audio.is_some(),
        )?
    } else {
        crate::modality::admit_request(
            req,
            serving.contract(),
            serving.contracts().model.audio.is_some(),
        )?
    };
    if pm_msgs.is_some() && (modalities.images > 0 || modalities.audio > 0) {
        return Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback);
    }
    // Off-rank DP-EP pre-preparation only handles text-only requests (DP-EP
    // refuses vision/audio towers at admission anyway, and audio validation
    // consults `LoadPlan`); defer media requests to local admission.
    if serving.load_plan().is_none() && (modalities.images > 0 || modalities.audio > 0) {
        anyhow::bail!("media request deferred to local admission");
    }
    // An image is preprocessed first: its patch count decides how many
    // image tokens the prompt carries and which vision bucket runs.
    let mut images: Vec<ember_core::VisionInputs> = Vec::new();
    // Admission already validated and counted every content part. Don't
    // scan the history again for media the request doesn't carry.
    let request_images = if modalities.images == 0 {
        Vec::new()
    } else {
        let image_limit = raw_image_limit(
            crate::contract_stage::vision_graph(serving.contracts(), 0).is_some(),
            serving.contracts().model.vision.max_images,
        );
        request_images(
            req,
            serving.contract(),
            image_limit,
            prompt_ids.is_some(),
            path,
        )?
    };
    if !request_images.is_empty() && !serving.chat().supports_images() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::template(
                "this package's chat frontend has no source-backed image block; the image \
                 request is refused rather than rendered with another family's markers",
            ),
        ));
    }
    let preprocessed = if request_images.len() >= 2 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(request_images.len());
        if workers >= 2 {
            let chunk_size = request_images.len().div_ceil(workers);
            let contracts = serving.contracts();
            let image_geometry = serving.image_geometry();
            let image_bounds = serving.image_bounds();
            let chunks: Vec<Vec<Result<_>>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in request_images.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|(w, h, pixels)| {
                                let v = crate::contract_stage::preprocess_image(
                                    contracts,
                                    pixels,
                                    *w,
                                    *h,
                                    image_geometry,
                                    image_bounds,
                                )?;
                                Ok((*w, *h, v))
                            })
                            .collect()
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("vision preprocess worker panicked"))
                    .collect()
            });
            let mut out = Vec::with_capacity(request_images.len());
            for chunk in chunks {
                for item in chunk {
                    out.push(item?);
                }
            }
            out
        } else {
            request_images
                .iter()
                .map(|(w, h, pixels)| {
                    let v = crate::contract_stage::preprocess_image(
                        serving.contracts(),
                        pixels,
                        *w,
                        *h,
                        serving.image_geometry(),
                        serving.image_bounds(),
                    )?;
                    Ok((*w, *h, v))
                })
                .collect::<Result<Vec<_>>>()?
        }
    } else {
        let mut out = Vec::with_capacity(request_images.len());
        for (w, h, pixels) in &request_images {
            let v = crate::contract_stage::preprocess_image(
                serving.contracts(),
                pixels,
                *w,
                *h,
                serving.image_geometry(),
                serving.image_bounds(),
            )?;
            out.push((*w, *h, v));
        }
        out
    };
    for (w, h, v) in preprocessed {
        serve_out!(
            "[    OK    ] Image.     {}x{} -> {}x{}  {} patches, {} image tokens",
            w,
            h,
            v.width,
            v.height,
            v.num_patches,
            v.image_tokens
        );
        images.push(v);
    }
    if native_plan.is_some() && !images.is_empty() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(
                "native tool calls are not supported with image input; the image lane is not a \
                 tool-parser lane",
            ),
        ));
    }
    // Whether this request expects a reasoning preamble. The predicate is
    // computed from the control the template renderer will actually use, not
    // from the request alone: a literal prompt (`prompt_ids`, completions,
    // Ollama generate) and a tool-constrained/native turn are rendered with
    // thinking off, so they must stream immediately even when the serving
    // default is thinking. A logprob stream withholds answer entries until
    // the close marker appears; a non-thinking turn has none to wait for.
    let reasoning_expected = reasoning_preamble_expected_from(
        serving.chat(),
        prompt_ids.is_some() || matches!(path, "/v1/completions" | "/api/generate"),
        tool_constrained,
        native_plan.is_some(),
        &parsed_reasoning,
        serving.render().enable_thinking,
    )?;
    let audio = if modalities.audio == 0 {
        None
    } else {
        request_audio_with_floor(
            req,
            serving.contracts().model.audio.as_ref(),
            serving.audio_silence_rms(),
        )?
    };
    if (native_plan.is_some() || packed_grammar.is_some()) && audio.is_some() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(if packed_grammar.is_some() {
                "structured output on the speculative path is not supported with audio input"
            } else {
                "native tool calls are not supported with audio input; the audio lane is not a \
                 tool-parser lane"
            }),
        ));
    }
    if audio.is_some() && !serving.contract() {
        anyhow::bail!("audio input requires --contract serving");
    }
    if audio_requires_template_chat(audio.is_some(), prompt_ids.is_some(), path) {
        anyhow::bail!(
            "audio input requires template-rendered chat; raw prompt ids and /v1/completions are refused"
        );
    }
    if (packed_grammar.is_some()
        || (serving.packed_masks_enabled()
            && matches!(
                native_format,
                Some(ember_core::tool_parser::NativeToolFormat::Dsml { .. })
            )))
        && !serving.mtp_request_eligible(request_images.len(), logprobs.is_some(), test, &sampling)
    {
        return Err(anyhow::Error::new(crate::serve::SamplingRefusal::new(
            if packed_grammar.is_some() {
                "speculative structured output cannot run the requested dense-only controls"
            } else {
                "packed DSML verification cannot run the requested dense-only controls"
            },
        )));
    }
    // A request only the dense ladder could serve is refused here on a
    // package that has none, before tokenization and any device work.
    if serving.speculative_only() {
        if let Some(message) = super::speculative_only::request_refusal(
            audio.is_some(),
            test.forces_dense(),
            serving.mtp_sampling_supported(&sampling),
        ) {
            return Err(anyhow::Error::new(crate::serve::SamplingRefusal::new(
                message,
            )));
        }
    }
    // A completion endpoint takes the prompt literally; applying the
    // chat template there is how a server answers a prompt the model
    // was never asked. Ollama's `/api/generate` is the same literal surface
    // (its planner refuses `system`/`raw`), while `/api/chat` renders turns.
    // A renderer that publishes the end of its assistant header names the last
    // token every replay of this conversation reproduces; the tokenizer reports
    // its index on the same pass. A literal prompt and a frontend with no
    // control-token ranges have no such structure.
    let mut replay_tokens: Option<usize> = None;
    let mut leading_system_tokens: Option<usize> = None;
    let mut shared_context_tokens: Option<usize> = None;
    let mut cached_max_id: Option<u32> = None;
    let mut shared_first_turn = false;
    let mut first_turn_no_assistant = false;
    // The render's `continues_marker` evidence for `--exact-continue`; a
    // literal prompt renders nothing and keeps `false`.
    let mut continues_marker = false;
    // How the rendered prompt framed the tool choice; the native parser must
    // agree with it. A literal prompt renders nothing.
    let mut frame = ChoiceFrame::Open;
    // Only the text-only token cache already has shared, final prompt IDs.
    let finish_ids =
        |ids| expand_request_image_spans(ids, &images, serving.contracts()).map(Arc::new);
    if prematched.is_some_and(|p| p.tools_elided) && native_format.is_none() {
        return Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback);
    }
    if pm_msgs.is_some()
        && (prompt_ids.is_some()
            || matches!(path, "/v1/completions" | "/api/generate")
            || legacy_tool.is_some()
            || !images.is_empty()
            || audio.is_some()
            || native_plan.is_some_and(|plan| plan.parallel == Some(false))
            || has_official_response_instruction(req)
            || request_level_image_count(req) > 0)
    {
        return Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback);
    }
    let mut raw_render_hint: Option<super::raw_body_cache::RawRenderHandle> = None;
    let mut raw_system_render_hint: Option<super::raw_body_cache::RawRenderHandle> = None;
    let mut raw_msg_count = 0usize;
    let mut raw_dsml_tools_arc: Option<Arc<[serde_json::Value]>> = None;
    let ids = if let Some(raw) = prompt_ids {
        finish_ids(raw)?
    } else if matches!(path, "/v1/completions" | "/api/generate") {
        finish_ids(literal_completion_prompt(
            tokenizer,
            &serving.contracts().frontend,
            prompt,
        )?)?
    } else {
        let mut opts = serving.render().clone();
        let dsml = dsml_frontend;
        apply_reasoning_controls_from(&mut opts, &parsed_reasoning, dsml)?;
        if tool_constrained || (native_plan.is_some() && !dsml) {
            // The legacy JSON grammar cannot carry a reasoning preamble, and a
            // non-DSML native family keeps its historical non-reasoning tool
            // turn. Only the DSML prompt follows the request control.
            opts.enable_thinking = Some(false);
        }
        let prematched_dsml_tools = dsml
            .then(|| {
                native_plan
                    .zip(prematched.and_then(|p| p.tools.as_deref()))
                    .and_then(|(plan, spec)| spec.dsml_declarations(plan).cloned())
            })
            .flatten();
        let prematched_jinja = (!dsml)
            .then(|| native_plan.zip(prematched.and_then(|p| p.tools.as_deref())))
            .flatten()
            .map(|(plan, spec)| (spec.jinja_declarations(plan), spec.jinja_tools_key(plan)));
        let tools_input = if let Some(shared) = prematched_dsml_tools {
            NativeToolsInput::SharedDsml(shared)
        } else if let Some((decls, _)) = prematched_jinja {
            NativeToolsInput::Precomputed(decls)
        } else if let Some(raw) = prematched.and_then(|p| {
            p.tools_elided
                .then(|| p.tools.as_deref().and_then(|t| t.tools_json()))
                .flatten()
        }) {
            NativeToolsInput::RawSlice(raw)
        } else {
            NativeToolsInput::FromReq
        };
        let jinja_tools_key = prematched_jinja.and_then(|(_, key)| key);
        let prepared =
            prepare_native_render(serving.chat(), native_plan, req, tools_input, &mut opts);
        frame = prepared.frame;
        // Only the DSML identity path can continue a cached render: a media
        // request shifts the control ranges after the render, and a legacy
        // tool grammar rewrites the conversation with a preamble. A native
        // DSML tool request is eligible: its parallel policy is already in
        // the converted messages, and its grammar lane parses the output, not
        // this prompt.
        let render_cache = dsml && legacy_tool.is_none() && images.is_empty() && audio.is_none();
        let normalise_replies = dsml && serving.reply_continue_allowed();
        use super::raw_body_cache::PromptResolved;
        let jinja_raw = (!dsml && legacy_tool.is_none() && images.is_empty() && audio.is_none())
            .then(|| serving.chat().jinja())
            .flatten();
        let jinja_tools = native_plan.map(|_| prepared.key.tools.as_ref());
        let jinja_cache_id = jinja_raw.map(|_| {
            serving
                .prompt_tokens()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .id()
        });
        let allow_parallel_raw = native_plan.is_none_or(|plan| plan.parallel != Some(false));
        let mut resolved: Option<PromptResolved> = None;
        if let (Some(jinja), Some(cache_id)) = (jinja_raw, jinja_cache_id) {
            if let Some((r, hint, count)) = super::raw_body_cache::try_resolve_jinja_raw_for_chat(
                serving,
                tokenizer,
                jinja,
                cache_id,
                req,
                pm_msgs,
                allow_parallel_raw,
                jinja_tools,
                jinja_tools_key,
                &opts,
                record_raw_hint,
            )? {
                raw_render_hint = hint;
                raw_msg_count = count;
                resolved = Some(r);
            }
        }
        if resolved.is_none() {
            if let Some(hit) = super::raw_body_cache::try_resolve_dsml_raw_for_chat(
                serving,
                req,
                pm_msgs,
                render_cache,
                allow_parallel_raw,
                normalise_replies,
                &prepared.key,
                jinja_tools,
                &opts,
                record_raw_hint,
            )? {
                shared_first_turn = hit.shared_first_turn;
                first_turn_no_assistant = hit.first_turn_no_assistant;
                raw_render_hint = hit.render_hint;
                raw_system_render_hint = hit.system_render_hint;
                raw_msg_count = hit.msg_count;
                if native_plan.is_some_and(|p| p.selected_name().is_none()) {
                    raw_dsml_tools_arc = hit.tools_arc;
                }
                resolved = Some(hit.resolved);
            }
        }
        let resolved = match resolved {
            Some(resolved) => resolved,
            None => {
                if pm_msgs.is_some() {
                    return Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback);
                }
                // The whole conversation, not just the last turn: a server that
                // drops history answers as if the earlier turns never happened.
                let (mut messages, mut raw_args) = if dsml && render_cache {
                    request_messages_for_dsml_with_raw(
                        req,
                        prompt,
                        audio.as_ref().map(|a| a.message),
                        true,
                    )?
                } else if dsml {
                    (
                        request_messages_for_dsml(
                            req,
                            prompt,
                            audio.as_ref().map(|a| a.message),
                            true,
                        )?,
                        Vec::new(),
                    )
                } else if jinja_raw.is_some() {
                    request_messages_with_audio_and_raw(
                        req,
                        prompt,
                        audio.as_ref().map(|a| a.message),
                        false,
                    )?
                } else {
                    (
                        request_messages_with_audio(
                            req,
                            prompt,
                            audio.as_ref().map(|a| a.message),
                            dsml,
                        )?,
                        Vec::new(),
                    )
                };
                // `--reply-continue`: a replayed tool-call reply renders as the model
                // emitted it, so the decode-end reply row's tokens prefix this prompt
                // (docs/1049-reply-continue.md §2). Applied before the render cache so
                // every turn of a conversation renders the same history the same way.
                if normalise_replies {
                    crate::serve::reply_continue::normalise_replayed_replies(&mut messages);
                }
                if !serving.chat().is_native() {
                    merge_legacy_system_turns(&mut messages);
                }
                if let Some(plan) = legacy_tool {
                    let preamble = crate::grammar_serve::tool_preamble(plan);
                    crate::grammar_serve::apply_tool_preamble(&mut messages, &preamble);
                }
                // The checkpoint template has no `parallel_tool_calls` variable, so the
                // server states the policy in the first system turn (the reference does
                // the same for `tool_choice: required`). Without it the model can emit
                // two calls; the parser then keeps the first and discards the rest
                // (official #333), so the instruction saves the wasted decode.
                if let Some(plan) = native_plan {
                    let before = messages.len();
                    apply_native_parallel_policy(&mut messages, plan);
                    if messages.len() > before && !raw_args.is_empty() {
                        raw_args.insert(0, Vec::new());
                    }
                }
                let raw_messages_aligned = record_raw_hint
                    && native_plan.is_none_or(|plan| plan.parallel != Some(false))
                    && req
                        .get("messages")
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|raw_list| {
                            super::raw_body_cache::raw_messages_structurally_aligned(
                                raw_list,
                                &messages,
                                dsml,
                                normalise_replies,
                            )
                        });
                // A first turn has no assistant message to continue. Later turns keep
                // the header boundary: their generated tail is not a prefix of the next
                // prompt, and the per-turn checkpoint is what the session grows.
                first_turn_no_assistant =
                    !messages.iter().any(|message| message.role == "assistant");
                shared_first_turn = first_turn_no_assistant
                    && messages
                        .iter()
                        .take_while(|message| message.role == "system")
                        .count()
                        >= 2;
                let lookup = if render_cache {
                    serving
                        .prompt_tokens()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .render_lookup(&messages, &prepared.key, opts.add_generation_prompt)
                } else {
                    crate::prompt_token_cache::RenderLookup::Miss
                };
                match lookup {
                    crate::prompt_token_cache::RenderLookup::ExactTokenized(tok) => {
                        PromptResolved::Exact(tok)
                    }
                    crate::prompt_token_cache::RenderLookup::ExactRendered { rendered, prefix } => {
                        if raw_messages_aligned && render_cache {
                            raw_msg_count = messages.len();
                            raw_render_hint = Some(super::raw_body_cache::RawRenderHandle::Dsml {
                                prefix: Arc::downgrade(&prefix),
                                msg_len: raw_msg_count,
                                normalise_replies,
                            });
                        }
                        PromptResolved::RenderedShared(rendered, Some(prefix), None)
                    }
                    crate::prompt_token_cache::RenderLookup::Prefix(hit) => {
                        let continued = serving
                            .chat()
                            .render_prompt_continuing_suffix(
                                &messages[hit.covered..],
                                hit.start,
                                &opts,
                                hit.prefix.text_len(),
                                hit.prefix.leading_system_end,
                                Some(hit.last_role.as_str()),
                                !prepared.key.tools.is_empty(),
                            )
                            .ok();
                        let (shared_rendered, used_parent) = match continued {
                            Some(suffix) => (
                                crate::prompt_token_cache::SharedRenderedPrompt::from_continuation(
                                    &hit.prefix,
                                    suffix,
                                ),
                                true,
                            ),
                            None => (
                                crate::prompt_token_cache::SharedRenderedPrompt::from(
                                    serving.chat().render_prompt(
                                        &messages,
                                        native_plan.map(|_| prepared.key.tools.as_ref()),
                                        &opts,
                                    )?,
                                ),
                                false,
                            ),
                        };
                        let hint = used_parent.then(|| hit.continuation_hint()).flatten();
                        let inserted = (prepared.key.response_format.is_some()
                            || !prepared.key.tools.is_empty())
                            && messages
                                .first()
                                .is_none_or(|message| message.role != "system");
                        let msg_len = messages.len();
                        let start = msg_len + usize::from(inserted);
                        let mut cache = serving
                            .prompt_tokens()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if used_parent {
                            cache.note_render_use(hit.prefix.text_len());
                        }
                        let source = if used_parent {
                            crate::prompt_token_cache::RenderStore::Continued(&hit)
                        } else {
                            crate::prompt_token_cache::RenderStore::Full(prepared.key)
                        };
                        let stored = cache.store_render_with_raw(
                            messages,
                            raw_args,
                            source,
                            start,
                            &shared_rendered,
                        );
                        if native_plan.is_some_and(|p| p.selected_name().is_none()) {
                            raw_dsml_tools_arc = stored.as_ref().and_then(|s| s.tools.clone());
                        }
                        let stored_sys = stored.as_ref().and_then(|s| s.system_prefix.clone());
                        let stored_prefix = stored.map(|s| s.prefix);
                        if raw_messages_aligned {
                            if let Some(p) = stored_prefix.as_ref() {
                                raw_msg_count = msg_len;
                                raw_render_hint =
                                    Some(super::raw_body_cache::RawRenderHandle::Dsml {
                                        prefix: Arc::downgrade(p),
                                        msg_len,
                                        normalise_replies,
                                    });
                                raw_system_render_hint = stored_sys.map(|(sp, sys_len)| {
                                    super::raw_body_cache::RawRenderHandle::Dsml {
                                        prefix: Arc::downgrade(&sp),
                                        msg_len: sys_len,
                                        normalise_replies,
                                    }
                                });
                            }
                        }
                        PromptResolved::RenderedShared(shared_rendered, stored_prefix, hint)
                    }
                    crate::prompt_token_cache::RenderLookup::Miss => {
                        if let (Some(jinja), Some(cache_id)) = (jinja_raw, jinja_cache_id) {
                            let (ids, max_id, handle) = render_jinja_full_with_raw(
                                jinja,
                                serving.prompt_tokens(),
                                tokenizer,
                                &messages,
                                raw_args,
                                jinja_tools,
                                &opts,
                                cache_id,
                            )?;
                            if raw_messages_aligned {
                                raw_msg_count = messages.len();
                                raw_render_hint =
                                    handle.map(super::raw_body_cache::RawRenderHandle::Jinja);
                            }
                            PromptResolved::ExactPlain { ids, max_id }
                        } else {
                            let rendered_prompt = serving.chat().render_prompt(
                                &messages,
                                native_plan.map(|_| prepared.key.tools.as_ref()),
                                &opts,
                            )?;
                            let msg_len = messages.len();
                            if render_cache {
                                let shared_rendered =
                                    crate::prompt_token_cache::SharedRenderedPrompt::from(
                                        rendered_prompt,
                                    );
                                let inserted = (prepared.key.response_format.is_some()
                                    || !prepared.key.tools.is_empty())
                                    && messages
                                        .first()
                                        .is_none_or(|message| message.role != "system");
                                let start = msg_len + usize::from(inserted);
                                let mut cache = serving
                                    .prompt_tokens()
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                let stored = cache.store_render_with_raw(
                                    messages,
                                    raw_args,
                                    crate::prompt_token_cache::RenderStore::Full(prepared.key),
                                    start,
                                    &shared_rendered,
                                );
                                if native_plan.is_some_and(|p| p.selected_name().is_none()) {
                                    raw_dsml_tools_arc =
                                        stored.as_ref().and_then(|s| s.tools.clone());
                                }
                                let stored_sys =
                                    stored.as_ref().and_then(|s| s.system_prefix.clone());
                                let stored_prefix = stored.map(|s| s.prefix);
                                if raw_messages_aligned {
                                    if let Some(p) = stored_prefix.as_ref() {
                                        raw_msg_count = msg_len;
                                        raw_render_hint =
                                            Some(super::raw_body_cache::RawRenderHandle::Dsml {
                                                prefix: Arc::downgrade(p),
                                                msg_len,
                                                normalise_replies,
                                            });
                                        raw_system_render_hint = stored_sys.map(|(sp, sys_len)| {
                                            super::raw_body_cache::RawRenderHandle::Dsml {
                                                prefix: Arc::downgrade(&sp),
                                                msg_len: sys_len,
                                                normalise_replies,
                                            }
                                        });
                                    }
                                }
                                PromptResolved::RenderedShared(shared_rendered, stored_prefix, None)
                            } else {
                                PromptResolved::Rendered(rendered_prompt)
                            }
                        }
                    }
                }
            }
        };
        match resolved {
            PromptResolved::Exact(tok) => {
                continues_marker = tok.continues_marker;
                replay_tokens = Some(tok.replay_tokens);
                leading_system_tokens = tok.leading_system_tokens;
                shared_context_tokens = tok.shared_context_tokens;
                cached_max_id = Some(tok.max_id);
                tok.ids
            }
            PromptResolved::ExactPlain { ids, max_id } => {
                cached_max_id = max_id;
                ids
            }
            PromptResolved::RenderedShared(shared, stored_render_prefix, continuation_hint) => {
                continues_marker = shared.continues_marker;
                let shared_ctx_end = shared.shared_context_end;
                if shared.special_ranges.is_empty() {
                    let (encoded, plain_max_id) =
                        crate::prompt_token_cache::PromptTokenCache::encode_plain_shared_with_max_id(
                            serving.prompt_tokens(),
                            tokenizer,
                            shared.text.to_string_flat(),
                        )?;
                    cached_max_id = plain_max_id;
                    encoded
                } else if let Some(at) = shared.replay_end {
                    let (encoded, tokens, leading, ctx_tokens, max_id) =
                        crate::prompt_token_cache::PromptTokenCache::encode_shared_arc_with_hint_and_context(
                            serving.prompt_tokens(),
                            tokenizer,
                            shared.text,
                            shared.special_ranges,
                            at,
                            shared.leading_system_end,
                            shared_ctx_end,
                            continuation_hint.as_ref(),
                            stored_render_prefix.as_ref().map(|p| (p, continues_marker)),
                        )?;
                    replay_tokens = Some(tokens);
                    leading_system_tokens = leading;
                    shared_context_tokens = ctx_tokens;
                    cached_max_id = Some(max_id);
                    encoded
                } else {
                    let flat_text = shared.text.to_cow_flat();
                    let flat_ranges = shared.special_ranges.to_cow_flat();
                    finish_ids(tokenizer.encode_prompt_with_declared(
                        &flat_text,
                        &flat_ranges,
                        &[],
                    )?)?
                }
            }
            PromptResolved::Rendered(rendered_prompt) => {
                let ember_core::dsml::RenderedPrompt {
                    text,
                    special_ranges: ranges,
                    replay_end,
                    leading_system_end,
                    shared_context_end,
                    continues_marker: rendered_continues,
                } = rendered_prompt;
                continues_marker = rendered_continues;
                let mut special_ranges = ranges;
                let mut rendered = text;
                // A frontend that publishes control-token byte ranges needs every
                // substituted block to be an atomic added token the range table can
                // describe. DeepSeek V4.1's single marker is one; another family's
                // multi-token image block is not, so keep the old refusal there.
                if !special_ranges.is_empty()
                    && !images.is_empty()
                    && opts.style.format != ember_core::chat::ChatFormat::DeepSeek
                {
                    anyhow::bail!(
                        "a frontend with explicit control-token ranges cannot substitute an image \
                     placeholder yet"
                    );
                }
                // Responses renders a placeholder where each image part sat, so the
                // image stays in its own turn at its part position. Chat requests carry
                // no placeholders and keep the single-insert placement, which keeps
                // prompt order equal to request order.
                let mut unplaced: Vec<u32> = Vec::new();
                for (index, v) in images.iter().enumerate() {
                    let placeholder = ember_core::chat::image_placeholder(index);
                    if !ember_core::chat::replace_image_placeholder_shifted(
                        &mut rendered,
                        opts.style.format,
                        &placeholder,
                        v.image_tokens,
                        &mut special_ranges,
                    ) {
                        unplaced.push(v.image_tokens);
                    }
                }
                if !unplaced.is_empty() {
                    ember_core::chat::insert_images_shifted(
                        &mut rendered,
                        opts.style.format,
                        &unplaced,
                        &mut special_ranges,
                    );
                }
                if let Some(a) = &audio {
                    if !special_ranges.is_empty() {
                        anyhow::bail!(
                        "a frontend with explicit control-token ranges cannot substitute an audio \
                         placeholder yet"
                    );
                    }
                    ember_core::chat::insert_audio(
                        &mut rendered,
                        opts.style.format,
                        a.inputs.num_tokens,
                    )?;
                }
                // The image marker's spelling belongs to the renderer, but the id is
                // the package's declaration. The live checkpoint spells the declared
                // id 129264 `<｜deepseek_image｜>` while the pinned recipe spells it
                // `<｜image｜>`; a spelling-only lookup therefore refused a valid
                // package after its tower had already run. Resolve each marker range
                // by the declared id, and treat the spelling as a cross-check.
                let declared: Vec<ember_core::DeclaredControl> = if images.is_empty() {
                    Vec::new()
                } else {
                    serving
                        .contracts()
                        .frontend
                        .image_placeholder_token
                        .map(|id| {
                            special_ranges
                                .iter()
                                .filter(|range| {
                                    rendered.get((*range).clone())
                                        == Some(ember_core::chat::DEEPSEEK_IMAGE_TOKEN)
                                })
                                .map(|range| ember_core::DeclaredControl {
                                    range: range.clone(),
                                    id,
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                };
                if special_ranges.is_empty() {
                    if images.is_empty() && audio.is_none() {
                        let (encoded, plain_max_id) =
                            crate::prompt_token_cache::PromptTokenCache::encode_plain_shared_with_max_id(
                                serving.prompt_tokens(),
                                tokenizer,
                                rendered,
                            )?;
                        cached_max_id = plain_max_id;
                        encoded
                    } else {
                        finish_ids(tokenizer.encode(&rendered)?)?
                    }
                } else {
                    match replay_end {
                        // The byte offset is only meaningful while the ranges are the
                        // renderer's own: an image or audio block shifts them
                        // (`replace_image_placeholder_shifted`), and media requests take
                        // no session entry anyway.
                        Some(at) if images.is_empty() && audio.is_none() => {
                            let (encoded, tokens, leading, ctx_tokens, max_id) =
                                crate::prompt_token_cache::PromptTokenCache::encode_shared_arc_with_hint_and_context(
                                    serving.prompt_tokens(),
                                    tokenizer,
                                    crate::prompt_token_cache::ChunkedText::from_string(rendered),
                                    crate::prompt_token_cache::ChunkedRanges::from_vec(
                                        special_ranges,
                                    ),
                                    at,
                                    leading_system_end,
                                    shared_context_end,
                                    None,
                                    None,
                                )?;
                            replay_tokens = Some(tokens);
                            leading_system_tokens = leading;
                            shared_context_tokens = ctx_tokens;
                            cached_max_id = Some(max_id);
                            encoded
                        }
                        _ => finish_ids(tokenizer.encode_prompt_with_declared(
                            &rendered,
                            &special_ranges,
                            &declared,
                        )?)?,
                    }
                }
            }
        }
    };
    let vocab = prepared_prompt_vocabulary(serving.contracts(), &images, prompt_vocab);
    let max_id = match cached_max_id {
        Some(m) if (m as usize) < vocab => m,
        _ => validate_prompt_ids(&ids, vocab)?,
    };
    let rejected = &serving.contracts().model.frontend.rejected_tokens;
    if rejected.iter().any(|&token| token <= max_id) {
        refuse_rejected_prompt_tokens(&ids, rejected)?;
    }
    // A chat format with a bare image token (Mistral's `[IMG]`) can render two
    // blocks as one undelimited run; the layout would then give both to image 0
    // while the towers publish at two offsets. Require one run per image, in
    // request order, and the run length the processor declared.
    let image_token = crate::contract_stage::image_token(serving.contracts());
    ember_core::stage::validate_image_runs(&ids, &images, image_token)?;
    if let Some(a) = &audio {
        let plan = serving
            .load_plan()
            .context("audio request deferred to local admission")?;
        crate::contract_stage::validate_audio_request(serving.contracts(), plan, &ids, &a.inputs)?;
    } else if let Some(capacity) = &serving.contracts().model.audio {
        if capacity.audio_token <= max_id && ids.contains(&capacity.audio_token) {
            anyhow::bail!("an audio token span requires an input_audio upload");
        }
    }
    // The renderer's order is the contract's order: every image run first, in
    // request order, then the audio run. Refuse a prompt that disagrees, and
    // log the spans so a receipt proves ownership rather than only an answer.
    let audio_token = serving
        .contracts()
        .model
        .audio
        .as_ref()
        .map_or(0, |a| a.audio_token);
    let media = if images.is_empty() && audio.is_none() && image_token > max_id {
        // No upload and not even a stray image marker: every token is text.
        crate::modality::MediaSpans {
            text_tokens: ids.len(),
            ..Default::default()
        }
    } else {
        crate::modality::span_breakdown(
            &ids,
            &images,
            audio.as_ref().map(|a| &a.inputs),
            image_token,
            audio_token,
        )?
    };
    if !media.is_empty() {
        for span in &media.spans {
            serve_out!(
                "[    OK    ] Span.      {}[{}] tokens {}..{} ({} span, {} feature), offset {}",
                span.modality.as_str(),
                span.index,
                span.start,
                span.end,
                span.end - span.start,
                span.tokens,
                span.feature_offset
            );
        }
        serve_out!(
            "[    OK    ] Span.      text {} token(s); image {}; audio {}",
            media.text_tokens,
            media.image_tokens,
            media.audio_tokens
        );
    }
    // The declared window is checked against the budget the decode loop will
    // use: an omitted max_tokens is the remaining window this boot serves (the
    // declared context, lowered to the KV this boot backs), so the two seams
    // cannot disagree, and the refusal can name both quantities.
    let budget = effective_budget(
        req.get("max_completion_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| req.get("max_tokens").and_then(|v| v.as_u64()))
            .map(|value| value as i64),
        serving.defaults().max_new_tokens,
        serving.context_limit_tokens(),
        serving.request_window_tokens(),
        ids.len(),
        serving.contract(),
    )?;
    // The one boundary a growable session may store or extend to. A prompt with
    // no rendered assistant header (a literal completion, or a frontend that
    // publishes no control-token ranges) falls back to its whole length: every
    // prompt token is a token prefix, so a render that does not reproduce one
    // is a miss, never a wrong restore.
    let own_session_boundary = session_prompt_span(
        ids.len(),
        serving.page_tokens(),
        replay_tokens.unwrap_or(ids.len()),
    );
    let replay_anchor = replay_tokens
        .filter(|&tokens| tokens > 0 && tokens < ids.len())
        .unwrap_or(0);
    // A new conversation's own first checkpoint sits past its task text, so no
    // other session can share it even when the harness preamble is identical.
    // Store the preamble's last whole page instead when this is a first turn
    // and that shared head is larger than the private tail it replaces.
    let shared_boundary = leading_system_tokens
        .map(|tokens| session_prompt_span(ids.len(), serving.page_tokens(), tokens))
        .filter(|boundary| *boundary > 0);
    let shared_context_boundary = shared_context_tokens
        .map(|tokens| session_prompt_span(ids.len(), serving.page_tokens(), tokens))
        .filter(|boundary| *boundary > 0);
    let structural_shared_boundary = {
        let min_structural =
            STRUCTURAL_SHARED_MIN_PAGES.saturating_mul(serving.page_tokens().max(1));
        shared_context_boundary
            .filter(|&boundary| boundary >= min_structural)
            .or_else(|| shared_boundary.filter(|&boundary| boundary >= min_structural))
            .unwrap_or(0)
    };
    let (session_boundary, shared_head) = match shared_head_choice_structural(
        shared_boundary,
        shared_context_boundary,
        own_session_boundary,
        serving.page_tokens(),
        shared_first_turn,
        first_turn_no_assistant,
    ) {
        Some(shared) => (shared, true),
        None => (own_session_boundary, false),
    };
    let mut raw_tools_draft = None;
    let native = native_format.zip(tool_plan).map(|(format, mut plan)| {
        let cfg = native_parser_config_take_schemas(&mut plan, format, frame);
        if record_raw_hint && pm_tools.is_none() && !plan.tools.is_empty() {
            if let Some(schemas) = cfg.schemas.as_ref() {
                raw_tools_draft = Some(
                    crate::grammar_serve::CachedToolsDraft::from_native_plan(
                        &plan,
                        Arc::clone(schemas),
                    )
                    .with_dsml_declarations(raw_dsml_tools_arc.take()),
                );
            }
        }
        Arc::new(cfg)
    });
    let raw_hint = record_raw_hint.then(|| {
        let prompt_cache_id = if raw_render_hint.is_some() {
            serving
                .prompt_tokens()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .id()
        } else {
            0
        };
        super::raw_body_cache::RawRecordHint {
            render: raw_render_hint,
            system_render: raw_system_render_hint,
            tools_draft: raw_tools_draft,
            new_tool_call_ids,
            msg_count: raw_msg_count,
            prompt_cache_id,
        }
    });
    Ok(super::raw_body_cache::ChatInputRawOutcome::Admitted(
        ChatInput {
            ids,
            budget,
            eos,
            token_stops,
            sampling,
            logprobs,
            grammar,
            packed_grammar,
            tool: tool_constrained,
            native,
            reasoning_expected,
            session_boundary,
            own_session_boundary,
            replay_anchor,
            structural_shared_boundary,
            exact_end_ok: continues_marker && serving.continue_allowed(),
            shared_head,
            images,
            audio: audio.map(|a| a.inputs),
            media,
            streaming: req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
            include_usage: request_include_usage(req),
            include_timings: request_include_timings(req),
            continuous_usage_stats: request_continuous_usage(req),
            test,
            cache_salt: parse_cache_salt_json(req).map_err(anyhow::Error::msg)?,
            prefix_requirement: parse_prefix_requirement_json(req).map_err(anyhow::Error::msg)?,
            n: request_chat_n(req),
        },
        raw_hint,
    ))
}

#[cfg(test)]
mod wire_serialize_tests {
    use super::serialize_chat_reply_body;

    #[test]
    fn serialize_chat_reply_body_is_byte_identical_to_dom() {
        for base in [
            serde_json::json!({}),
            serde_json::json!({"a": 1, "object": "chat.completion"}),
            serde_json::json!({"reused_prompt_tokens": 0, "usage": {"prompt_tokens": 3}}),
            serde_json::json!({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1_700_000_000u64,
                "model": "deepseek-v4.1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "prompt_token_ids": serde_json::Value::Null,
                "reused_prompt_tokens": 128,
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
                "ember": {"cached_tokens": 128, "ttft_ms": 12.5}
            }),
            serde_json::json!({"prompt_token_ids": [99], "z": true}),
        ] {
            for ids in [
                Vec::new(),
                vec![0u32],
                vec![0, 1, 9, 10, 99_999, 129_279, u32::MAX],
            ] {
                let mut dom = base.clone();
                dom["prompt_token_ids"] = serde_json::json!(&ids);
                let expected = dom.to_string();
                let actual = serialize_chat_reply_body(&base, Some(&ids));
                assert_eq!(actual, expected, "base={base}, ids={ids:?}");
            }
            assert_eq!(serialize_chat_reply_body(&base, None), base.to_string());
        }
    }
}

#[cfg(test)]
mod shared_head_tests {
    use super::{
        shared_head_choice, shared_head_choice_structural, token_count_at_byte_offset,
        STRUCTURAL_SHARED_MIN_PAGES,
    };

    /// A shared preamble larger than the private task tail is stored, so a
    /// later session of the same harness restores it instead of prefilling it
    /// (#1209 row 20: the real agent traces' 17,792-token preamble against a
    /// 256-token page-rounded task tail).
    #[test]
    fn a_head_larger_than_the_private_tail_is_stored() {
        assert_eq!(shared_head_choice(Some(17_792), 18_048, true), Some(17_792));
        assert_eq!(shared_head_choice(Some(17_792), 17_920, true), Some(17_792));
        assert_eq!(shared_head_choice(Some(17_792), 17_792, true), Some(17_792));
    }

    /// The head is not free: the session's own next turn re-prefills the tail.
    /// A private tail at least as large as the head keeps the conversation's
    /// own boundary, so the retry trade stays one hit.
    #[test]
    fn a_head_no_larger_than_the_private_tail_keeps_the_own_boundary() {
        assert_eq!(shared_head_choice(Some(6_400), 12_800, true), None);
        assert_eq!(shared_head_choice(Some(6_400), 12_928, true), None);
    }

    /// Only a first turn stores a head, and only a head inside this prompt:
    /// no arm may name a boundary the prompt's row does not hold.
    #[test]
    fn no_other_turn_or_boundary_stores_a_head() {
        assert_eq!(shared_head_choice(Some(4_352), 6_144, false), None);
        assert_eq!(shared_head_choice(None, 6_144, true), None);
        assert_eq!(shared_head_choice(Some(0), 6_144, true), None);
        assert_eq!(shared_head_choice(Some(6_272), 6_144, true), None);
    }

    /// Bare single-system first turns (`[system, user]`) preserve their own
    /// whole-prompt boundary on single-checkpoint paths (matching `omp`
    /// conformance), while multi-system preambles (`>= 2` system messages)
    /// retain [`shared_head_choice`] behavior unchanged.
    #[test]
    fn single_system_keeps_own_boundary_while_multi_system_promotes() {
        let page = 128;
        let min_tokens = STRUCTURAL_SHARED_MIN_PAGES * page;
        // Single-system below and above 4 pages keeps own boundary on single-checkpoint path.
        assert_eq!(
            shared_head_choice_structural(Some(384), None, 512, page, false, true),
            None
        );
        assert_eq!(
            shared_head_choice_structural(Some(min_tokens), None, 640, page, false, true),
            None
        );
        assert_eq!(
            shared_head_choice_structural(Some(16_384), None, 16_896, page, false, true),
            None
        );
        // Multi-system first turn (`multi_system_first_turn == true`) promotes as before.
        assert_eq!(
            shared_head_choice_structural(Some(384), None, 512, page, true, true),
            Some(384)
        );
        assert_eq!(
            shared_head_choice_structural(Some(16_384), None, 16_896, page, true, true),
            Some(16_384)
        );
        // Profitability still applies: tail >= shared head keeps own boundary.
        assert_eq!(
            shared_head_choice_structural(Some(2_048), None, 4_096, page, true, true),
            None
        );
        // Turn 2+ (`first_turn_no_assistant == false`, `multi_system_first_turn == false`)
        // never overrides session boundary.
        assert_eq!(
            shared_head_choice_structural(Some(16_384), None, 16_896, page, false, false),
            None
        );
    }

    /// Multi-user shared repo-context turns (`[system?, user(repo), user(task)]`)
    /// promote the shared context boundary when >= 4 pages and strictly larger
    /// than the task tail, superseding a shorter leading system boundary.
    #[test]
    fn multi_user_shared_context_promotes_over_shorter_system_and_respects_turn_two() {
        let page = 128;
        // System-less [user(repo 4K), user(task 256)]: promotes 4K repo context.
        assert_eq!(
            shared_head_choice_structural(None, Some(4_096), 4_352, page, false, true),
            Some(4_096)
        );
        // [system(2K), user(repo +4K => 6K), user(task 512)]: 6K shared context wins over 2K system.
        assert_eq!(
            shared_head_choice_structural(Some(2_048), Some(6_144), 6_656, page, false, true),
            Some(6_144)
        );
        // Tiny shared context (< 4 pages) falls back to qualifying leading system
        // (own=384 -> private tail 128 < 256 satisfies strict profitability).
        assert_eq!(
            shared_head_choice_structural(Some(256), Some(384), 384, page, true, true),
            Some(256)
        );
        // Turn 2+ ignores both shared_context and leading_system.
        assert_eq!(
            shared_head_choice_structural(Some(2_048), Some(6_144), 6_656, page, false, false),
            None
        );
    }

    #[test]
    fn token_count_at_byte_offset_matches_frozen_dsv41_tokenizer_and_handles_bpe_straddle() {
        let zst = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
        )
        .expect("read tokenizer fixture");
        let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
        let tokenizer = ember_core::Tokenizer::from_json(&json).expect("recipe tokenizer");

        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = ember_core::chat::RenderOptions::default();

        // Case 1: clean boundary (repo map ends with sentence period, not newline).
        let repo_clean = "Repository map entry: crates/ember-cli/src/serve/chat.rs.\n".repeat(40)
            + "END_OF_SHARED_REPO.";
        let msgs_clean = vec![
            ember_core::chat::Message::system("You are a coding assistant."),
            ember_core::chat::Message::user(repo_clean.clone()),
            ember_core::chat::Message::user("Explain task A."),
        ];
        let msgs_sibling = vec![
            ember_core::chat::Message::system("You are a coding assistant."),
            ember_core::chat::Message::user(repo_clean),
            ember_core::chat::Message::user("Implement completely different task B."),
        ];
        let r1 = enc.render_prompt(&msgs_clean, None, &opts).unwrap();
        let r2 = enc.render_prompt(&msgs_sibling, None, &opts).unwrap();
        let ctx_end = r1.shared_context_end.expect("shared_context_end present");
        assert_eq!(r2.shared_context_end, Some(ctx_end));
        let ids1 = tokenizer
            .encode_prompt_with_declared(&r1.text, &r1.special_ranges, &[])
            .unwrap();
        let ids2 = tokenizer
            .encode_prompt_with_declared(&r2.text, &r2.special_ranges, &[])
            .unwrap();
        let tok_count = token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len(), ctx_end)
            .expect("exact byte offset resolves to token count");
        assert_eq!(ids1[..tok_count], ids2[..tok_count]);

        // Case 2: repo map ends with `\n` so BPE may merge `\n` with the `\n\n` separator.
        let repo_nl = "line\n".repeat(160);
        let msgs_nl1 = vec![
            ember_core::chat::Message::user(repo_nl.clone()),
            ember_core::chat::Message::user("Task 1"),
        ];
        let msgs_nl2 = vec![
            ember_core::chat::Message::user(repo_nl),
            ember_core::chat::Message::user("Task 2 with different start"),
        ];
        let rn1 = enc.render_prompt(&msgs_nl1, None, &opts).unwrap();
        let rn2 = enc.render_prompt(&msgs_nl2, None, &opts).unwrap();
        let nl_end = rn1.shared_context_end.expect("shared_context_end present");
        let nids1 = tokenizer
            .encode_prompt_with_declared(&rn1.text, &rn1.special_ranges, &[])
            .unwrap();
        let nids2 = tokenizer
            .encode_prompt_with_declared(&rn2.text, &rn2.special_ranges, &[])
            .unwrap();
        let nl_tok = token_count_at_byte_offset(&tokenizer, &nids1, rn1.text.len(), nl_end)
            .expect("straddling newline still resolves safely");
        assert_eq!(nids1[..nl_tok], nids2[..nl_tok]);

        // Case 3: mismatched expected_text_len fails closed.
        assert_eq!(
            token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len() + 1, ctx_end),
            None
        );
        assert_eq!(
            token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len(), 0),
            None
        );
    }
}

#[cfg(test)]
mod chat_reply_wire_parity_tests {
    use super::*;
    use crate::serve::tests::{char_tokenizer, native_qwen_frontend, replay_serving};

    #[test]
    fn chat_reply_wire_matches_chat_reply_across_tools_native_and_plain() {
        let mut tools = Vec::new();
        for i in 0..8usize {
            tools.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{i}"),
                    "description": format!("Description for tool {i}"),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "query": {"type": "string"}
                        },
                        "required": ["query"],
                        "additionalProperties": false
                    }
                }
            }));
        }
        let tools_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 64
        });
        let plain_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 64
        });

        let legacy_call = r#"{"name":"tool_0","arguments":{"query":"hello","count":3}}"#;
        let qwen_call = concat!(
            "<tool_call>\n<function=tool_0>\n<parameter=query>\nhello\n</parameter>\n",
            "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
        );
        let qwen_think_text = "thinking</think>\nfinal answer";
        let plain_stop = "hello world STOP tail";
        let plain_no_stop = "hello world plain";
        let corpus =
            format!("{legacy_call}{qwen_call}{qwen_think_text}{plain_stop}{plain_no_stop}");
        let (tokenizer, ids) = char_tokenizer(&corpus);
        let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids[&c]).collect() };

        let plain_serving = replay_serving(false, &[], true);
        let mut native_serving = replay_serving(false, &[], true);
        native_serving.chat = native_qwen_frontend();
        native_serving.render.enable_thinking = Some(true);

        let resume = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 0,
            generation: 1,
            page_base: 0,
        };
        let prompt = [0u32, 1, 2];
        let media = crate::modality::MediaSpans::default();
        let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");

        let cases: Vec<(&str, &Serving, &serde_json::Value, Vec<u32>, bool)> = vec![
            (
                "legacy_tool_call",
                &plain_serving,
                &tools_req,
                encode(legacy_call),
                true,
            ),
            (
                "native_text_stop",
                &native_serving,
                &tools_req,
                encode(plain_no_stop),
                true,
            ),
            (
                "native_text_len",
                &native_serving,
                &tools_req,
                encode(plain_no_stop),
                false,
            ),
            (
                "native_call_stop",
                &native_serving,
                &tools_req,
                encode(qwen_call),
                true,
            ),
            (
                "native_call_len",
                &native_serving,
                &tools_req,
                encode(qwen_call),
                false,
            ),
            (
                "native_think",
                &native_serving,
                &tools_req,
                encode(qwen_think_text),
                true,
            ),
            (
                "plain_stop",
                &plain_serving,
                &plain_req,
                encode(plain_stop),
                true,
            ),
            (
                "plain_no_stop",
                &plain_serving,
                &plain_req,
                encode(plain_no_stop),
                true,
            ),
        ];

        for (label, serving, req, out, stopped_by_id) in cases {
            let full = chat_reply(
                serving,
                &tokenizer,
                req,
                "chatcmpl-parity",
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.0,
                &media,
            )
            .unwrap_or_else(|e| panic!("{label} full: {e}"));
            let config = serving.chat.native_format().and_then(|format| {
                let mut plan = crate::grammar_serve::tool_plan(req).unwrap()?;
                let frame =
                    native_choice_frame(&serving.chat, &serving.render, &plan, req).unwrap();
                plan.constraining()
                    .then(|| Arc::new(native_parser_config_take_schemas(&mut plan, format, frame)))
            });
            let wire = chat_reply_wire(
                serving,
                &tokenizer,
                req,
                "chatcmpl-parity",
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.0,
                &media,
                config,
                false,
            )
            .unwrap_or_else(|e| panic!("{label} wire: {e}"));
            assert_eq!(wire.body.to_string(), full.body.to_string(), "{label} body");
            assert_eq!(
                wire.stopped_by_string, full.stopped_by_string,
                "{label} stop"
            );
            assert_eq!(wire.anomaly, full.anomaly, "{label} anomaly");
        }
    }

    #[test]
    fn streamed_finish_reuses_incremental_decode_and_parser_with_exact_parity() {
        let mut tools = Vec::new();
        for i in 0..4usize {
            tools.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{i}"),
                    "description": format!("Description for tool {i}"),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "query": {"type": "string"}
                        },
                        "required": ["query"],
                        "additionalProperties": false
                    }
                }
            }));
        }
        let tools_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": "auto",
            "stop": ["STOP"],
            "max_tokens": 256
        });
        let plain_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 256
        });

        let think_call = concat!(
            "plan step 1 and 2</think>\nSure, checking now.\n",
            "<tool_call>\n<function=tool_0>\n<parameter=query>\nhello world\n</parameter>\n",
            "<parameter=count>\n7\n</parameter>\n</function>\n</tool_call>"
        );
        let think_call_only = concat!(
            "brief thought</think>\n",
            "<tool_call>\n<function=tool_1>\n<parameter=query>\nonly call\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let unclosed_think_call = concat!(
            "unclosed thought before call",
            "<tool_call>\n<function=tool_0>\n<parameter=query>\nlate\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let think_prose_stop = "deep thoughts</think>\nanswer text STOP trailing";
        let capped_partial_call = concat!(
            "thinking</think>\n",
            "<tool_call>\n<function=tool_0>\n<parameter=query>\nhalf"
        );
        let unclosed_think_only = "only thinking with no close";
        let plain_prose = "reasoning block</think>\nplain final answer";
        let plain_stop = "reasoning block</think>\nhello STOP world";
        let corpus = format!(
            "{think_call}{think_call_only}{unclosed_think_call}{think_prose_stop}\
             {capped_partial_call}{unclosed_think_only}{plain_prose}{plain_stop}"
        );
        let (tokenizer, ids) = char_tokenizer(&corpus);
        let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids[&c]).collect() };

        let plain_serving = replay_serving(false, &[], true);
        let mut native_serving = replay_serving(false, &[], true);
        native_serving.chat = native_qwen_frontend();
        native_serving.render.enable_thinking = Some(true);

        let resume = crate::contract_stage::Resume {
            prefix_len: 16,
            prefix_slot: 0,
            snapshot_slot: 0,
            generation: 1,
            page_base: 0,
        };
        let prompt = [0u32, 1, 2];
        let media = crate::modality::MediaSpans::default();
        let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let meta = ChunkMeta {
            id: "chatcmpl-stream-parity".into(),
            model: native_serving.model_id.clone(),
            created: stamp.created(),
        };

        let mut plan = crate::grammar_serve::tool_plan(&tools_req)
            .unwrap()
            .unwrap();
        let frame = native_choice_frame(
            &native_serving.chat,
            &native_serving.render,
            &plan,
            &tools_req,
        )
        .unwrap();
        let config = Arc::new(native_parser_config_take_schemas(
            &mut plan,
            native_serving.chat.native_format().unwrap(),
            frame,
        ));

        let native_cases: [(&str, &str, bool); 7] = [
            ("think_call_prose", think_call, true),
            ("think_call_only", think_call_only, true),
            ("unclosed_think_call", unclosed_think_call, true),
            ("think_prose_stop", think_prose_stop, true),
            ("capped_partial_call", capped_partial_call, false),
            ("unclosed_think_only", unclosed_think_only, false),
            ("empty_native", "", true),
        ];

        for (label, text, stopped_by_id) in native_cases {
            let out = encode(text);
            let cold = chat_reply_wire(
                &native_serving,
                &tokenizer,
                &tools_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.25,
                &media,
                Some(Arc::clone(&config)),
                false,
            )
            .unwrap_or_else(|e| panic!("{label} cold: {e}"));

            let drive_stream = || {
                let mut stream = Some(NativeStream::new(Arc::clone(&config), &meta.id));
                let mut role = false;
                let mut saw_tool = false;
                let mut wire = Vec::new();
                for n in (0..out.len()).step_by(5).chain([out.len()]) {
                    let end = (n + 5).min(out.len());
                    let finalizing = n == out.len();
                    let _ = super::native::stream_single_request_native(
                        &mut wire,
                        &tools_req,
                        &out[..end],
                        false,
                        &mut stream,
                        true,
                        &mut role,
                        &meta,
                        &tokenizer,
                        finalizing,
                        !stopped_by_id,
                        &mut saw_tool,
                        None,
                    )
                    .unwrap_or_else(|e| panic!("{label} stream: {e}"));
                }
                (stream.unwrap(), saw_tool)
            };

            // 1) Full-body reuse matches cold bit-for-bit, and a second finish
            //    after parser consumption still matches via cold fallback.
            let (mut stream, _) = drive_stream();
            let cursors = stream.take_single_cursors().expect("single cursors");
            let reused_full = chat_reply_wire_streamed(
                &native_serving,
                &tokenizer,
                &tools_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.25,
                &media,
                Some(Arc::clone(&config)),
                false,
                Some(StreamedFinish {
                    publication: &cursors.publication,
                    native: Some(&mut stream),
                    reasoning_expected: true,
                    cached_stops: Some(cursors.stops.as_slice()),
                }),
                None,
            )
            .unwrap_or_else(|e| panic!("{label} reused_full: {e}"));
            assert_eq!(
                reused_full.body.to_string(),
                cold.body.to_string(),
                "{label} reused_full body"
            );
            assert_eq!(reused_full.anomaly, cold.anomaly, "{label} anomaly");
            assert_eq!(
                reused_full.stopped_by_string, cold.stopped_by_string,
                "{label} stop"
            );
            assert_eq!(
                reused_full.tool_calls_count,
                crate::serve_log::reply_tool_calls(&cold.body),
                "{label} tool_calls_count"
            );
            assert_eq!(
                reused_full.frame_markers,
                super::native::reply_frame_markers(&cold.body),
                "{label} frame_markers"
            );
            // Second call after parser was consumed must fall back cleanly.
            let second_full = chat_reply_wire_streamed(
                &native_serving,
                &tokenizer,
                &tools_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.25,
                &media,
                Some(Arc::clone(&config)),
                false,
                Some(StreamedFinish {
                    publication: &cursors.publication,
                    native: Some(&mut stream),
                    reasoning_expected: true,
                    cached_stops: Some(cursors.stops.as_slice()),
                }),
                None,
            )
            .unwrap_or_else(|e| panic!("{label} second_full: {e}"));
            assert_eq!(
                second_full.body.to_string(),
                cold.body.to_string(),
                "{label} second_full body"
            );

            // 2) StreamTailMode SSE wire bytes & log counts match cold bit-for-bit
            //    for both include_usage=false and include_usage=true.
            for include_usage in [false, true] {
                for continuous_usage in [false, true] {
                    let (mut stream, saw_tool) = drive_stream();
                    let cursors = stream.take_single_cursors().expect("single cursors");
                    let tail_reply = chat_reply_wire_streamed(
                        &native_serving,
                        &tokenizer,
                        &tools_req,
                        &meta.id,
                        &stamp,
                        &prompt,
                        &out,
                        &resume,
                        stopped_by_id,
                        EosPolicy::default(),
                        out.len(),
                        None,
                        &[],
                        0.25,
                        &media,
                        Some(Arc::clone(&config)),
                        false,
                        Some(StreamedFinish {
                            publication: &cursors.publication,
                            native: Some(&mut stream),
                            reasoning_expected: true,
                            cached_stops: Some(cursors.stops.as_slice()),
                        }),
                        Some(StreamTailMode {
                            include_usage,
                            tool_streamed: saw_tool,
                        }),
                    )
                    .unwrap_or_else(|e| panic!("{label} tail: {e}"));
                    assert_eq!(
                        tail_reply.tool_calls_count,
                        crate::serve_log::reply_tool_calls(&cold.body),
                        "{label} tail tool_calls"
                    );
                    assert_eq!(
                        tail_reply.frame_markers,
                        super::native::reply_frame_markers(&cold.body),
                        "{label} tail frame_markers"
                    );
                    assert_eq!(
                        crate::serve_log::reply_reasoning_tokens(&tail_reply.body),
                        crate::serve_log::reply_reasoning_tokens(&cold.body),
                        "{label} tail reasoning_tokens"
                    );
                    assert_eq!(tail_reply.anomaly, cold.anomaly, "{label} tail anomaly");
                    assert_eq!(
                        tail_reply.stopped_by_string, cold.stopped_by_string,
                        "{label} tail stop"
                    );
                    let mut cold_sse = Vec::new();
                    let mut fast_sse = Vec::new();
                    write_sse_tail(
                        &mut cold_sse,
                        &cold.body,
                        &meta,
                        true,
                        include_usage,
                        continuous_usage,
                        saw_tool,
                    );
                    write_sse_tail(
                        &mut fast_sse,
                        &tail_reply.body,
                        &meta,
                        true,
                        include_usage,
                        continuous_usage,
                        saw_tool,
                    );
                    assert_eq!(
                        fast_sse, cold_sse,
                        "{label} sse include_usage={include_usage} cont={continuous_usage}"
                    );
                }
            }
        }

        // 3) Plain non-native streaming turns (thinking + prose, thinking + stop).
        for (label, text, stopped_by_id) in [
            ("plain_prose", plain_prose, true),
            ("plain_stop", plain_stop, false),
        ] {
            let out = encode(text);
            let cold = chat_reply_wire(
                &plain_serving,
                &tokenizer,
                &plain_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.25,
                &media,
                None,
                false,
            )
            .unwrap();
            let mut pub_state = PublicationState::default();
            let stops = stop_strings(&plain_req);
            pub_state.cached_stops = Some(stops.clone());
            pub_state.visible.ingest(&tokenizer, &out, true).unwrap();
            let state = pub_state
                .answer
                .update(&tokenizer, &out, pub_state.visible.text(), true)
                .unwrap();
            pub_state
                .stops
                .cut(pub_state.visible.text(), &stops, state.start);

            let fast = chat_reply_wire_streamed(
                &plain_serving,
                &tokenizer,
                &plain_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                stopped_by_id,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.25,
                &media,
                None,
                false,
                Some(StreamedFinish {
                    publication: &pub_state,
                    native: None,
                    reasoning_expected: false,
                    cached_stops: pub_state.cached_stops.as_deref(),
                }),
                Some(StreamTailMode {
                    include_usage: true,
                    tool_streamed: false,
                }),
            )
            .unwrap();
            assert_eq!(fast.tool_calls_count, 0);
            assert_eq!(
                fast.frame_markers,
                super::native::reply_frame_markers(&cold.body)
            );
            assert_eq!(
                crate::serve_log::reply_reasoning_tokens(&fast.body),
                crate::serve_log::reply_reasoning_tokens(&cold.body),
            );
            let mut cold_sse = Vec::new();
            let mut fast_sse = Vec::new();
            write_sse_tail(&mut cold_sse, &cold.body, &meta, true, true, false, false);
            write_sse_tail(&mut fast_sse, &fast.body, &meta, true, true, false, false);
            assert_eq!(fast_sse, cold_sse, "{label} plain sse parity");
        }
    }

    #[test]
    fn retracted_visible_text_never_reuses_stale_stream_decode() {
        let (tokenizer, ids) = char_tokenizer("hello STOP tail");
        let full: Vec<u32> = "hello STOP tail".chars().map(|c| ids[&c]).collect();
        let truncated: Vec<u32> = "hello ".chars().map(|c| ids[&c]).collect();

        let mut visible = IncrementalVisibleText::default();
        visible.ingest(&tokenizer, &full, false).unwrap();
        // Simulate host-stop truncating `out` after streaming saw a longer slice.
        visible.ingest(&tokenizer, &truncated, true).unwrap();
        assert!(!visible.matches_finalized(&truncated, false));
        assert!(!visible.matches_finalized(&truncated, true));

        let serving = replay_serving(false, &[], true);
        let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        let resume = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 0,
            generation: 1,
            page_base: 0,
        };
        let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let media = crate::modality::MediaSpans::default();
        let pub_state = PublicationState {
            visible,
            ..PublicationState::default()
        };
        let reply = chat_reply_wire_streamed(
            &serving,
            &tokenizer,
            &req,
            "chatcmpl-retract",
            &stamp,
            &[0],
            &truncated,
            &resume,
            true,
            EosPolicy::default(),
            truncated.len(),
            None,
            &[],
            0.0,
            &media,
            None,
            false,
            Some(StreamedFinish {
                publication: &pub_state,
                native: None,
                reasoning_expected: false,
                cached_stops: None,
            }),
            None,
        )
        .unwrap();
        assert_eq!(reply.body["choices"][0]["message"]["content"], "hello ");
    }
}
