//! `chat_reply`, request control errors, prompt ids, reasoning controls and `chat_input`; moved out of `serve.rs` unchanged (wave 0).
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
}

#[inline]
fn push_u32_decimal(buf: &mut Vec<u8>, mut value: u32) {
    if value == 0 {
        buf.push(b'0');
        return;
    }
    let mut digits = [0u8; 10];
    let mut pos = digits.len();
    while value > 0 {
        pos -= 1;
        digits[pos] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    buf.extend_from_slice(&digits[pos..]);
}

/// Serialize a buffered chat reply body to compact JSON, optionally streaming
/// `prompt_token_ids` straight from `&[u32]` without building a
/// `serde_json::Value::Array` DOM. When `resp` already holds a placeholder
/// `"prompt_token_ids"` key (inserted by `chat_reply_wire`), the field stays
/// in its exact `preserve_order` position; otherwise it is appended at the end.
pub(crate) fn serialize_chat_reply_body(
    resp: &serde_json::Value,
    prompt_token_ids: Option<&[u32]>,
) -> String {
    let Some(ids) = prompt_token_ids else {
        return resp.to_string();
    };
    let Some(map) = resp.as_object() else {
        return resp.to_string();
    };
    const FIELD: &str = "prompt_token_ids";
    let mut out = Vec::with_capacity(ids.len().saturating_mul(7).saturating_add(1024));
    out.push(b'{');
    let mut first = true;
    let mut emitted_ids = false;
    let emit_ids = |out: &mut Vec<u8>, first: &mut bool| {
        if !*first {
            out.push(b',');
        }
        *first = false;
        out.extend_from_slice(br#""prompt_token_ids":["#);
        for (idx, &id) in ids.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            push_u32_decimal(out, id);
        }
        out.push(b']');
    };
    for (k, v) in map {
        if k == FIELD {
            if !emitted_ids {
                emit_ids(&mut out, &mut first);
                emitted_ids = true;
            }
            continue;
        }
        if !first {
            out.push(b',');
        }
        first = false;
        let _ = serde_json::to_writer(&mut out, k);
        out.push(b':');
        let _ = serde_json::to_writer(&mut out, v);
    }
    if !emitted_ids {
        emit_ids(&mut out, &mut first);
    }
    out.push(b'}');
    String::from_utf8(out).expect("JSON serialization is valid UTF-8")
}

/// The reply body both paths send: the answer text, the reasoning split and the
/// finish reason a stop string or a stop id implies.
///
/// `generated` is every token this request sampled. A default `EosPolicy`
/// keeps the historical `out.len()` usage count; a gated request counts every
/// generated token, including a suppressed terminal.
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
    )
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
    config.declared_tools = Some(plan.tools.iter().map(|decl| decl.name.clone()).collect());
    config.selected_tool = plan.selected_name().map(str::to_string);
    config.require_call =
        (plan.required && frame != ChoiceFrame::RequiredAsAuto) || plan.selected_name().is_some();
    config.allow_parallel = plan.parallel.unwrap_or(true);
    config.schemas = Some(
        plan.tools
            .iter_mut()
            .map(|decl| (decl.name.clone(), std::mem::take(&mut decl.parameters)))
            .collect(),
    );
    config.starts_in_tool_calls = frame == ChoiceFrame::CallBlock && dsml;
    if dsml {
        config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    }
    config
}

/// One assistant turn before its chat or Responses envelope is chosen.
pub(super) struct ChatProjection {
    pub(super) finish: String,
    pub(super) message: serde_json::Value,
    text: String,
    response_logprobs: Option<serde_json::Value>,
    pub(super) layout: ToolItemLayout,
    pub(super) reasoning_tokens: u64,
    pub(super) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    pub(super) stopped_by_string: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project_chat_choice(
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
) -> Result<ChatProjection> {
    // Decode once and reuse the visible text and close offsets across the
    // answer split, native boundary check, logprob projection, and reasoning
    // token accounting.
    let visible = tokenizer.decode_visible(out)?;
    let visible_len = visible.len();
    let added_close = ember_core::reasoning::added_close_offsets(tokenizer, out);
    let native_format = serving.chat.native_format();
    let mut parsed_tool_plan = if admitted {
        crate::grammar_serve::tool_plan_admitted(req, native_format.is_some())
            .ok()
            .flatten()
    } else {
        crate::grammar_serve::tool_plan(req).ok().flatten()
    };
    let native_requested = native_format.is_some()
        && parsed_tool_plan
            .as_ref()
            .is_some_and(|plan| plan.constraining());
    let frame = match parsed_tool_plan.as_ref() {
        Some(plan) => native_choice_frame(&serving.chat, &serving.render, plan, req)?,
        None => ChoiceFrame::Open,
    };
    let mut native_config = None;
    let (
        base_close,
        base_has_reasoning,
        reasoning,
        answer,
        untruncated_answer_len,
        stopped_by_string,
    ) = if native_requested {
        let (base_close, base_reasoning, base_answer) =
            split_answer_close_from(tokenizer, out, &visible, added_close.as_deref())?;
        let base_has_reasoning = base_reasoning.is_some();
        // A native tool turn must not split a literal `</think>` inside an
        // argument or a `</think>` after the first tool marker. Use the same
        // boundary rule as the SSE lane: split only when a close marker
        // precedes the first native tool marker, and only when the rendered
        // template actually opened thinking.
        let plan = parsed_tool_plan
            .as_mut()
            .expect("a constraining native plan");
        let format = native_format.expect("a native format");
        // The buffered parser consumes its config. Only a failed parse needs
        // to reconstruct the published prefix, using the original request.
        let mut config = native_parser_config_take_schemas(plan, format, ChoiceFrame::Open);
        // Native tool turns are rendered with thinking off (chat_input forces
        // the control); the split must use that fact, not the request's
        // silence plus a thinking-by-default style.
        let opens_thinking = reasoning_preamble_expected(
            &serving.chat,
            false,
            false,
            true,
            req,
            serving.render.enable_thinking,
        )?;
        let split = opens_thinking
            && base_close
                .is_some_and(|close| native_close_is_boundary(&visible, close, Some(&config)));
        let dsml = matches!(
            config.format,
            ember_core::tool_parser::NativeToolFormat::Dsml { .. }
        );
        config.require_call = (plan.required && frame != ChoiceFrame::RequiredAsAuto)
            || plan.selected_name().is_some();
        config.starts_in_tool_calls = frame == ChoiceFrame::CallBlock && dsml;
        native_config = Some(config);
        if split {
            let (split_answer_cut, split_stopped) = match cut_at_stop(stops, &base_answer) {
                Some(cut) => (cut.to_string(), true),
                None => (base_answer, false),
            };
            let untruncated_len = split_answer_cut.len();
            (
                base_close,
                base_has_reasoning,
                base_reasoning,
                split_answer_cut,
                untruncated_len,
                split_stopped,
            )
        } else {
            let (cut, stopped) = match cut_at_stop(stops, &visible) {
                Some(cut) => (cut.to_string(), true),
                None => (visible, false),
            };
            let (reasoning, answer) = if opens_thinking {
                // No close marker before the first tool marker: the prompt's
                // reasoning block is still open, so everything before that
                // marker (all of it when there is none, e.g. a `max_tokens` cut
                // mid-thought) is reasoning, exactly what the SSE lane
                // publishes as `reasoning_content` (`native_view_full`). A
                // whitespace-only preamble is no region, as in `split_reasoning`.
                let tool = native_tool_marker(&cut).unwrap_or(cut.len());
                (
                    Some(cut[..tool].to_string()).filter(|text| !text.trim().is_empty()),
                    cut[tool..].to_string(),
                )
            } else {
                (None, cut)
            };
            let untruncated_len = answer.len();
            (
                base_close,
                base_has_reasoning,
                reasoning,
                answer,
                untruncated_len,
                stopped,
            )
        }
    } else {
        let (base_close, base_reasoning, base_answer) =
            split_answer_close_owned(tokenizer, out, visible, added_close.as_deref())?;
        let base_has_reasoning = base_reasoning.is_some();
        // Where the stop came from: a stop id in the record, a client's
        // stop string, or the token budget running out.
        let base_answer_len = base_answer.len();
        let (answer, stopped_by_string) = match cut_at_stop(stops, &base_answer) {
            Some(cut) => (cut.to_string(), true),
            None => (base_answer, false),
        };
        (
            base_close,
            base_has_reasoning,
            base_reasoning,
            answer,
            base_answer_len,
            stopped_by_string,
        )
    };
    let response_logprobs = match logprob_request {
        Some(request) => {
            let content_start =
                visible_len
                    .checked_sub(untruncated_answer_len)
                    .ok_or_else(|| {
                        LogprobHttpError::invalid_output(
                            "answer content is not a suffix of the decoded token stream",
                        )
                    })?;
            let projected = crate::logprobs_live::content_entries(
                tokenizer,
                out,
                logprob_entries,
                content_start,
                content_start + answer.len(),
            )?;
            Some(projected_logprobs_value(&projected, request, tokenizer)?)
        }
        None => None,
    };
    let native = match native_config {
        Some(config) => native_tool_reply_with_config(
            &serving.chat,
            req,
            config,
            &answer,
            reasoning.clone(),
            stopped_by_id,
            stopped_by_string,
            id,
            frame,
        )?,
        None => None,
    };
    let mut anomaly = None;
    let mut layout = ToolItemLayout::default();
    let (finish, message, text) = match native {
        Some(reply) => {
            anomaly = reply.anomaly;
            layout = reply.layout;
            (reply.finish, reply.message, reply.text)
        }
        None => {
            let base_finish = if stopped_by_id || stopped_by_string {
                "stop"
            } else {
                "length"
            };
            // Re-use the validated plan from above.
            let tool_plan = parsed_tool_plan.filter(|plan| plan.constraining());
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
            match tool_call {
                Some(call) => {
                    layout.completed_calls = 1;
                    (
                        "tool_calls".into(),
                        crate::grammar_serve::tool_call_message(&call, &stamp.grammar_call_id()),
                        String::new(),
                    )
                }
                None => {
                    let mut message = serde_json::json!({"role": "assistant", "content": answer});
                    if let Some(r) = reasoning {
                        message["reasoning_content"] = serde_json::Value::String(r);
                    }
                    (base_finish.into(), message, answer)
                }
            }
        }
    };
    // The reasoning count follows the region `chat_reply` actually published:
    // a tool call with no `reasoning_content` has no reasoning region to report,
    // even if the model emitted a marker before the call. The count is always
    // present on Chat, with zero for an ordinary answer, matching the reference
    // `completion_tokens_details` contract.
    let reasoning_tokens = chat_reasoning_tokens_for_reply_from(
        tokenizer,
        out,
        base_close,
        base_has_reasoning,
        message
            .get("reasoning_content")
            .and_then(|value| value.as_str()),
    );
    Ok(ChatProjection {
        finish,
        message,
        text,
        response_logprobs,
        layout,
        reasoning_tokens,
        anomaly,
        stopped_by_string,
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
) -> Result<ChatReply> {
    let ChatProjection {
        finish,
        message,
        text,
        response_logprobs,
        reasoning_tokens,
        anomaly,
        stopped_by_string,
        ..
    } = project_chat_choice(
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
        &stop_strings(req),
    )?;
    // Per-modality counts are additive to the documented usage shape: a
    // text-only request keeps exactly the fields every earlier release emitted.
    // For media, `prompt_tokens_details` gains the OpenAI field names and the
    // `ember` block carries the span breakdown a receipt can verify.
    let completion_tokens = chat_completion_tokens(eos, out.len(), generated);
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
    let mut ember = serde_json::json!({
        "replay_seconds": elapsed,
        "stage": if serving.contract { "contract" } else { "template" },
        "cached_tokens": resume.prefix_len,
        "snapshot_slot": resume.snapshot_slot,
    });
    if serving.session_cache && serving.contract {
        // The block-index view of the same adopted prefix. `cached_tokens`
        // above is the byte-level truth from the restore; these fields say
        // which block geometry produced it and how many whole blocks matched.
        // `enabled` is the switch; `effective` says the boot can actually hit
        // or store (`PrefixBoot::complete`), so an incomplete identity is not
        // reported as a working cache.
        let block = serving.page_tokens.max(1);
        let effective = serving
            .prefix_boot
            .as_ref()
            .is_some_and(PrefixBoot::complete);
        ember["session_cache"] = serde_json::json!({
            "enabled": true,
            "effective": effective,
            "block_tokens": block,
            "hit_tokens": resume.prefix_len,
            "matched_blocks": resume.prefix_len / block,
        });
    }
    if !media.is_empty() {
        ember["prompt_tokens_by_modality"] = serde_json::json!({
            "text": media.text_tokens,
            "image": media.image_tokens,
            "audio": media.audio_tokens,
        });
        ember["spans"] = serde_json::to_value(&media.spans).unwrap_or(serde_json::Value::Null);
    }
    let mut resp = serde_json::json!({
        "id": id,
        "object": "chat.completion",
        "created": stamp.created(),
        "model": serving.model_id,
        "choices": [{
            "index": 0,
            "message": message,
            "text": text,
            "finish_reason": finish,
            "logprobs": serde_json::Value::Null,
        }],
        // One usage shape for both serving modes, in the nesting the API
        // documents: `cached_tokens` lives in `prompt_tokens_details`, never at
        // the top level.
        "usage": usage,
        "ember": ember,
    });
    if let Some(logprobs) = response_logprobs {
        resp["choices"][0]["logprobs"] = logprobs;
    }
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
    pub ids: Vec<u32>,
    pub budget: i64,
    /// `ignore_eos`/`min_tokens`; a request-level stop policy.
    pub eos: EosPolicy,
    /// Validated `stop_token_ids`/`stop_token_sequences` sequences. Single-id
    /// sequences are merged into the lane's terminal check; longer sequences
    /// are matched on the published token stream.
    pub token_stops: Vec<Vec<u32>>,
    pub sampling: ember_core::stage::Sampling,
    pub logprobs: Option<ChatLogprobRequest>,
    /// A grammar request's live state; `None` is unconstrained.
    pub grammar: Option<crate::grammar_serve::GrammarLane>,
    /// Whether a tool call is grammar-constrained: content deltas are
    /// suppressed and the reply is the call, never streamed as text.
    pub tool: bool,
    /// A native-family tool request. The parser is created per lane; this is
    /// the immutable request plan (format, declared names, choice, bounds).
    pub native: Option<ember_core::tool_parser::ParserConfig>,
    /// Whether the rendered prompt enables reasoning, so a streaming logprob
    /// projection must withhold content until the reasoning marker appears.
    pub reasoning_expected: bool,
    /// The last whole page at or before the last token a replay of this
    /// conversation reproduces ([`session_prompt_span`]). `0` when the prompt
    /// has no whole page there. The ladder splits at it and the store/extend
    /// paths refuse anything past it.
    pub session_boundary: usize,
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
    /// Whether the client asked for cumulative counts during generation
    /// (`continuous_usage_stats` together with `include_usage`).
    pub continuous_usage_stats: bool,
    /// The request-level test switches this request asked for
    /// (`--allow-test-requests`); [`TestControls::default`] otherwise.
    pub test: TestControls,
}

impl ChatInput {
    /// Clones this input when unconstrained (`grammar.is_none()`), returning `None`
    /// for grammar-constrained requests whose state cannot be shared across ranks.
    pub(crate) fn try_clone_without_grammar(&self) -> Option<Self> {
        if self.grammar.is_some() {
            return None;
        }
        Some(Self {
            ids: self.ids.clone(),
            budget: self.budget,
            eos: self.eos,
            token_stops: self.token_stops.clone(),
            sampling: self.sampling.clone(),
            logprobs: self.logprobs.clone(),
            grammar: None,
            tool: self.tool,
            native: self.native.clone(),
            reasoning_expected: self.reasoning_expected,
            session_boundary: self.session_boundary,
            exact_end_ok: self.exact_end_ok,
            shared_head: self.shared_head,
            images: self.images.clone(),
            audio: self.audio.clone(),
            media: self.media.clone(),
            streaming: self.streaming,
            include_usage: self.include_usage,
            continuous_usage_stats: self.continuous_usage_stats,
            test: self.test,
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

/// A control present with the wrong JSON type is refused, not silently read as
/// absent: `{"n": "4"}` answering 200 with one completion looks like an honored
/// control to a client that misconfigured it. `null` counts as absent everywhere.
pub(crate) fn type_errors(req: &serde_json::Value) -> Vec<String> {
    let entries: &[(&str, &str, fn(&serde_json::Value) -> bool)] = &[
        ("n", "an integer", |v| v.is_i64() || v.is_u64()),
        // The seed is typed by `sampling_value_errors`: `u64`, and `null` is
        // *not* an absent control there (the official `integer()` does not
        // filter null, `request.rs:553-565`).
        ("max_tokens", "an integer", |v| v.is_i64() || v.is_u64()),
        ("max_completion_tokens", "an integer", |v| {
            v.is_i64() || v.is_u64()
        }),
        // JSON has one number type: `0` and `1` are valid temperatures and
        // top-p values. Only the non-number spellings are type errors.
        ("temperature", "a number", serde_json::Value::is_number),
        ("top_p", "a number", serde_json::Value::is_number),
        ("top_k", "an integer", |v| v.is_i64() || v.is_u64()),
        (
            "frequency_penalty",
            "a number",
            serde_json::Value::is_number,
        ),
        ("presence_penalty", "a number", serde_json::Value::is_number),
        (
            "repetition_penalty",
            "a number",
            serde_json::Value::is_number,
        ),
        ("min_p", "a number", serde_json::Value::is_number),
        ("stream", "a boolean", serde_json::Value::is_boolean),
        // The reasoning controls are parsed by `reasoning_controls`, which
        // names the object keys and conflicts; this entry only keeps a
        // non-object/non-boolean `thinking` from reaching the renderer.
        // A JSON number reaches the frontend's own range rule: the DSV41
        // recipe accepts an integer 1..=100 and refuses every other number
        // with the official text.
        ("reasoning_effort", "a string or a number", |v| {
            v.is_string() || v.is_number()
        }),
        (
            "chat_template_kwargs",
            "an object",
            serde_json::Value::is_object,
        ),
        // `ignore_eos`/`continue_final_message` are only checked for `== true`
        // below, so a wrongly typed value would slip past that check and be
        // silently read as the neutral default — exactly what this gate exists
        // to prevent (found live on GPU in the API acceptance run).
        ("ignore_eos", "a boolean", serde_json::Value::is_boolean),
        (
            "continue_final_message",
            "a boolean",
            serde_json::Value::is_boolean,
        ),
        // Only a non-negative integer is a token count. A negative value or a
        // float would otherwise be read as the neutral default.
        ("min_tokens", "a non-negative integer", |v| {
            v.is_u64() || v.as_i64().is_some_and(|n| n >= 0)
        }),
        ("logit_bias", "an object", serde_json::Value::is_object),
        ("tools", "an array", serde_json::Value::is_array),
        ("tool_choice", "a string or an object", |v| {
            v.is_string() || v.is_object()
        }),
        (
            "parallel_tool_calls",
            "a boolean",
            serde_json::Value::is_boolean,
        ),
        ("stop", "a string or an array of strings", |v| {
            v.is_string()
                || v.as_array()
                    .is_some_and(|a| a.iter().all(|s| s.is_string()))
        }),
        // Harmless request metadata: accepted, but a wrong shape is still a
        // client error rather than a silently dropped value.
        ("messages", "an array", serde_json::Value::is_array),
        ("model", "a string", serde_json::Value::is_string),
        ("user", "a string", serde_json::Value::is_string),
        ("metadata", "an object", serde_json::Value::is_object),
        ("prompt_cache_key", "a string", serde_json::Value::is_string),
        ("service_tier", "a string", serde_json::Value::is_string),
        ("store", "a boolean", serde_json::Value::is_boolean),
        (
            "return_token_ids",
            "a boolean",
            serde_json::Value::is_boolean,
        ),
        ("functions", "an array", serde_json::Value::is_array),
        ("function_call", "a string or an object", |v| {
            v.is_string() || v.is_object()
        }),
        ("response_format", "an object", serde_json::Value::is_object),
        ("stream_options", "an object", serde_json::Value::is_object),
        ("logprobs", "a boolean", serde_json::Value::is_boolean),
        ("top_logprobs", "an integer", |v| v.is_i64() || v.is_u64()),
        ("prompt_logprobs", "an integer", |v| {
            v.is_i64() || v.is_u64()
        }),
        ("reasoning", "an object", serde_json::Value::is_object),
        ("modalities", "an array of strings", |v| {
            v.as_array()
                .is_some_and(|a| !a.is_empty() && a.iter().all(|s| s.is_string()))
        }),
        (
            "web_search_options",
            "an object",
            serde_json::Value::is_object,
        ),
    ];
    entries
        .iter()
        .filter_map(|(name, expected, ok)| {
            let v = req.get(*name)?;
            (!v.is_null() && !ok(v)).then(|| format!("{name} must be {expected}"))
        })
        .collect()
}

/// The one client-sampling control whose JSON type is not enough to prove it
/// can be staged: the seed is a `u64` in the official runtime
///. Its `integer()`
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
/// rather than silently ignored. A control
/// set to its neutral value (`n: 1`, `ignore_eos: false`, `logprobs: null`) is a
/// no-op and stays accepted.
#[cfg(test)]
pub(crate) fn request_control_errors(req: &serde_json::Value) -> Vec<String> {
    request_control_errors_with(req, false)
}

/// [`request_control_errors`] with the server's benchmark gate. Without
/// `--allow-ignore-eos`, `ignore_eos: true` and a non-zero `min_tokens` keep the
/// typed refusal; with it, both are accepted by name.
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
pub(crate) fn request_control_errors_for(
    req: &serde_json::Value,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    dsml: bool,
) -> Vec<String> {
    let mut errors = Vec::new();
    // The request-level test switches are a namespace, not one control: a boot
    // that did not opt in refuses the object whatever it carries, so a neutral
    // value cannot be used to probe for the switch.
    if let Err(error) = TestControls::parse(req, allow_test_requests) {
        errors.push(error);
    }
    if let Err(error) = validate_stop_surface(req, false) {
        errors.push(error.to_string());
    }
    let present_non_null = |name: &str| req.get(name).is_some_and(|v| !v.is_null());
    if let Some(n) = req.get("n").and_then(|v| v.as_i64()) {
        if n != 1 {
            errors.push(format!(
                "n = {n}: this server answers one completion per request"
            ));
        }
    }
    // `seed`, `store`, `return_token_ids`, `functions`, `function_call`,
    // `web_search_options` and the token-stop controls are request-owned in the
    // official decoder, which rejects only `logit_bias` and `guided_json`
    for (name, why) in [
        (
            "logit_bias",
            "no graph binds a per-token bias input, so a bias could not reach the sampler",
        ),
        (
            "reasoning",
            "the OpenRouter reasoning object is not parsed; use reasoning_effort, thinking or \
             chat_template_kwargs",
        ),
    ] {
        // `store: false` is the stateless default and stays accepted; a
        // non-boolean is already a type error.
        if name == "store" && req.get("store").and_then(|v| v.as_bool()) != Some(true) {
            continue;
        }
        // An empty bias is a semantic no-op; only a non-empty map is refused.
        if name == "logit_bias"
            && req
                .get("logit_bias")
                .and_then(|v| v.as_object())
                .is_some_and(|bias| bias.is_empty())
        {
            continue;
        }
        if present_non_null(name) {
            errors.push(format!("{name} is not supported: {why}"));
        }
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
    for (name, why) in [
        (
            "ignore_eos",
            "the package's stop ids are honoured by the sampler and the host loop alike",
        ),
        (
            "continue_final_message",
            "the chat template renders whole turns, not a continuation of the last one",
        ),
    ] {
        if name == "ignore_eos" && allow_ignore_eos {
            continue;
        }
        if req.get(name).and_then(|v| v.as_bool()) == Some(true) {
            errors.push(format!("{name} = true is not supported: {why}"));
        }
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
    errors.extend(reasoning_control_errors(req, dsml));
    errors.extend(sampling_value_errors(req));
    errors.extend(budget_control_errors(req));
    errors
}

/// `stream_options` carries one option today; anything else in it is refused
/// rather than dropped, because a dropped option looks like accepted behavior.
pub(crate) fn stream_option_errors(req: &serde_json::Value) -> Vec<String> {
    let Some(opts) = req.get("stream_options") else {
        return Vec::new();
    };
    let Some(obj) = opts.as_object() else {
        return vec!["stream_options must be an object".to_string()];
    };
    let mut errors = Vec::new();
    for (key, value) in obj {
        match key.as_str() {
            // Both options are request-owned in the official decoder
            //. `continuous_usage_stats`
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
    for name in ["max_tokens", "max_completion_tokens"] {
        if let Some(value) = req.get(name).and_then(|v| v.as_i64()) {
            if value <= 0 {
                errors.push(format!(
                    "{name} must be a positive integer (got {value}); the runtime                      would otherwise clamp it to one token"
                ));
                continue;
            }
        }
        if let Some(value) = req.get(name).and_then(|v| v.as_u64()) {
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
    match (
        req.get("max_tokens").and_then(|v| v.as_i64()),
        req.get("max_completion_tokens").and_then(|v| v.as_i64()),
    ) {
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
/// `default_max_tokens` and caps the reservation to. A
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PromptLogprobSurface {
    Absent,
    /// Both bindings and at least one scored-prefill graph are declared and
    /// shape-checked. Serving still requires a graph that writes the output.
    Declared(PromptLogprobGeometry),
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
                 {}), but no emitted graph node writes {PROMPT_LOGPROBS_BUFFER}: the \
                 exporter emits the bindings and graph slots without the device-side \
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
pub(crate) fn grammar_request_refusal(
    contract: bool,
    has_grammar_engine: bool,
    speculation: Speculation,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    if !contract {
        return Some(crate::grammar_serve::GrammarRefusal::invalid(
            "structured output requires contract serving; restart ember serve with --contract",
        ));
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
    // `TokenizerSettings.bos_token`;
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
/// empty prompt. A declared DeepSeek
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
pub(crate) fn validate_prompt_ids(ids: &[u32], vocab: usize) -> Result<()> {
    if ids.iter().any(|id| *id as usize >= vocab) {
        anyhow::bail!("token prompt must contain valid vocabulary IDs");
    }
    Ok(())
}

/// Refuse a prompt that carries a token the package's frontend excludes.
///
/// `FrontendContract.rejected_tokens` is the official runtime's input guard
///. A text-only DeepSeek V4.1 package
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
/// marker object. A `json_schema`
/// format is not a frontend option: the official runtime appends it to the
/// leading system turn as an instruction before rendering
///, which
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

/// The reasoning controls a request may spell three ways.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReasoningControls {
    /// `enable_thinking`, `thinking: bool`, `thinking: {"type":"enabled|disabled"}`,
    /// or `chat_template_kwargs.enable_thinking` / `.thinking`.
    pub(crate) enable_thinking: Option<bool>,
    /// `chat_template_kwargs.thinking_mode`: the native DeepSeek spelling.
    /// It wins over `enable_thinking` when both are explicit, as the official
    /// encoder prefers `thinking_mode`.
    pub(crate) thinking_mode: Option<bool>,
    /// The raw wire effort. The DSML recipe accepts aliases the legacy
    /// templates do not, so normalization is per frontend.
    pub(crate) effort: Option<String>,
    /// Whether the effort arrived as a JSON integer. The official DSML encoder
    /// accepts a numeric score only as a number; the string `"42"` is not a
    /// label and is refused.
    pub(crate) effort_is_integer: bool,
    /// `thinking.keep` / `chat_template_kwargs.preserve_thinking`.
    pub(crate) preserve_thinking: Option<bool>,
}

pub(crate) fn reasoning_bool(value: &serde_json::Value, name: &str) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("{name} must be a boolean"))
}

pub(crate) fn reasoning_effort_text(
    value: &serde_json::Value,
    name: &str,
) -> Result<(String, bool), String> {
    match value {
        serde_json::Value::String(text) => Ok((text.clone(), false)),
        // The DeepSeek recipe accepts an integer budget as well as aliases.
        serde_json::Value::Number(number) => Ok((number.to_string(), true)),
        _ => Err(format!("{name} must be a string or an integer budget")),
    }
}

pub(crate) fn merge_enable(
    controls: &mut ReasoningControls,
    value: bool,
    name: &str,
) -> Result<(), String> {
    if let Some(previous) = controls.enable_thinking {
        if previous != value {
            return Err(format!(
                "{name} = {value} conflicts with another thinking control in the same request"
            ));
        }
    }
    controls.enable_thinking = Some(value);
    Ok(())
}

pub(crate) fn merge_effort(
    controls: &mut ReasoningControls,
    value: String,
    numeric: bool,
    name: &str,
) -> Result<(), String> {
    if let Some(previous) = &controls.effort {
        if previous != &value {
            return Err(format!(
                "{name} = {value:?} conflicts with another reasoning_effort in the same request"
            ));
        }
    }
    controls.effort = Some(value);
    controls.effort_is_integer = numeric;
    Ok(())
}

/// Parse every supported spelling of the reasoning control into one value.
///
/// The accepted surface is the union real clients use: OpenAI's
/// `reasoning_effort`, DeepSeek's `thinking: {"type": ...}` and vLLM/SGLang's
/// `chat_template_kwargs`. A spelling this build cannot honour is a named
/// error, never a silent no-op.
pub(crate) fn reasoning_controls(req: &serde_json::Value) -> Result<ReasoningControls, String> {
    let mut controls = ReasoningControls::default();
    if let Some(value) = req
        .get("chat_template_kwargs")
        .filter(|value| !value.is_null())
    {
        let Some(object) = value.as_object() else {
            return Err("chat_template_kwargs must be an object".to_string());
        };
        for (key, value) in object {
            // The official DSV41 encoder merges the kwargs into the template
            // and filters a null value before using it
            //: a null *recognised*
            // control is absent, not an error. `thinking` and `preserve_thinking`
            // are not in that option list, so a null one is refused like any
            // other value (the DSML gate reports the official text).
            if value.is_null()
                && matches!(
                    key.as_str(),
                    "enable_thinking" | "thinking_mode" | "reasoning_effort"
                )
            {
                continue;
            }
            match key.as_str() {
                "enable_thinking" => {
                    let enabled = reasoning_bool(value, "chat_template_kwargs.enable_thinking")?;
                    merge_enable(
                        &mut controls,
                        enabled,
                        "chat_template_kwargs.enable_thinking",
                    )?;
                }
                "thinking" => {
                    let enabled = reasoning_bool(value, "chat_template_kwargs.thinking")?;
                    merge_enable(&mut controls, enabled, "chat_template_kwargs.thinking")?;
                }
                "thinking_mode" => {
                    let text = value.as_str().ok_or_else(|| {
                        "chat_template_kwargs.thinking_mode must be \"thinking\" or \"chat\""
                            .to_string()
                    })?;
                    controls.thinking_mode = Some(match text {
                        "thinking" => true,
                        "chat" => false,
                        other => {
                            return Err(format!(
                                "chat_template_kwargs.thinking_mode {other:?} is not supported; use thinking or chat"
                            ))
                        }
                    });
                }
                "reasoning_effort" => {
                    let (effort, numeric) =
                        reasoning_effort_text(value, "chat_template_kwargs.reasoning_effort")?;
                    merge_effort(
                        &mut controls,
                        effort,
                        numeric,
                        "chat_template_kwargs.reasoning_effort",
                    )?;
                }
                "preserve_thinking" => {
                    controls.preserve_thinking = Some(reasoning_bool(
                        value,
                        "chat_template_kwargs.preserve_thinking",
                    )?);
                }
                other => {
                    return Err(format!(
                        "chat_template_kwargs.{other} is not supported: only enable_thinking, \
                         thinking, reasoning_effort and preserve_thinking are read"
                    ))
                }
            }
        }
    }
    // DeepSeek's hosted Chat Completions API documents this top-level object
    // (`{"type": "enabled"|"disabled"}`, nullable) and gives `type` precedence
    // over `reasoning_effort` for selecting the mode
    // (`api-docs.deepseek.com/api/create-chat-completion`). The model's
    // reference encoder takes the same switch as `thinking_mode`
    // (`thinking` vs `chat`). The NVIDIA runtime reads the field only on
    // Messages (`server/protocol/decode.rs:501-510`); that is the baseline's
    // gap, not the model contract.
    if let Some(value) = req.get("thinking").filter(|value| !value.is_null()) {
        match value {
            serde_json::Value::Bool(enabled) => {
                merge_enable(&mut controls, *enabled, "thinking")?;
            }
            serde_json::Value::Object(object) => {
                let mut enabled = None;
                for (key, value) in object {
                    match key.as_str() {
                        "type" => {
                            let text = value.as_str().ok_or_else(|| {
                                "thinking.type must be \"enabled\" or \"disabled\"".to_string()
                            })?;
                            enabled = Some(match text {
                                "enabled" => true,
                                "disabled" => false,
                                other => {
                                    return Err(format!(
                                        "thinking.type {other:?} is not supported; use enabled \
                                         or disabled"
                                    ))
                                }
                            });
                        }
                        "effort" => {
                            let (effort, numeric) =
                                reasoning_effort_text(value, "thinking.effort")?;
                            merge_effort(&mut controls, effort, numeric, "thinking.effort")?;
                        }
                        "keep" => {
                            controls.preserve_thinking =
                                Some(reasoning_bool(value, "thinking.keep")?);
                        }
                        other => {
                            return Err(format!(
                                "thinking.{other} is not supported: only type, effort and keep \
                                 are read"
                            ))
                        }
                    }
                }
                let enabled = enabled.ok_or_else(|| {
                    "thinking object requires type enabled or disabled".to_string()
                })?;
                merge_enable(&mut controls, enabled, "thinking")?;
            }
            _ => {
                return Err(
                    "thinking must be a boolean or an object with type enabled/disabled"
                        .to_string(),
                )
            }
        }
    }
    if let Some(value) = req.get("enable_thinking").filter(|value| !value.is_null()) {
        // The official chat decoder copies this top-level option straight into
        // the frontend's template options (`server/protocol/decode.rs:539-549`).
        let enabled = reasoning_bool(value, "enable_thinking")?;
        merge_enable(&mut controls, enabled, "enable_thinking")?;
    }
    if let Some(value) = req.get("reasoning_effort").filter(|value| !value.is_null()) {
        let (effort, numeric) = reasoning_effort_text(value, "reasoning_effort")?;
        merge_effort(&mut controls, effort, numeric, "reasoning_effort")?;
    }
    // The official encoder resolves `thinking_mode` first and falls back to
    // `enable_thinking`; an explicit thinking_mode therefore wins.
    if let Some(mode) = controls.thinking_mode {
        controls.enable_thinking = Some(mode);
    }
    if let Some(effort) = &controls.effort {
        if !valid_reasoning_effort(effort) {
            return Err(format!(
                "reasoning_effort {effort:?} is not supported; use {}",
                REASONING_EFFORT_NAMES.join(", ")
            ));
        }
    }
    Ok(controls)
}

/// The named levels every frontend maps. One list drives both the accepted
/// set and the gate's error text, so an accepted spelling is never omitted
/// from the advice.
pub(crate) const REASONING_EFFORT_NAMES: [&str; 9] = [
    "none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

/// The union both renderers accept at admission: the protocol aliases plus
/// any numeric spelling. The range belongs to the frontend: the DSML recipe
/// accepts an integer 1..=100 and refuses the rest with the official text
///, while a legacy template maps
/// named levels only. Keeping the range out of this gate is what lets each
/// frontend refuse with its own message.
pub(crate) fn valid_reasoning_effort(effort: &str) -> bool {
    REASONING_EFFORT_NAMES.contains(&effort) || effort.parse::<f64>().is_ok()
}

pub(crate) fn reasoning_control_errors(req: &serde_json::Value, dsml: bool) -> Vec<String> {
    // A DSV41 package refuses both non-official spellings even when the value
    // is null; the official encoder
    // filters null only for options it recognises. Report the official text
    // before the generic boolean check so the client sees the same refusal.
    if dsml {
        if let Some(object) = req
            .get("chat_template_kwargs")
            .and_then(serde_json::Value::as_object)
        {
            let refusals: Vec<String> = ["thinking", "preserve_thinking"]
                .into_iter()
                .filter(|key| object.contains_key(*key))
                .map(|key| format!("unsupported DeepSeek prompt option: {key}"))
                .collect();
            if !refusals.is_empty() {
                return refusals;
            }
        }
    }
    reasoning_controls(req).err().into_iter().collect()
}

/// The integer budget is the DeepSeek recipe's spelling; the legacy templates
/// map named levels only. Refuse it by name on those frontends before the
/// render gate, rather than letting the legacy mapper reject it after
/// admission.
pub(crate) fn reasoning_budget_refusal(
    req: &serde_json::Value,
    dsml: bool,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    if dsml {
        return None;
    }
    let controls = reasoning_controls(req).ok()?;
    if !controls.effort_is_integer {
        return None;
    }
    let effort = controls.effort?;
    Some(crate::grammar_serve::GrammarRefusal::invalid(format!(
        "reasoning_effort {effort:?} is the DeepSeek recipe's integer budget; this package's \
         chat template takes {}",
        REASONING_EFFORT_NAMES.join(", ")
    )))
}

/// The legacy templates' effort mapping. Their Jinja source accepts only
/// xhigh/low; `medium` deliberately renders no preamble. The OpenAI aliases
/// are normalized here so `high`, `max` and `minimal` do not become a 400 on
/// a package whose template has the switch.
pub(crate) fn legacy_effort_level(effort: &str) -> Result<Option<&'static str>, String> {
    match effort {
        "none" | "off" => Ok(None),
        "minimal" | "low" => Ok(Some("low")),
        "medium" => Ok(Some("medium")),
        "high" | "xhigh" | "max" | "ultra" => Ok(Some("xhigh")),
        other => Err(format!(
            "reasoning_effort {other:?} is not supported; use {}",
            REASONING_EFFORT_NAMES.join(", ")
        )),
    }
}

/// Apply request-level thinking controls to the render options.
///
/// `reasoning_effort` is DeepSeek-recipe material: the DSML frontend forwards
/// its aliases and integer budgets. The other families previously ignored the
/// control; they now map it onto their template's thinking switch and the
/// xhigh/low preamble, so a coding agent's non-neutral control is never
/// silently dropped.
pub(crate) fn apply_reasoning_controls(
    opts: &mut ember_core::RenderOptions,
    req: &serde_json::Value,
    dsml: bool,
) -> Result<()> {
    if dsml {
        // The official DSV41 encoder's option list carries `thinking_mode`,
        // `enable_thinking`, `reasoning_effort`, `add_generation_prompt`,
        // `continue_final_message`, `drop_thinking`, tools/format controls and
        // the token globals. Every
        // other key that reaches it is refused by name, including a null
        // value: its null filter applies only to the options it recognises, and
        // `thinking`/`preserve_thinking` are not among them.
        if let Some(object) = req
            .get("chat_template_kwargs")
            .and_then(serde_json::Value::as_object)
        {
            for key in ["thinking", "preserve_thinking"] {
                if object.contains_key(key) {
                    anyhow::bail!("unsupported DeepSeek prompt option: {key}");
                }
            }
        }
    }
    let controls = reasoning_controls(req).map_err(|message| anyhow::anyhow!(message))?;
    if let Some(effort) = &controls.effort {
        if dsml {
            // The official DSML encoder accepts exactly low/high/xhigh/max or
            // an integer score 1..=100;
            // `medium`, `minimal`, `ultra`, `none` and a quoted integer are
            // refusals, not aliases.
            let valid = if controls.effort_is_integer {
                effort
                    .parse::<u32>()
                    .is_ok_and(|score| (1..=100).contains(&score))
            } else {
                matches!(effort.as_str(), "low" | "high" | "xhigh" | "max")
            };
            if !valid {
                anyhow::bail!(
                    "reasoning_effort must be an integer from 1 through 100 or low, high, \
                     xhigh, or max"
                );
            }
            opts.reasoning_effort = Some(effort.clone());
            // Any declared effort enables thinking unless the request also
            // made an explicit thinking choice.
            if controls.enable_thinking.is_none() {
                opts.enable_thinking = Some(true);
            }
        } else if let Some(level) =
            legacy_effort_level(effort).map_err(|message| anyhow::anyhow!(message))?
        {
            opts.reasoning_effort = Some(level.to_string());
            if controls.enable_thinking.is_none() {
                opts.enable_thinking = Some(true);
            }
        } else if controls.enable_thinking.is_none() {
            opts.enable_thinking = Some(false);
        }
    }
    if let Some(enabled) = controls.enable_thinking {
        opts.enable_thinking = Some(enabled);
    }
    if let Some(preserve) = controls.preserve_thinking {
        opts.preserve_thinking = Some(preserve);
    }
    Ok(())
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
/// The cache key owns the declarations. Rendering borrows the same tree
/// that admission can later move into the prefix cache.
struct NativeRenderPlan {
    key: crate::prompt_token_cache::RenderKey,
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
fn prepare_native_render(
    chat: &crate::chat_frontend::ChatFrontend,
    plan: Option<&crate::grammar_serve::ToolPlan>,
    req: &serde_json::Value,
    opts: &mut ember_core::RenderOptions,
) -> NativeRenderPlan {
    let dsml = chat.is_dsml();
    let declarations = plan.map_or_else(Vec::new, |plan| plan.declarations_json(dsml));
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
/// controls. This is the same function the conformance harness uses, so it
/// does not reimplement the renderer path.
///
/// Production `chat_input` calls [`prepare_native_render`] itself because it
/// also keys the rendered prefix for the admission render cache.
#[cfg(test)]
pub(crate) fn render_native_prompt(
    chat: &crate::chat_frontend::ChatFrontend,
    messages: &[ember_core::Message],
    plan: Option<&crate::grammar_serve::ToolPlan>,
    req: &serde_json::Value,
    opts: &mut ember_core::RenderOptions,
) -> Result<ember_core::dsml::RenderedPrompt, crate::grammar_serve::GrammarRefusal> {
    let prepared = prepare_native_render(chat, plan, req, opts);
    chat.render_prompt(messages, plan.map(|_| prepared.key.tools.as_slice()), opts)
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
    // The handler may receive `/v1/chat/completions?trace=1` or an alias
    // spelling (`/chat/completions`); neither the query nor the spelling is
    // part of any route decision. Normalize once here, not per caller, so
    // structured output, logprobs, tools and conversation checks see the
    // canonical path on the single path and on both batch seams alike.
    let path = canonical_route(path.split('?').next().unwrap_or(path));
    let logprobs = chat_input_logprobs_with_claim(
        path,
        req,
        serving.contract,
        serving.logprob_geometry.as_ref(),
        serving.logprob_surface_error.as_ref(),
        &serving.prompt_logprob_surface,
    )?;
    let grammar_schema =
        crate::grammar_serve::response_format_schema(req).map_err(anyhow::Error::new)?;
    // The official string-stop rules are validated before rendering or GPU
    // work. Shape errors are already
    // refused by `request_control_errors_with`; grammar-constrained answers
    // cannot be cut by a client stop.
    validate_stop_surface(req, grammar_schema.is_some())?;
    // Structural tool validation precedes every capability check: a malformed
    // `tools` body names its offender even on a package that cannot serve tools.
    let tool_plan = crate::grammar_serve::tool_plan(req).map_err(anyhow::Error::new)?;
    crate::grammar_serve::validate_tool_history(req).map_err(anyhow::Error::new)?;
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
    let native_request = tool_plan
        .as_ref()
        .filter(|plan| plan.constraining())
        .and_then(|plan| serving.chat.native_format().map(|format| (plan, format)));
    let legacy_tool = tool_plan
        .as_ref()
        .filter(|plan| plan.constraining())
        .filter(|_| native_request.is_none());
    let tool_constrained = legacy_tool.is_some();
    // The pre-registered X6 row requires `tools: []` to be a typed request
    // error on a package that can serve tools; a neutral empty declaration is
    // otherwise indistinguishable from "no tools" to a client that meant to
    // offer a menu. Packages with no tool surface keep their capability refusal.
    if let Err(refusal) = native_empty_tools_refusal(
        tool_plan.as_ref(),
        serving.chat.native_format().is_some() && serving.chat.refusal().is_none(),
    ) {
        return Err(anyhow::Error::new(refusal));
    }
    let constrained = grammar_schema.is_some() || legacy_tool.is_some();
    if let Some(reason) = structured_stop_refusal(constrained, &stop_strings(req)) {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(reason),
        ));
    }
    if let Some((plan, _)) = &native_request {
        if !serving.contract {
            return Err(anyhow::Error::new(
                crate::grammar_serve::GrammarRefusal::invalid(
                    "native tool calls require --contract serving; template replay has no \
                     parser lane",
                ),
            ));
        }
        if let Some(refusal) = serving.chat.refusal() {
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
        if serving.render.style.format != ember_core::chat::ChatFormat::ImStart {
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
    if !serving.chat.is_native() {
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
    let grammar = match schema {
        Some(schema) => {
            if let Some(refusal) = grammar_request_refusal(
                serving.contract,
                serving.grammar.is_some(),
                serving.speculation(serving.mtp),
            ) {
                return Err(anyhow::Error::new(refusal));
            }
            let boot = serving.grammar.as_ref().expect("checked above");
            Some(
                crate::grammar_serve::GrammarLane::new(&boot.engine, schema)
                    .map_err(anyhow::Error::new)?,
            )
        }
        None => None,
    };
    let controls = request_control_errors_for(
        req,
        serving.allow_ignore_eos,
        serving.allow_test_requests,
        serving.chat.is_dsml(),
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
    // The control pass above already refused a malformed or gated object, so
    // this parse only resolves the switches the boot allows.
    let test = TestControls::parse(req, serving.allow_test_requests)
        .map_err(|message| {
            anyhow::Error::new(crate::grammar_serve::GrammarRefusal::invalid(message))
        })?
        // The boot self-test's requests are internal traffic. The gate admits
        // nothing else during its window, so this makes every admitted
        // request take the cacheless single path exactly as
        // `ember_test {session_cache: false}` does.
        .self_test_window(crate::serve::self_test::window_active(
            serving.self_test.as_deref(),
        ));
    // The cache bypass and the dense arm are single-path contract features.
    // A template-replay boot has a different ladder and its own legacy prefix
    // cache, so accepting the fields there would silently ignore them. The
    // self-test is not a client control: it runs on every boot and must not
    // be refused by a template-replay package.
    if test.needs_single_path() && !serving.contract && !test.is_self_test() {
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
    if let Some(refusal) = reasoning_budget_refusal(req, serving.chat.is_dsml()) {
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
    require_completion_prompt(req, path)?;
    // A raw-token prompt: `prompt: [id, id, ...]`, or the batched
    // `[[id, ...]]` shape OpenAI clients send. This is the only way to ask for
    // the exact ids a capture staged - re-encoding text cannot reproduce them
    // (a template adds tokens, and a tokenizer may merge differently), which is
    // what a parity comparison against the publisher's own frame needs.
    let prompt_vocab = match serving.contracts.model.vocabulary {
        0 => tokenizer.id_bound(),
        n => usize::try_from(n).unwrap_or(usize::MAX),
    };
    // The official stop contract is checked before tokenization/admission:
    // four nonempty strings totaling 4096 bytes, sixteen nonempty token
    // sequences of 64 in-vocabulary ids, and no mixing
    //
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
    reject_empty_conversation(req, path, prompt_ids.is_some())?;
    // The prompt: a raw `prompt` string, or the last user message.
    let prompt = req
        .get("prompt")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            req.get("messages")
                .and_then(|m| m.as_array())
                .and_then(|a| {
                    a.iter().rev().find_map(|m| {
                        (m.get("role").and_then(|r| r.as_str()) == Some("user"))
                            .then(|| {
                                m.get("content")
                                    .and_then(|c| c.as_str())
                                    .map(|s| s.to_string())
                            })
                            .flatten()
                    })
                })
        })
        .unwrap_or_default();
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
    let policy = serving.model_defaults.policy(&serving.defaults);
    let mut sampling = policy
        .resolve(&sampling_request)
        // Preserve the resolver's named refusal (the declared temperature
        // window) instead of letting `safe_request_message` replace it.
        .map_err(|message| anyhow::Error::new(crate::serve::SamplingRefusal::new(message)))?
        .sampling;
    if serving.greedy || test.forces_greedy() {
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
    crate::modality::admit_request(
        req,
        serving.contract,
        serving.contracts.model.audio.is_some(),
    )?;
    // An image is preprocessed first: its patch count decides how many
    // image tokens the prompt carries and which vision bucket runs.
    let mut images: Vec<ember_core::VisionInputs> = Vec::new();
    let image_limit = raw_image_limit(
        crate::contract_stage::vision_graph(&serving.contracts, 0).is_some(),
        serving.contracts.model.vision.max_images,
    );
    let request_images = request_images(
        req,
        serving.contract,
        image_limit,
        prompt_ids.is_some(),
        path,
    )?;
    if !request_images.is_empty() && !serving.chat.supports_images() {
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
            let contracts = &serving.contracts;
            let image_geometry = serving.image_geometry;
            let image_bounds = serving.image_bounds;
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
                        &serving.contracts,
                        pixels,
                        *w,
                        *h,
                        serving.image_geometry,
                        serving.image_bounds,
                    )?;
                    Ok((*w, *h, v))
                })
                .collect::<Result<Vec<_>>>()?
        }
    } else {
        let mut out = Vec::with_capacity(request_images.len());
        for (w, h, pixels) in &request_images {
            let v = crate::contract_stage::preprocess_image(
                &serving.contracts,
                pixels,
                *w,
                *h,
                serving.image_geometry,
                serving.image_bounds,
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
    if native_request.is_some() && !images.is_empty() {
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
    let reasoning_expected = reasoning_preamble_expected(
        &serving.chat,
        prompt_ids.is_some() || matches!(path, "/v1/completions" | "/api/generate"),
        tool_constrained,
        native_request.is_some(),
        req,
        serving.render.enable_thinking,
    )?;
    let audio = request_audio_with_floor(
        req,
        serving.contracts.model.audio.as_ref(),
        serving.audio_silence_rms,
    )?;
    if native_request.is_some() && audio.is_some() {
        return Err(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::invalid(
                "native tool calls are not supported with audio input; the audio lane is not a \
                 tool-parser lane",
            ),
        ));
    }
    if audio.is_some() && !serving.contract {
        anyhow::bail!("audio input requires --contract serving");
    }
    if audio_requires_template_chat(audio.is_some(), prompt_ids.is_some(), path) {
        anyhow::bail!(
            "audio input requires template-rendered chat; raw prompt ids and /v1/completions are refused"
        );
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
    let mut shared_first_turn = false;
    // The render's `continues_marker` evidence for `--exact-continue`; a
    // literal prompt renders nothing and keeps `false`.
    let mut continues_marker = false;
    // How the rendered prompt framed the tool choice; the native parser must
    // agree with it. A literal prompt renders nothing.
    let mut frame = ChoiceFrame::Open;
    let mut ids = if let Some(raw) = prompt_ids {
        raw
    } else if matches!(path, "/v1/completions" | "/api/generate") {
        literal_completion_prompt(tokenizer, &serving.contracts.frontend, &prompt)?
    } else {
        let mut opts = serving.render.clone();
        let dsml = serving.chat.is_dsml();
        apply_reasoning_controls(&mut opts, req, dsml)?;
        if tool_constrained || (native_request.is_some() && !dsml) {
            // The legacy JSON grammar cannot carry a reasoning preamble, and a
            // non-DSML native family keeps its historical non-reasoning tool
            // turn. Only the DSML prompt follows the request control.
            opts.enable_thinking = Some(false);
        }
        // The whole conversation, not just the last turn: a server that
        // drops history answers as if the earlier turns never happened.
        let mut messages = if dsml {
            request_messages_for_dsml(req, &prompt, audio.as_ref().map(|a| a.message), true)?
        } else {
            request_messages_with_audio(req, &prompt, audio.as_ref().map(|a| a.message), dsml)?
        };
        // `--reply-continue`: a replayed tool-call reply renders as the model
        // emitted it, so the decode-end reply row's tokens prefix this prompt
        //. Applied before the render cache so
        // every turn of a conversation renders the same history the same way.
        if dsml && serving.reply_continue_allowed() {
            crate::serve::reply_continue::normalise_replayed_replies(&mut messages);
        }
        if !serving.chat.is_native() {
            merge_legacy_system_turns(&mut messages);
        }
        if let Some(plan) = legacy_tool {
            let preamble = crate::grammar_serve::tool_preamble(plan);
            crate::grammar_serve::apply_tool_preamble(&mut messages, &preamble);
        }
        if let Some((plan, _)) = &native_request {
            apply_native_parallel_policy(&mut messages, plan);
        }
        // A native family's own template renders the tool declarations. The
        // legacy renderer has no tool block and gets only its server preamble.
        let native_plan = native_request.as_ref().map(|(plan, _)| *plan);
        // A first turn has no assistant message to continue. Later turns keep
        // the header boundary: their generated tail is not a prefix of the next
        // prompt, and the per-turn checkpoint is what the session grows. The
        // shared head is the agent harness's two-or-more system preamble; a
        // one-system chat keeps the whole-prompt boundary.
        shared_first_turn = !messages.iter().any(|message| message.role == "assistant")
            && messages
                .iter()
                .take_while(|message| message.role == "system")
                .count()
                >= 2;
        let prepared = prepare_native_render(&serving.chat, native_plan, req, &mut opts);
        frame = prepared.frame;
        // Only the DSML identity path can continue a cached render: a media
        // request shifts the control ranges after the render, and a legacy
        // tool grammar rewrites the conversation with a preamble. A native
        // DSML tool request is eligible: its parallel policy is already in
        // the converted messages, and its grammar lane parses the output, not
        // this prompt.
        let render_cache = dsml
            && legacy_tool.is_none()
            && images.is_empty()
            && audio.is_none()
            && ember_core::dsml::serving_text_only(&messages);
        let hit = if render_cache {
            serving
                .prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .render_prefix(&messages, &prepared.key)
        } else {
            None
        };
        let continued = hit.as_ref().and_then(|hit| {
            serving
                .chat
                .render_prompt_continuing(
                    &messages[hit.covered..],
                    hit.start,
                    &opts,
                    &hit.prefix,
                    Some(hit.last_role.as_str()),
                    !prepared.key.tools.is_empty(),
                )
                .ok()
        });
        let rendered_prompt = match continued {
            Some(rendered) => {
                if let Some(hit) = &hit {
                    serving
                        .prompt_tokens
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .note_render_use(hit.prefix.text.len());
                }
                rendered
            }
            None => serving.chat.render_prompt(
                &messages,
                native_plan.map(|_| prepared.key.tools.as_slice()),
                &opts,
            )?,
        };
        if render_cache {
            // The continuation index is the converted list's length plus the
            // one system turn `Case::from_serving` inserts when tools or a
            // response format need a system message and the request has none.
            // A transformed render may merge adjacent user turns, so this is
            // not the merged case's count; the suffix render only needs the
            // index to be greater than zero.
            let inserted = (prepared.key.response_format.is_some()
                || !prepared.key.tools.is_empty())
                && messages
                    .first()
                    .is_none_or(|message| message.role != "system");
            let start = messages.len() + usize::from(inserted);
            let last_role = messages.last().map(|message| message.role.clone());
            serving
                .prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .store_render(messages, prepared.key, start, last_role, &rendered_prompt);
        }
        let ember_core::dsml::RenderedPrompt {
            text,
            special_ranges: ranges,
            replay_end,
            leading_system_end,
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
            ember_core::chat::insert_audio(&mut rendered, opts.style.format, a.inputs.num_tokens)?;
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
                .contracts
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
            tokenizer.encode(&rendered)?
        } else {
            match replay_end {
                // The byte offset is only meaningful while the ranges are the
                // renderer's own: an image or audio block shifts them
                // (`replace_image_placeholder_shifted`), and media requests take
                // no session entry anyway.
                Some(at) if images.is_empty() && audio.is_none() => {
                    // Reuse the ids of the segments an earlier render already
                    // encoded: the next turn of a conversation re-sends a
                    // byte-identical prefix, and a full BPE pass over it is
                    // 40-75 % of a quiet cache hit's TTFT.
                    let (encoded, tokens, leading) = serving
                        .prompt_tokens
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .encode_with_leading(
                            tokenizer,
                            rendered,
                            special_ranges,
                            at,
                            leading_system_end,
                        )?;
                    replay_tokens = Some(tokens);
                    leading_system_tokens = leading;
                    encoded
                }
                _ => {
                    tokenizer.encode_prompt_with_declared(&rendered, &special_ranges, &declared)?
                }
            }
        }
    };
    ids = expand_request_image_spans(ids, &images, serving)?;
    validate_prompt_ids(
        &ids,
        prepared_prompt_vocabulary(serving, &images, prompt_vocab),
    )?;
    refuse_rejected_prompt_tokens(&ids, &serving.contracts.model.frontend.rejected_tokens)?;
    // A chat format with a bare image token (Mistral's `[IMG]`) can render two
    // blocks as one undelimited run; the layout would then give both to image 0
    // while the towers publish at two offsets. Require one run per image, in
    // request order, and the run length the processor declared.
    let image_token = crate::contract_stage::image_token(&serving.contracts);
    ember_core::stage::validate_image_runs(&ids, &images, image_token)?;
    if let Some(a) = &audio {
        crate::contract_stage::validate_audio_request(
            &serving.contracts,
            serving.load_plan(),
            &ids,
            &a.inputs,
        )?;
    } else if let Some(capacity) = &serving.contracts.model.audio {
        if ids.contains(&capacity.audio_token) {
            anyhow::bail!("an audio token span requires an input_audio upload");
        }
    }
    // The renderer's order is the contract's order: every image run first, in
    // request order, then the audio run. Refuse a prompt that disagrees, and
    // log the spans so a receipt proves ownership rather than only an answer.
    let audio_token = serving
        .contracts
        .model
        .audio
        .as_ref()
        .map_or(0, |a| a.audio_token);
    let media = crate::modality::span_breakdown(
        &ids,
        &images,
        audio.as_ref().map(|a| &a.inputs),
        image_token,
        audio_token,
    )?;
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
        serving.defaults.max_new_tokens,
        serving.context_limit_tokens(),
        serving.request_window_tokens(),
        ids.len(),
        serving.contract,
    )?;
    // The one boundary a growable session may store or extend to. A prompt with
    // no rendered assistant header (a literal completion, or a frontend that
    // publishes no control-token ranges) falls back to its whole length: every
    // prompt token is a token prefix, so a render that does not reproduce one
    // is a miss, never a wrong restore.
    let session_boundary = session_prompt_span(
        ids.len(),
        serving.page_tokens,
        replay_tokens.unwrap_or(ids.len()),
    );
    // A new conversation's own first checkpoint sits past its task text, so no
    // other session can share it even when the harness preamble is identical.
    // Store the preamble's last whole page instead when this is a first turn
    // and that shared head is larger than the private tail it replaces.
    let shared_boundary = leading_system_tokens
        .map(|tokens| session_prompt_span(ids.len(), serving.page_tokens, tokens))
        .filter(|boundary| *boundary > 0);
    let (session_boundary, shared_head) =
        match shared_head_choice(shared_boundary, session_boundary, shared_first_turn) {
            Some(shared) => (shared, true),
            None => (session_boundary, false),
        };
    Ok(ChatInput {
        ids,
        budget,
        eos,
        token_stops,
        sampling,
        logprobs,
        grammar,
        tool: tool_constrained,
        native: native_request
            .as_ref()
            .map(|(plan, format)| native_parser_config(plan, format.clone(), frame)),
        reasoning_expected,
        session_boundary,
        exact_end_ok: continues_marker && serving.continue_allowed(),
        shared_head,
        images,
        audio: audio.map(|a| a.inputs),
        media,
        streaming: req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
        include_usage: request_include_usage(req),
        continuous_usage_stats: request_continuous_usage(req),
        test,
    })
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
    use super::shared_head_choice;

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
}
