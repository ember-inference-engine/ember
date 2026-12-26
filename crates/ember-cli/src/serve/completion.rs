//! The `/v1/completions` plan, reply and group driver; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// One prompt in a `/v1/completions` batch: the canonical body the shared
/// literal-prompt pipeline consumes and the text `echo` reproduces.
#[derive(Debug, Clone)]
pub(crate) struct CompletionPromptPlan {
    pub(crate) body: serde_json::Value,
    pub(crate) prompt_text: String,
}

/// Diagnostic teacher-forcing plan for one `/v1/completions` request. The
/// token ids are the next decode inputs, in order; `logprobs` is the internal
/// package request that makes the same launch write its top-k row.
#[derive(Debug)]
pub(crate) struct ForcedPlan {
    pub(crate) tokens: Vec<u32>,
    pub(crate) logprobs: ChatLogprobRequest,
}

/// One forced decode step: the input the launch consumed and the emitted
/// top-k row. `token` is the model's own chosen id at that position; the next
/// step ignores it and consumes the next forced input.
#[derive(Debug, Clone)]
pub(crate) struct ForcedStep {
    pub(crate) step: usize,
    pub(crate) input_token: u32,
    pub(crate) token: TokenLogprob,
}

/// A validated `/v1/completions` request plus the canonical body the shared
/// chat/template pipeline consumes.
#[derive(Debug)]
pub(crate) struct CompletionPlan {
    pub(crate) id: String,
    pub(crate) created: u64,
    /// The front-assigned identity those fields came from; completion lanes
    /// reuse it so every lane of one request shares the same ids.
    pub(crate) stamp: RequestStamp,
    pub(crate) request: protocols::CompletionRequest,
    /// The validated generation-logprob plan for the single-choice path.
    /// `None` means the request did not ask (or this route cannot serve the
    /// combination, which is refused before this value is built).
    pub(crate) logprobs: Option<ChatLogprobRequest>,
    /// Diagnostic forced decode, set by the serving layer after validation.
    pub(crate) forced: Option<ForcedPlan>,
    /// One canonical body/echo text per prompt, in request order. A single
    /// prompt is the first entry; `body`/`prompt_text` keep the old single-path
    /// call sites unchanged.
    pub(crate) prompts: Vec<CompletionPromptPlan>,
    /// Whether the request opted into per-request server-side `timings`.
    pub(crate) include_timings: bool,
    pub(crate) body: serde_json::Value,
    pub(crate) prompt_text: String,
}

/// The most independent choices one completions request may ask for, across
/// every prompt and every `n`. This is an admission bound, not a model fact:
/// the engine runs them in waves of `--max-batch` lanes, and an unbounded
/// fan-out would turn one request into an arbitrary amount of work. `n` is
/// separately capped at 128, so a single prompt keeps its documented limit.
pub(crate) const MAX_COMPLETION_CHOICES: usize = 128;

impl CompletionPlan {
    pub(crate) fn zero_budget(&self) -> bool {
        self.request.max_tokens == Some(0)
    }

    /// Number of `(prompt, choice)` rows this request asks for.
    pub(crate) fn choices(&self) -> usize {
        self.prompts.len().saturating_mul(self.request.n)
    }

    /// Generation that must run on independent lanes. A one-prompt, `n == 1`
    /// request keeps the single staging path and its old response shape.
    pub(crate) fn multi_choice_generation(&self) -> bool {
        !self.zero_budget() && self.choices() > 1
    }
}

/// Validate the diagnostic `forced_tokens` field against the live package.
///
/// The field is parsed unconditionally so a request that names it without the
/// server switch gets the switch's typed 400 rather than a silently ignored
/// control. All checks happen before admission; `None` means the request did
/// not ask for forced decode.
pub(crate) fn forced_decode_plan(
    plan: &CompletionPlan,
    enabled: bool,
    speculation: Speculation,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
    vocabulary: impl FnOnce() -> anyhow::Result<u32>,
) -> Result<Option<ForcedPlan>, ProtocolError> {
    let tokens = &plan.request.forced_tokens;
    if tokens.is_empty() {
        return Ok(None);
    }
    if !enabled {
        return Err(ProtocolError::bad_request(
            "forced_tokens requires the server to be started with \
             --diagnostic-forced-decode",
        ));
    }
    match speculation {
        Speculation::Off => {}
        Speculation::On => {
            return Err(ProtocolError::bad_request(
                "forced_tokens is not supported with the speculative serving path",
            ));
        }
        Speculation::Only => {
            return Err(ProtocolError::bad_request(
                "forced_tokens is not supported with the speculative boot, and this package \
                 has no dense decode graphs to serve it (it was exported for speculative \
                 decoding only)",
            ));
        }
    }
    if plan.request.stream {
        return Err(ProtocolError::bad_request(
            "forced_tokens requires stream=false",
        ));
    }
    if plan.request.n != 1 || plan.prompts.len() != 1 {
        return Err(ProtocolError::bad_request(
            "forced_tokens is served on the single-choice path; send one prompt with n=1",
        ));
    }
    if plan.request.echo {
        return Err(ProtocolError::bad_request(
            "forced_tokens does not echo a prompt; send echo=false",
        ));
    }
    if plan.request.ignore_eos || plan.request.min_tokens > 0 {
        return Err(ProtocolError::bad_request(
            "forced_tokens cannot combine with EOS suppression controls",
        ));
    }
    if plan.logprobs.is_some()
        || plan.request.return_tokens_as_token_ids
        || !plan.request.logprob_token_ids.is_empty()
    {
        return Err(ProtocolError::bad_request(
            "forced_tokens returns its own per-step top-k; omit logprobs, \
             logprob_token_ids and return_tokens_as_token_ids",
        ));
    }
    let Some(max_tokens) = plan.request.max_tokens else {
        return Err(ProtocolError::bad_request(
            "forced_tokens requires an explicit max_tokens",
        ));
    };
    let forced = tokens.len();
    if forced > 256 {
        return Err(ProtocolError::bad_request(
            "forced_tokens accepts at most 256 elements",
        ));
    }
    if u64::try_from(forced).unwrap_or(u64::MAX).saturating_add(1) > max_tokens {
        return Err(ProtocolError::bad_request(format!(
            "forced_tokens has {forced} entries but max_tokens {max_tokens} allows \
             {} decode launches",
            max_tokens.saturating_sub(1)
        )));
    }
    let vocabulary = vocabulary().map_err(|error| ProtocolError {
        status: 500,
        message: format!("{error:#}"),
        code: Some("internal_error"),
    })?;
    if let Some(id) = tokens.iter().find(|id| **id >= vocabulary) {
        return Err(ProtocolError::bad_request(format!(
            "forced token {id} is outside the package vocabulary {vocabulary}"
        )));
    }
    if let Some(surface) = surface {
        return Err(ProtocolError {
            status: 400,
            message: surface.detail.clone(),
            code: Some(surface.code),
        });
    }
    let geometry = geometry.ok_or_else(|| {
        ProtocolError::bad_request_code(
            "logprobs_unavailable",
            "forced_tokens needs the package's generation-logprob producer; this package \
             does not declare one",
        )
    })?;
    if geometry.top_k == 0 {
        return Err(ProtocolError::bad_request_code(
            "logprobs_unavailable",
            "forced_tokens needs a nonzero generation-logprob top-k",
        ));
    }
    Ok(Some(ForcedPlan {
        tokens: tokens.clone(),
        logprobs: ChatLogprobRequest {
            plan: ember_core::logprobs::LogprobPlan {
                top: geometry.top_k,
                selection: false,
            },
            tokens_as_token_ids: true,
            logprob_token_ids: Vec::new(),
        },
    }))
}

/// Validate a completions request before any staging. Prompt arrays and `n > 1`
/// are admitted; the engine runs each `(prompt, choice)` on its own lane. The
/// only fan-out refusals are the documented bounds: `n` at most 128 and a
/// prompt-count-times-`n` total at most [`MAX_COMPLETION_CHOICES`].
#[cfg(test)]
pub(crate) fn completion_plan(
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
) -> Result<CompletionPlan, ProtocolError> {
    // Pure unit seam: the historical route refused every logprob control here.
    // The live handler calls `completion_plan_with`, which validates against the
    // package capability instead.
    completion_plan_with(tokenizer, body, false, true, None, None)
}

#[cfg(test)]
pub(crate) fn completion_plan_with(
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    allow_logprobs: bool,
    contract: bool,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
) -> Result<CompletionPlan, ProtocolError> {
    completion_plan_with_eos_gate(
        tokenizer,
        body,
        allow_logprobs,
        contract,
        geometry,
        surface,
        false,
    )
}

/// [`completion_plan_with`] with the server's EOS-suppression gate. The plain
/// entry point above keeps the default-deny behaviour every existing unit test
/// pins; the live handler calls `completion_plan_with_eos_gate_stamped` with
/// `serving.allow_ignore_eos` and the request's stamp.
#[cfg(test)]
pub(crate) fn completion_plan_with_eos_gate(
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    allow_logprobs: bool,
    contract: bool,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
    allow_ignore_eos: bool,
) -> Result<CompletionPlan, ProtocolError> {
    completion_plan_with_eos_gate_stamped(
        tokenizer,
        body,
        allow_logprobs,
        contract,
        geometry,
        surface,
        allow_ignore_eos,
        &RequestStamp::now(),
    )
}

/// The live `/v1/completions` plan, minted from the front's request identity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_plan_with_eos_gate_stamped(
    tokenizer: &ember_core::Tokenizer,
    body: &serde_json::Value,
    allow_logprobs: bool,
    contract: bool,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
    allow_ignore_eos: bool,
    stamp: &RequestStamp,
) -> Result<CompletionPlan, ProtocolError> {
    let request = protocols::parse_completions(body)?;
    if request.ignore_eos && !allow_ignore_eos {
        return Err(ProtocolError::bad_request(
            "ignore_eos is not supported: the package's stop ids are honoured",
        ));
    }
    if request.min_tokens > 0 && !allow_ignore_eos {
        return Err(ProtocolError::bad_request(
            "min_tokens is not supported: EOS suppression is only enabled by --allow-ignore-eos",
        ));
    }
    if request.n > 128 {
        return Err(ProtocolError::bad_request("n must be at most 128"));
    }
    // The official string-stop rules (`helios/src/server/stops.rs:63-90`).
    // The control lists below refuse token stops and every other control the
    // route cannot apply; the string rules are validated here, before any
    // prompt work.
    if let Err(error) = validate_stop_surface(body, false) {
        return Err(ProtocolError::bad_request(error.to_string()));
    }
    let choices = request.prompts.len().saturating_mul(request.n);
    if choices > MAX_COMPLETION_CHOICES {
        return Err(ProtocolError::bad_request(format!(
            "prompt batch times n requests {choices} independent choices; the limit is \
             {MAX_COMPLETION_CHOICES}"
        )));
    }
    let has_logprob_control = request.logprobs.is_some()
        || request.prompt_logprobs.is_some()
        || !request.logprob_token_ids.is_empty()
        || request.return_tokens_as_token_ids;
    if !allow_logprobs && has_logprob_control {
        return Err(ProtocolError::bad_request(
            "generation logprobs are not served by this runtime (T10-LOGP)",
        ));
    }
    // Echo and generation logprobs cannot share one response: the legacy
    // `text_offset` arrays count generated bytes from zero while `echo`
    // prepends the prompt. Refuse every combination before generation, for
    // buffered and SSE alike. An explicit `prompt_logprobs:false` is preserved
    // in `prompt_logprobs_present` and does not suppress this refusal.
    let asks_generation_logprobs = request.logprobs.is_some()
        || request.prompt_logprobs.is_some()
        || !request.logprob_token_ids.is_empty();
    if request.echo && asks_generation_logprobs {
        let explicit_false = request.prompt_logprobs_present && request.prompt_logprobs.is_none();
        let message = if explicit_false {
            "echo with generation logprobs is not available: prompt logprobs are unavailable, \
             prompt/generated text offsets must not be mixed, and an explicit \
             prompt_logprobs:false is not a bypass; send echo=false or omit logprobs"
        } else {
            "echo with generation logprobs is not available: prompt logprobs are unavailable \
             and prompt/generated text offsets must not be mixed; send echo=false or omit logprobs"
        };
        return Err(ProtocolError::bad_request_code(
            "prompt_logprobs_unavailable",
            message,
        ));
    }
    let logprobs = if allow_logprobs && has_logprob_control {
        // Route decisions precede the package capability parse, exactly as the
        // chat surface does. Both are pre-admission 400s.
        if !contract {
            return Err(ProtocolError::bad_request_code(
                "invalid_request",
                "generation logprobs require contract serving; restart ember serve with \
                 --contract",
            ));
        }
        // `/v1/completions` has one prompt x one choice on the single lane path.
        // Multi-choice groups and the zero-budget echo are separate engines
        // with no logprob readback; refuse them by name before admission.
        if choices > 1 {
            return Err(ProtocolError::bad_request_code(
                "invalid_request",
                "legacy logprobs are served on the single-choice path; send one prompt with n=1",
            ));
        }
        if request.max_tokens == Some(0) {
            return Err(ProtocolError::bad_request_code(
                "invalid_request",
                "logprobs require max_tokens > 0; the zero-budget path only echoes the prompt",
            ));
        }
        let mut controls = serde_json::json!({
            "logprobs": request.logprobs.is_some(),
            "return_tokens_as_token_ids": request.return_tokens_as_token_ids,
            "stream": request.stream,
        });
        if let Some(top) = request.logprobs {
            controls["top_logprobs"] = serde_json::json!(top);
        }
        if let Some(top) = request.prompt_logprobs {
            controls["prompt_logprobs"] = serde_json::json!(top);
        }
        if !request.logprob_token_ids.is_empty() {
            controls["logprob_token_ids"] = serde_json::json!(request.logprob_token_ids);
        }
        match crate::logprobs_serve::parse_chat_logprobs_with_surface(&controls, geometry, surface)
        {
            Ok(plan) => plan,
            Err(error) => {
                let status = error
                    .status()
                    .split_whitespace()
                    .next()
                    .and_then(|code| code.parse().ok())
                    .unwrap_or(400);
                let code = match error.status() {
                    crate::logprobs_serve::STATUS_BAD_REQUEST => match error.code() {
                        "invalid_request" => None,
                        code => Some(code),
                    },
                    _ => Some(error.code()),
                };
                return Err(ProtocolError {
                    status,
                    message: error.message().to_string(),
                    code,
                });
            }
        }
    } else {
        None
    };
    for key in ["image", "image_path", "images"] {
        if body.get(key).is_some_and(|value| !value.is_null()) {
            return Err(ProtocolError::bad_request(
                "image input is not supported on /v1/completions",
            ));
        }
    }
    // Every control this route cannot apply is named, not dropped.
    let present = |key: &str| body.get(key).is_some_and(|value| !value.is_null());
    for (key, why) in [
        (
            "return_token_ids",
            "token ids are not returned in the response",
        ),
        (
            "response_format",
            "structured output is served by the chat completions route (T10-STRUCT)",
        ),
        (
            "max_completion_tokens",
            "the completions route reads max_tokens; send that instead",
        ),
        (
            "thinking",
            "the completions route stages a literal prompt and cannot switch thinking",
        ),
        (
            "chat_template_kwargs",
            "the completions route does not render the chat template",
        ),
        (
            "prompt_cache_key",
            "prompt cache keys are not used by this runtime",
        ),
    ] {
        if present(key) {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not supported: {why}"
            )));
        }
    }
    let numeric = |key: &str| -> Result<Option<f64>, ProtocolError> {
        match body.get(key).filter(|value| !value.is_null()) {
            None => Ok(None),
            Some(value) => value
                .as_f64()
                .filter(|value| value.is_finite())
                .map(Some)
                .ok_or_else(|| {
                    ProtocolError::bad_request(format!("{key} must be a finite number"))
                }),
        }
    };
    let mut canonical =
        serde_json::json!({"prompt": serde_json::Value::Null, "stream": request.stream});
    for key in [
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_p",
    ] {
        if let Some(value) = numeric(key)? {
            canonical[key] = serde_json::json!(value);
        }
    }
    // The official `integer()` (`request.rs:553-565`) does not filter `null`:
    // a present `{"seed": null}` is a 400, not the package default.
    if let Some(seed) = body.get("seed") {
        let seed = seed
            .as_u64()
            .ok_or_else(|| ProtocolError::bad_request("seed must be a non-negative integer"))?;
        canonical["seed"] = serde_json::json!(seed);
    }
    if body.get("top_k").is_some_and(|value| !value.is_null()) {
        // The official runtime clamps an integer into the package's `top_k`
        // range; `-1` is the keep-all sentinel. The proxy for "is an integer"
        // here is serde's i64/u64, and leaving the value unclamped lets the one
        // resolver apply the package range.
        let top_k = body["top_k"].clone();
        if top_k.as_i64().is_none() && top_k.as_u64().is_none() {
            return Err(ProtocolError::bad_request("top_k must be an integer"));
        }
        canonical["top_k"] = top_k.clone();
    }
    if let Some(max_tokens) = request.max_tokens.filter(|limit| *limit > 0) {
        canonical["max_tokens"] = serde_json::json!(max_tokens);
    }
    if !request.stop.is_empty() {
        canonical["stop"] = serde_json::json!(request.stop);
    }
    // Token stops are request-owned controls on every generation route
    // (`helios/src/server/protocol/decode.rs:434-443`); carry them into the
    // canonical body so the chat admission validates and applies one policy.
    for key in ["stop_token_ids", "stop_token_sequences"] {
        if body.get(key).is_some_and(|value| !value.is_null()) {
            canonical[key] = body[key].clone();
        }
    }
    // The chat admission callback parses these; keeping them in the canonical
    // body is what makes the completions route share one stop policy with chat
    // (and lets the gate live in one place).
    if request.ignore_eos {
        canonical["ignore_eos"] = serde_json::json!(true);
    }
    if request.min_tokens > 0 {
        canonical["min_tokens"] = serde_json::json!(request.min_tokens);
    }
    if request.include_usage {
        canonical["stream_options"] = serde_json::json!({"include_usage": true});
    }
    // Validate `cache_salt` before carrying it into the canonical body so
    // malformed non-string values fail closed with the completions protocol
    // error envelope.
    if let Err(message) = parse_cache_salt_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_prefix_requirement_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = validate_timings_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    if let Err(message) = parse_priority_json(body) {
        return Err(ProtocolError::bad_request(message));
    }
    // The request-level test switches ride the canonical body so `chat_input`
    // is the one parser (and one boot gate) on this route too.
    TestControls::carry(body, &mut canonical);
    carry_cache_salt(body, &mut canonical);
    carry_prefix_requirement(body, &mut canonical);
    carry_include_timings(body, &mut canonical);
    carry_priority(body, &mut canonical);
    // Every prompt gets its own canonical body. The shared body is a template:
    // only `prompt` differs, so sampling, stop and stream controls are staged
    // identically on every choice.
    let mut prompts = Vec::with_capacity(request.prompts.len());
    for prompt in &request.prompts {
        let (value, prompt_text) = match prompt {
            protocols::CompletionPrompt::Text(text) => (serde_json::json!(text), text.clone()),
            protocols::CompletionPrompt::Tokens(ids) => (
                serde_json::json!(ids),
                tokenizer.decode_visible(ids).map_err(|error| {
                    ProtocolError::bad_request(format!(
                        "prompt token IDs cannot be decoded: {error}"
                    ))
                })?,
            ),
        };
        let mut prompt_body = canonical.clone();
        prompt_body["prompt"] = value;
        prompts.push(CompletionPromptPlan {
            body: prompt_body,
            prompt_text,
        });
    }
    let body = prompts[0].body.clone();
    let prompt_text = prompts[0].prompt_text.clone();
    let (id, created) = stamp.request_id("cmpl");
    let include_timings = request_include_timings(&body);
    Ok(CompletionPlan {
        id,
        created,
        stamp: stamp.clone(),
        request,
        logprobs,
        forced: None,
        prompts,
        include_timings,
        body,
        prompt_text,
    })
}

/// Anthropic's reply needs the selected stop string, not only the cut point.
pub(crate) fn cut_at_stop_string<'a>(
    stops: &'a [String],
    text: &'a str,
) -> Option<(usize, &'a str)> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop).map(|at| (at, stop.as_str())))
        .min_by_key(|(at, _)| *at)
}

/// Buffered `text_completion` reply. The prompt is echoed only when asked; the
/// answer is cut at the first stop string the same way the stream is.
///
/// `generated` is every token the request sampled, including a terminal stop
/// id the visible answer omits. `usage.completion_tokens` counts generated
/// tokens, matching the reference contract; `out.len()` would under-count every
/// answer that ended on the package's stop id.
#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_reply(
    plan: &CompletionPlan,
    model: &str,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    generated: usize,
) -> Result<serde_json::Value> {
    completion_reply_with_logprobs(
        plan,
        model,
        tokenizer,
        ids,
        out,
        resume,
        stopped_by_id,
        generated,
        &[],
        &[],
    )
}

/// Wire-path completion reply separating `choices[0].logprobs` JSON bytes from
/// the `serde_json::Value` envelope so buffered `/v1/completions` replies avoid
/// building a `serde_json::Value` DOM for logprobs and streaming replies skip
/// discarded DOM/JSON serialization while keeping identical validation.
pub(crate) struct CompletionWireReply {
    pub(crate) body: serde_json::Value,
    pub(crate) deferred_logprobs_json: Option<Vec<u8>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompletionLogprobMode {
    Dom,
    DeferredWire,
    ValidateOnly,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_reply_with_logprobs(
    plan: &CompletionPlan,
    model: &str,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    generated: usize,
    logprob_entries: &[TokenLogprob],
    forced: &[ForcedStep],
) -> Result<serde_json::Value> {
    Ok(completion_reply_inner(
        plan,
        model,
        tokenizer,
        ids,
        out,
        resume,
        stopped_by_id,
        generated,
        logprob_entries,
        forced,
        CompletionLogprobMode::Dom,
    )?
    .body)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_reply_wire_with_logprobs(
    plan: &CompletionPlan,
    model: &str,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    generated: usize,
    logprob_entries: &[TokenLogprob],
    forced: &[ForcedStep],
    streaming: bool,
) -> Result<CompletionWireReply> {
    let mode = if streaming {
        CompletionLogprobMode::ValidateOnly
    } else {
        CompletionLogprobMode::DeferredWire
    };
    completion_reply_inner(
        plan,
        model,
        tokenizer,
        ids,
        out,
        resume,
        stopped_by_id,
        generated,
        logprob_entries,
        forced,
        mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn completion_reply_inner(
    plan: &CompletionPlan,
    model: &str,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    generated: usize,
    logprob_entries: &[TokenLogprob],
    forced: &[ForcedStep],
    logprob_mode: CompletionLogprobMode,
) -> Result<CompletionWireReply> {
    // The legacy completions surface returns the model's visible text as-is:
    // reasoning markers are not split out for this route, because it did not
    // render a chat turn in the first place. When logprobs are requested, a
    // single `IncrementalVisibleText` pass serves both the visible text and the
    // per-token `ends` boundary table so `out` is never decoded twice.
    let mut predecoded: Option<IncrementalVisibleText> = None;
    let visible = if plan.logprobs.is_some() {
        let mut decoded = IncrementalVisibleText::default();
        decoded.ingest(tokenizer, out, true)?;
        let text = decoded.text().to_owned();
        predecoded = Some(decoded);
        text
    } else {
        tokenizer.decode_visible(out)?
    };
    let (answer, stopped_by_string) = match cut_at_stop(&plan.request.stop, &visible) {
        Some(cut) => (cut.to_string(), true),
        None => (visible, false),
    };
    let answer_len = answer.len();
    let text = if plan.request.echo {
        format!("{}{answer}", plan.prompt_text)
    } else {
        answer
    };
    let finish = if stopped_by_id || stopped_by_string {
        "stop"
    } else {
        "length"
    };
    let mut deferred_logprobs_json = None;
    let logprobs = match plan.logprobs.as_ref() {
        None => serde_json::Value::Null,
        Some(request) => {
            // The completions route has no reasoning split; its answer starts at
            // byte 0 and ends where the stop cut (or the visible text ends). The
            // entry for a token straddling the stop is retained with its full
            // bytes, exactly as the chat projection does.
            let selected = crate::logprobs_live::content_entries_borrowed_with_visible(
                tokenizer,
                out,
                logprob_entries,
                0,
                answer_len,
                predecoded.as_ref(),
            )?;
            match logprob_mode {
                CompletionLogprobMode::Dom => {
                    crate::logprobs_serve::legacy_logprobs_value(
                        selected.as_ref(),
                        0,
                        request.response_options(),
                        &|id| tokenizer.token_bytes(id),
                    )?
                    .0
                }
                CompletionLogprobMode::DeferredWire => {
                    let (wire, _) = crate::logprobs_serve::legacy_logprobs_wire(
                        selected.as_ref(),
                        0,
                        request.response_options(),
                        |id| tokenizer.token_bytes_slice(id),
                    )?;
                    let mut bytes = Vec::new();
                    wire.write_json_into(&mut bytes);
                    deferred_logprobs_json = Some(bytes);
                    serde_json::Value::Null
                }
                CompletionLogprobMode::ValidateOnly => {
                    let _ = crate::logprobs_serve::legacy_logprobs_wire(
                        selected.as_ref(),
                        0,
                        request.response_options(),
                        |id| tokenizer.token_bytes_slice(id),
                    )?;
                    serde_json::Value::Null
                }
            }
        }
    };
    let choice = protocols::CompletionChoice {
        index: 0,
        text,
        finish_reason: Some(finish.to_string()),
        logprobs,
    };
    let usage = protocols::completions_usage(
        ids.len() as u64,
        generated as u64,
        resume.prefix_len as u64,
        0,
    );
    let mut reply =
        protocols::completions_response(&plan.id, plan.created, model, &[choice], &usage);
    if !forced.is_empty() {
        let steps: Vec<serde_json::Value> = forced
            .iter()
            .map(|step| {
                let top: Vec<serde_json::Value> = step
                    .token
                    .top
                    .iter()
                    .map(|(token, logprob)| serde_json::json!({"token": token, "logprob": logprob}))
                    .collect();
                serde_json::json!({
                    "step": step.step,
                    "input_token": step.input_token,
                    "token": step.token.token,
                    "logprob": step.token.logprob,
                    "top": top,
                })
            })
            .collect();
        if let Some(object) = reply.as_object_mut() {
            object.insert(
                "ember".to_string(),
                serde_json::json!({
                    "forced": {
                        "top_k": forced.first().map_or(0, |step| step.token.top.len()),
                        "steps": steps,
                    }
                }),
            );
        }
    }
    Ok(CompletionWireReply {
        body: reply,
        deferred_logprobs_json,
    })
}

/// `max_tokens: 0` is a tokenize/echo request, not a generation: it must not
/// touch the device. Every `(prompt, choice)` carries its prompt's echo (or an
/// empty text), with indices `prompt_index * n + choice_index`.
pub(crate) fn completion_zero_reply(
    plan: &CompletionPlan,
    model: &str,
    prompt_tokens: u64,
) -> serde_json::Value {
    let mut choices = Vec::with_capacity(plan.choices());
    for (prompt_index, prompt) in plan.prompts.iter().enumerate() {
        for choice in 0..plan.request.n {
            choices.push(protocols::CompletionChoice {
                index: prompt_index * plan.request.n + choice,
                text: if plan.request.echo {
                    prompt.prompt_text.clone()
                } else {
                    String::new()
                },
                finish_reason: Some("length".to_string()),
                logprobs: serde_json::Value::Null,
            });
        }
    }
    let usage = protocols::completions_usage(prompt_tokens, 0, 0, 0);
    protocols::completions_response(&plan.id, plan.created, model, &choices, &usage)
}

/// Prompt tokens for a tokenize/echo array: every submitted prompt position,
/// including equal values, is one prompt-usage row.
pub(crate) fn completion_zero_prompt_tokens(
    plan: &CompletionPlan,
    inputs: &[CompletionInput],
) -> u64 {
    inputs
        .iter()
        .take(plan.prompts.len())
        .map(|input| input.ids.len() as u64)
        .sum()
}

/// One finished `(prompt, choice)` row, before it is placed in a buffered body
/// or a terminal SSE chunk.
#[derive(Clone, Debug)]
pub(crate) struct CompletionChoiceResult {
    pub(crate) text: String,
    pub(crate) finish_reason: &'static str,
}

/// The request-level answer every choice lane contributes to. The group owns no
/// socket and no engine state: lanes write through their own cloned connection
/// handle, and the group loop writes the buffered body and the terminal usage
/// chunk through the request's original connection.
pub(crate) struct CompletionGroupState {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) streaming: bool,
    pub(crate) include_usage: bool,
    pub(crate) include_timings: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) echo: bool,
    pub(crate) started: std::time::Instant,
    pub(crate) first_token: Option<std::time::Instant>,
    pub(crate) last_token: Option<std::time::Instant>,
    pub(crate) prefill_us: u64,
    pub(crate) prefill_measured: bool,
    pub(crate) itl_ms: Vec<f64>,
    pub(crate) total: usize,
    pub(crate) finished: usize,
    /// A write failed: the client is gone, no later choice is written or
    /// admitted, and every live lane is released without a reply.
    pub(crate) cancelled: bool,
    /// Per choice index (`prompt_index * n + choice_index`); `None` until the
    /// choice finishes.
    pub(crate) choices: Vec<Option<CompletionChoiceResult>>,
    /// Prompt tokens per request prompt position, including duplicate values.
    pub(crate) prompt_tokens: Vec<u64>,
    /// The first-choice admission lookup per request prompt position, including
    /// duplicate values, as the reference usage definition specifies.
    pub(crate) cached_tokens: Vec<u64>,
    /// Generated tokens per choice, including a terminal stop id.
    pub(crate) generated: Vec<u64>,
}

impl CompletionGroupState {
    /// Build the group from a validated plan. Usage is per prompt position:
    /// submitting the same prompt value twice is two submitted prompts, exactly
    /// as the reference constructs one prompt-usage row per occurrence.
    pub(crate) fn new(plan: &CompletionPlan, model: &str, prompt_lengths: &[u64]) -> Self {
        let prompt_tokens = prompt_lengths
            .iter()
            .take(plan.prompts.len())
            .copied()
            .collect::<Vec<_>>();
        let cached_tokens = vec![0; prompt_tokens.len()];
        Self {
            id: plan.id.clone(),
            created: plan.created,
            model: model.to_string(),
            streaming: plan.request.stream,
            include_usage: plan.request.include_usage,
            include_timings: plan.include_timings,
            continuous_usage_stats: plan.request.continuous_usage_stats,
            echo: plan.request.echo,
            started: std::time::Instant::now(),
            first_token: None,
            last_token: None,
            prefill_us: 0,
            prefill_measured: false,
            itl_ms: Vec::new(),
            total: plan.choices(),
            finished: 0,
            cancelled: false,
            choices: vec![None; plan.choices()],
            prompt_tokens,
            cached_tokens,
            generated: vec![0; plan.choices()],
        }
    }

    /// Usage from the engine work accepted so far: prompt tokens once per prompt
    /// position, cached tokens from each prompt's first-choice lookup, and the
    /// sum of every choice's generated tokens.
    pub(crate) fn usage(&self) -> serde_json::Value {
        protocols::completions_usage(
            self.prompt_tokens.iter().sum(),
            self.generated.iter().sum(),
            self.cached_tokens.iter().sum(),
            0,
        )
    }

    /// Record a lane's current generated count before a usage-bearing chunk.
    pub(crate) fn set_generated(&mut self, index: usize, generated: usize) {
        if let Some(slot) = self.generated.get_mut(index) {
            *slot = generated as u64;
        }
    }

    /// Replace one prompt position's admitted cached-token count. A refused
    /// restore re-plans its lane as a full prefill, so the position must report
    /// 0 cached tokens even though admission recorded the refused span.
    pub(crate) fn set_cached(&mut self, prompt: usize, cached: usize) {
        if let Some(slot) = self.cached_tokens.get_mut(prompt) {
            *slot = cached as u64;
        }
    }

    /// Record a choice's answer exactly once.
    pub(crate) fn record_choice(
        &mut self,
        index: usize,
        text: String,
        finish_reason: &'static str,
    ) {
        if self.choices.get(index).is_some_and(Option::is_none) {
            self.choices[index] = Some(CompletionChoiceResult {
                text,
                finish_reason,
            });
            self.finished += 1;
        }
    }

    /// Merge one choice lane's clocks into the group's opt-in `timings`.
    ///
    /// Prompt prefill time is summed only across `first_choice` lanes (choice 0
    /// of each prompt position), matching `prompt_tokens` and `cached_tokens`
    /// so `n > 1` choices do not inflate `timings.prompt_ms` by `n`.
    pub(crate) fn note_lane_timing(
        &mut self,
        first_choice: bool,
        per_request: &RequestTiming,
        timing: &LaneTiming,
    ) {
        if !self.include_timings {
            return;
        }
        if first_choice && per_request.prefill_measured {
            self.prefill_measured = true;
            self.prefill_us = self.prefill_us.saturating_add(per_request.prefill_us);
        }
        if let Some(first) = timing.first {
            self.first_token = Some(self.first_token.map_or(first, |prev| prev.min(first)));
        }
        if let Some(last) = timing.last {
            self.last_token = Some(self.last_token.map_or(last, |prev| prev.max(last)));
        }
        self.itl_ms.extend_from_slice(&timing.itl_ms);
    }

    fn group_timings(&self) -> Option<RequestTimings> {
        if !self.include_timings {
            return None;
        }
        let per_request = RequestTiming {
            prefill_us: self.prefill_us,
            prefill_measured: self.prefill_measured,
            ..RequestTiming::default()
        };
        let timing = LaneTiming {
            seen: self.generated.iter().sum::<u64>() as usize,
            first: self.first_token,
            first_content: self.first_token,
            last: self.last_token,
            itl_ms: self.itl_ms.clone(),
        };
        Some(RequestTimings::from_parts(
            &per_request,
            &timing,
            self.started,
            std::time::Instant::now(),
            self.prompt_tokens.iter().sum(),
            self.cached_tokens.iter().sum(),
            self.generated.iter().sum(),
        ))
    }

    /// Buffered response with every choice in ascending index order.
    pub(crate) fn response(&self) -> serde_json::Value {
        let choices: Vec<protocols::CompletionChoice> = self
            .choices
            .iter()
            .enumerate()
            .filter_map(|(index, choice)| {
                choice.as_ref().map(|choice| protocols::CompletionChoice {
                    index,
                    text: choice.text.clone(),
                    finish_reason: Some(choice.finish_reason.to_string()),
                    logprobs: serde_json::Value::Null,
                })
            })
            .collect();
        let mut resp = protocols::completions_response(
            &self.id,
            self.created,
            &self.model,
            &choices,
            &self.usage(),
        );
        if let Some(timings) = self.group_timings() {
            attach_request_timings(&mut resp, &timings);
        }
        resp
    }

    /// The terminal usage chunk is written once, after the last choice. A
    /// choice that finished early already wrote its own `finish_reason` chunk.
    pub(crate) fn finish_stream(&self, stream: &mut dyn std::io::Write) {
        let usage = self.usage();
        let timings = self
            .group_timings()
            .and_then(|t| serde_json::to_value(&t).ok());
        write_completions_tail_with_timings(
            stream,
            &ChunkMeta {
                id: self.id.clone(),
                model: self.model.clone(),
                created: self.created,
            },
            &[],
            "stop",
            &usage,
            self.include_usage,
            false,
            timings.as_ref(),
        );
    }
}

/// One `(prompt, choice)` lane's completion-specific response state.
pub(crate) struct CompletionLane {
    pub(crate) group: std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    pub(crate) index: usize,
    /// The request prompt position this choice belongs to. The group records
    /// one cached-token row per position (duplicate prompt values included).
    pub(crate) prompt_index: usize,
    /// Whether this is choice 0 of its prompt position. Only that choice wrote
    /// the position's cached-token row at admission, so only it may clear the
    /// row when a refused restore re-plans as a full prefill.
    pub(crate) first_choice: bool,
    pub(crate) prompt_text: String,
    /// Whether this choice may store its completed prefill in the prefix
    /// cache: only the first choice of the first position for a distinct
    /// prompt. Duplicate choices must not insert identical-key entries that
    /// consume the ring twice.
    pub(crate) store_prefix: bool,
    /// Whether an echo chunk for this choice has already been written.
    pub(crate) echo_sent: bool,
}

/// The pre-tokenized part of a prompt array row. Every choice of the same
/// prompt position clones this; the lane owns its own token vector because the
/// engine stages it.
#[derive(Clone)]
pub(crate) struct CompletionInput {
    pub(crate) ids: Vec<u32>,
    pub(crate) budget: i64,
    pub(crate) eos: EosPolicy,
    pub(crate) token_stops: Vec<Vec<u32>>,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) reasoning_expected: bool,
    /// The literal prompt's session boundary (see [`ChatInput::session_boundary`]).
    pub(crate) session_boundary: usize,
    /// The request-level test switches this prompt asked for. A group cannot
    /// honour a cache bypass or a forced dense arm (one request, many choice
    /// lanes), so `run_completion_group` refuses those by name.
    pub(crate) test: TestControls,
    /// Optional request-level prefix-cache namespace salt.
    pub(crate) cache_salt: Option<crate::prefix_cache::CacheSalt>,
    /// Optional fail-fast prefix-cache admission guard.
    pub(crate) prefix_requirement: PrefixRequirement,
}

/// Why a completion group could not be admitted. Pre-SSE variants are answered
/// with their own status/envelope; a started stream only closes.
pub(crate) enum CompletionGroupRefusal {
    Protocol(ProtocolError),
    Context(String),
    Capacity { message: String, code: &'static str },
    PrefixCacheMiss(PrefixCacheMiss),
    Server(anyhow::Error),
}

/// A wave failure: a pre-header refusal is still answerable with its typed
/// status; an engine error is not. The driver carries the distinction so the
/// production caller can answer only where the response has not started.
pub(crate) enum CompletionGroupFailure {
    Refusal(CompletionGroupRefusal),
    Error(anyhow::Error),
}

/// The lane operations a completion group wave needs. `Serving` implements it
/// with the real admission/staging/prefill/decode/finalize seams; the CPU test
/// engine implements it with deterministic lane transitions. The wave driver
/// below is production code for both.
pub(crate) trait CompletionLaneOps {
    #[allow(clippy::too_many_arguments)]
    fn admit_completion(
        &mut self,
        conn: NetConn,
        req: serde_json::Value,
        input: CompletionInput,
        slot: usize,
        lives: &mut [Live],
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
        plan: &CompletionPlan,
        index: usize,
        prompt_index: usize,
        distinct_prompt: usize,
        prompt_text: String,
        choice_index: usize,
    ) -> Result<Live, CompletionGroupRefusal>;
    fn stage_completion(&mut self, lanes: &mut [Live]) -> Result<()>;
    fn prepare_completion(&mut self, lane: &mut Live) -> Result<()>;
    fn decode_completion(&mut self, lives: &mut Vec<Live>, step: i64) -> Result<Vec<Live>>;
    fn finish_completion(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    ) -> Result<()>;
    fn release_completion(&mut self, lanes: &mut [Live]);
    /// Release a group the client cancelled. A lane whose prompt checkpoint
    /// completed and verified keeps it; every other lane releases its
    /// admission. The default is the failure release (no publication), so a
    /// regression host that models no cache keeps the old behavior.
    fn release_completion_cut(&mut self, lanes: &mut [Live]) {
        self.release_completion(lanes);
    }
    fn note_completion_offline(&mut self, id: &str, tokens: usize);
}

impl CompletionLaneOps for Serving {
    #[allow(clippy::too_many_arguments)]
    fn admit_completion(
        &mut self,
        conn: NetConn,
        req: serde_json::Value,
        input: CompletionInput,
        slot: usize,
        lives: &mut [Live],
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
        plan: &CompletionPlan,
        index: usize,
        prompt_index: usize,
        distinct_prompt: usize,
        prompt_text: String,
        choice_index: usize,
    ) -> Result<Live, CompletionGroupRefusal> {
        self.admit_completion_lane(
            conn,
            req,
            input,
            slot,
            lives,
            group,
            plan,
            index,
            prompt_index,
            distinct_prompt,
            prompt_text,
            choice_index,
        )
    }

    fn stage_completion(&mut self, lanes: &mut [Live]) -> Result<()> {
        self.stage_batch(lanes)
    }

    fn prepare_completion(&mut self, lane: &mut Live) -> Result<()> {
        // A completion group runs its own lane ladder; price an admission
        // fallback with one lane rather than a previous wave's cohort.
        self.prepare_live(lane, 1)
    }

    fn decode_completion(&mut self, lives: &mut Vec<Live>, step: i64) -> Result<Vec<Live>> {
        // The completion group is a production wave driver, so it takes the
        // batch driver's fence: on a decode error the prefetched/armed launches
        // are drained and their Engram tickets aborted before the group's
        // release path returns the lanes. Calling `decode_step` directly left
        // an armed ticket at the FIFO head with `dense_inflight == None`, and
        // `release_completion_lanes` had no abort of its own.
        self.decode_step_and_fence(lives, step)
    }

    fn finish_completion(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    ) -> Result<()> {
        self.finish_completion_lane(conn, lane, group)
    }

    fn release_completion(&mut self, lanes: &mut [Live]) {
        self.release_completion_lanes(lanes);
    }

    fn release_completion_cut(&mut self, lanes: &mut [Live]) {
        self.release_completion_cut_lanes(lanes);
    }

    fn note_completion_offline(&mut self, id: &str, tokens: usize) {
        note_offline_completion(&mut self.metrics, id, tokens);
    }
}

/// The serving state a completion lane admission/finalization needs, without
/// the CUDA `Session`. `Serving` implements this over its real fields; the CPU
/// lane regression implements it over the same production ring, ticket and
/// lease helpers so only stage/prepare/decode are stubbed.
pub(crate) trait CompletionLaneHost {
    /// Whether a client cut may settle a completed prompt checkpoint on this
    /// host. A failed completion fence, a dead device context or a requested
    /// stop is a release: the state that would be stored is not trustworthy.
    fn completion_cut_publishable(&self) -> bool {
        true
    }
    fn completion_model_id(&self) -> &str;
    /// The state row this lane's compact slot addresses (`Live::state_slot`).
    fn completion_live_state_row(&self, slot: i64) -> i64;
    fn completion_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String>;
    fn completion_pages_per_request(&self) -> i64;
    fn completion_page_tokens(&self) -> usize;
    fn completion_exact_continue(&self) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn completion_prefix_admit(
        &mut self,
        lives: &[Live],
        slot: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        page_base: i64,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow>;
    fn completion_pool(&self) -> Option<&PagePool>;
    /// Reclaim idle cached prefixes before this lane's pool lease, so a full
    /// pool with evictable entries does not become a 503. The CPU lane host has
    /// no cache and leaves the default no-op.
    fn completion_evict_idle_prefixes_until(&mut self, _want_free: usize) -> usize {
        0
    }
    /// Clear the pages a fresh pool lease reports as reused (`strict`). The CPU
    /// lane host has no device and leaves the default no-op.
    fn completion_clear_lease(&mut self, _lease: &mut ember_core::PageLease) {}
    fn completion_compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> Result<(Vec<i32>, ember_core::PageLease)>;
    fn completion_lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()>;
    fn completion_lane_page_ceiling(&self, slot: usize) -> Option<u64>;
    fn completion_active(&mut self) -> Option<ActiveRequests>;
    /// Generation requests already active when this lane is admitted. Only the
    /// JSONL log reads it; a host without counters reports zero.
    fn completion_lanes_at_admission(&self) -> u16 {
        0
    }
    fn completion_tokenizer(&self) -> &ember_core::Tokenizer;
    fn completion_finish_hit(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
    );
    fn completion_store(&mut self, lane: &mut Live, arm: StateArm, store_prefix: bool) -> bool;
    fn completion_finish_miss(&mut self, ticket: Option<Ticket>, stored: bool, snapshot_slot: i64);
    /// Close a hit ticket whose restore this lane refused after the replacement
    /// full prefill completed: a release plus the admitted source unpin.
    fn completion_finish_refused(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    );
    fn completion_abandon(&mut self, ticket: Option<Ticket>, prefix_slot: i64, snapshot_slot: i64);
    fn completion_abandon_prelaunch(
        &mut self,
        slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        let _ = slot;
        self.completion_abandon(ticket, prefix_slot, snapshot_slot);
    }
    /// Move this choice's answer counters; `token` is the name that
    /// authenticated the request, for the per-token `/metrics` series.
    fn completion_record_answer(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        token: Option<&std::sync::Arc<str>>,
    );
    /// Wait for a prefetched launch that still stages `lane` before the lane's
    /// lease is split or returned. The CPU host has no launch and does nothing.
    fn completion_fence_lane(&mut self, lane: &Live);
}

impl CompletionLaneHost for Serving {
    fn completion_cut_publishable(&self) -> bool {
        self.can_keep_cut_checkpoint()
    }

    fn completion_model_id(&self) -> &str {
        &self.model_id
    }

    fn completion_live_state_row(&self, slot: i64) -> i64 {
        self.live_state_slot(slot)
    }

    fn completion_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String> {
        self.completion_context_message(ids_len, budget, slot)
    }

    fn completion_pages_per_request(&self) -> i64 {
        self.pages_per_request()
    }

    fn completion_page_tokens(&self) -> usize {
        self.page_tokens
    }

    fn completion_exact_continue(&self) -> bool {
        self.exact_continue
    }

    fn completion_prefix_admit(
        &mut self,
        lives: &[Live],
        slot: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        page_base: i64,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let ownership = PrefixOwnership::Batch {
            lane: slot,
            max_batch: self.max_batch,
            page_rebinding_measured: true,
        };
        self.prefix_admit_with_salt(
            PrefixRoute::Completions,
            lives,
            slot,
            ids,
            budget,
            streaming,
            reasoning_expected,
            &[],
            false,
            ownership,
            page_base,
            // The completion-group driver has no step plan of its own: a world
            // forces the miss path so every rank starts its ladder at token 0.
            !self.world,
            cache_salt,
        )
    }

    fn completion_pool(&self) -> Option<&PagePool> {
        self.kv_pool.as_ref()
    }

    fn completion_evict_idle_prefixes_until(&mut self, want_free: usize) -> usize {
        self.evict_idle_prefixes_until(want_free)
    }

    fn completion_clear_lease(&mut self, lease: &mut ember_core::PageLease) {
        self.clear_lease_pages(lease);
    }

    fn completion_compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> Result<(Vec<i32>, ember_core::PageLease)> {
        self.compose_pool_pages(resume, admission)
    }

    fn completion_lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()> {
        self.lease_admission(lives, ids, budget, resume, ceiling)
    }

    fn completion_lane_page_ceiling(&self, slot: usize) -> Option<u64> {
        self.lane_page_ceiling(slot)
    }

    fn completion_active(&mut self) -> Option<ActiveRequests> {
        Some(ActiveRequests::enter(&self.metrics))
    }

    fn completion_lanes_at_admission(&self) -> u16 {
        active_lanes(&self.metrics)
    }

    fn completion_tokenizer(&self) -> &ember_core::Tokenizer {
        &self.tokenizer
    }

    fn completion_finish_hit(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.prefix_finish_hit(ticket, prefix_len, prefix_slot, snapshot_slot);
    }

    fn completion_store(&mut self, lane: &mut Live, arm: StateArm, store_prefix: bool) -> bool {
        let stored = store_prefix
            && self.prefix_store_with_salt(
                &lane.ids,
                lane.cache_boundary,
                lane.session_boundary,
                lane.reasoning_expected,
                lane.resume.snapshot_slot,
                lane.resume.page_base,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.pages.len(),
                arm,
                &[],
                false,
                lane.cache_salt,
            );
        if stored {
            self.note_session_slot(
                lane.session.as_deref(),
                lane.cache_salt,
                lane.resume.snapshot_slot,
            );
            self.stamp_snapshot_writer(
                lane.resume.snapshot_slot,
                lane.slot,
                lane.resume.generation,
            );
        }
        stored
    }

    fn completion_finish_miss(&mut self, ticket: Option<Ticket>, stored: bool, snapshot_slot: i64) {
        self.prefix_finish_miss(ticket, stored, snapshot_slot);
    }

    fn completion_finish_refused(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.finish_prefix_refused(ticket, prefix_slot, snapshot_slot);
    }

    fn completion_abandon(&mut self, ticket: Option<Ticket>, prefix_slot: i64, snapshot_slot: i64) {
        self.prefix_abandon(ticket, prefix_slot, snapshot_slot);
    }

    fn completion_abandon_prelaunch(
        &mut self,
        slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.prefix_abandon_prelaunch_lane(slot, ticket, prefix_slot, snapshot_slot);
    }

    fn completion_record_answer(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        token: Option<&std::sync::Arc<str>>,
    ) {
        record_answer(&mut self.metrics, prompt, completion, cached, 0, token);
    }

    fn completion_fence_lane(&mut self, lane: &Live) {
        self.fence_prefetch_naming(lane);
    }
}

/// Admit one `(prompt, choice)` through the one production lane-admission body.
/// `Serving` supplies the real prefix/lease/session fields; the CPU regression
/// supplies the same production ring and ticket helpers, so the ordering and
/// bookkeeping are not reimplemented by a fake.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_completion_lane_with(
    host: &mut dyn CompletionLaneHost,
    conn: NetConn,
    req: serde_json::Value,
    input: CompletionInput,
    slot: usize,
    lives: &mut [Live],
    group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    plan: &CompletionPlan,
    index: usize,
    prompt_index: usize,
    distinct_prompt: usize,
    prompt_text: String,
    choice_index: usize,
) -> Result<Live, CompletionGroupRefusal> {
    let budget = input.budget.max(1) as u32;
    // `(prompt_index * n + choice_index)` is the official per-generation
    // index; `prepare_inference` adds it to the request seed so every choice
    // starts a different stream (`helios/src/server/request.rs:314-315`,
    // commit `18b16e17`).
    let mut sampling = input.sampling;
    sampling.seed = sampling.seed.wrapping_add(index as u64);
    if let Some(message) = host.completion_context_message(input.ids.len(), input.budget, slot) {
        return Err(CompletionGroupRefusal::Context(message));
    }
    let page_base = slot as i64 * host.completion_pages_per_request();
    let admission = match host.completion_prefix_admit(
        lives,
        slot,
        &input.ids,
        budget,
        plan.request.stream,
        input.reasoning_expected,
        page_base,
        input.cache_salt,
    ) {
        Ok(admission) => admission,
        Err(PrefixNoRow) => {
            return Err(CompletionGroupRefusal::Capacity {
                message: "no snapshot row is currently available; retry after active                           requests finish"
                    .to_string(),
                code: "snapshot_capacity",
            })
        }
    };
    let mut resume = admission.resume;
    let prefix_ticket = admission.ticket;
    let prefix_view = admission.view;
    if let Some(miss) = input.prefix_requirement.check(
        resume.prefix_len,
        input.ids.len(),
        host.completion_page_tokens(),
        host.completion_exact_continue(),
    ) {
        host.completion_abandon_prelaunch(
            slot as i64,
            prefix_ticket,
            resume.prefix_slot,
            resume.snapshot_slot,
        );
        return Err(CompletionGroupRefusal::PrefixCacheMiss(miss));
    }
    let restored = resume.prefix_len / host.completion_page_tokens().max(1);
    // This arm still reserves the full prompt + `max_tokens` window. The page
    // table row IS restaged on every decode launch (`decode_batch` stages
    // `lane.pages`), so growth is possible; it stays out of the growable arm
    // because the completion group commits its 200 and choice echo before the
    // first decode step. Idle prefixes are reclaimed first, so a full pool with
    // evictable entries is not a 503; a window that cannot fit even after
    // eviction is still the group's typed `kv_pool_exhausted` refusal.
    let needed = page_count_for(host.completion_page_tokens(), input.ids.len(), budget)
        .saturating_sub(restored);
    host.completion_evict_idle_prefixes_until(needed);
    let mut pool_admission = match host.completion_pool() {
        Some(pool) => match kv_pool_lease_full_request_for(
            pool,
            host.completion_page_tokens(),
            input.ids.len(),
            budget,
            restored,
        ) {
            Ok(admission) => Some(admission),
            Err(error) => {
                host.completion_abandon_prelaunch(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(CompletionGroupRefusal::Capacity {
                    message: error.to_string(),
                    code: "kv_pool_exhausted",
                });
            }
        },
        None => None,
    };
    if let Some(admission) = pool_admission.as_mut() {
        host.completion_clear_lease(&mut admission.lease);
    }
    let (pages, pool_lease) = match pool_admission {
        Some(admission) => match host.completion_compose_pool_pages(&resume, admission) {
            Ok((pages, lease)) => (pages, Some(lease)),
            Err(error) => {
                host.completion_abandon_prelaunch(
                    slot as i64,
                    prefix_ticket,
                    resume.prefix_slot,
                    resume.snapshot_slot,
                );
                return Err(CompletionGroupRefusal::Server(error));
            }
        },
        None => (Vec::new(), None),
    };
    if host.completion_pool().is_none() {
        if let Err(error) = host.completion_lease_admission(
            lives,
            &input.ids,
            budget,
            &mut resume,
            host.completion_lane_page_ceiling(slot),
        ) {
            host.completion_abandon_prelaunch(
                slot as i64,
                prefix_ticket,
                resume.prefix_slot,
                resume.snapshot_slot,
            );
            return Err(CompletionGroupRefusal::Capacity {
                message: error.to_string(),
                code: "page_lease_busy",
            });
        }
    }
    {
        let mut state = group.borrow_mut();
        // The reference counts each submitted prompt's first-choice admission
        // lookup, not every choice's. Duplicate prompt values are still
        // separate prompt positions with their own usage rows.
        if choice_index == 0 {
            if let Some(slot) = state.cached_tokens.get_mut(prompt_index) {
                *slot = resume.prefix_len as u64;
            }
        }
        state.set_generated(index, 0);
    }
    let priority = priority_from_req(&req);
    Ok(Live {
        sink: LaneSink::new(conn).at_slot(slot as i64),
        lane_uid: crate::dual_mode::live::next_live_lane_uid(),
        req: req.into(),
        reply: LaneReply::Chat,
        ids: Arc::new(input.ids),
        budget,
        eos: input.eos,
        holdback: TokenHoldback::new(&input.token_stops),
        token_stops: input.token_stops,
        sampling,
        out: Vec::new(),
        timing: LaneTiming::default(),
        logprobs: None,
        logprob_entries: Vec::new(),
        stream_logprobs: StreamLogprobs::default(),
        grammar: None,
        tool: false,
        native: None,
        packed_mask: None,
        reasoning_expected: input.reasoning_expected,
        cache_salt: input.cache_salt,
        logprob_answer_started: true,
        streaming: plan.request.stream,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: resume.prefix_len,
        session_boundary: input.session_boundary,
        own_session_boundary: input.session_boundary,
        replay_anchor: 0,
        structural_shared_boundary: 0,
        dual_checkpoint: None,
        probed_trailing_anchor: None,
        suppressed_trailing_anchor: None,
        // A literal completion prompt has no rendered assistant marker.
        exact_end_ok: false,
        cold_reply_head: false,
        cold_shared_head: false,
        shared_head_pioneer: None,
        resume,
        prefix_ticket,
        hit_refused: false,
        prefix_view,
        pages,
        pool_lease,
        prefix_tag: 0,
        published_prefix_pages: 0,
        early_prefix_attempted: false,
        early_prefix_slot: None,
        slot: slot as i64,
        state_slot: host.completion_live_state_row(slot as i64),
        pending: -1,
        stopped: false,
        done: false,
        finish_detail: None,
        steps: 0,
        started: std::time::Instant::now(),
        stamp: plan.stamp.clone(),
        chunk: ChunkMeta {
            id: plan.id.clone(),
            model: host.completion_model_id().to_string(),
            created: plan.created,
        },
        sent_role: false,
        reasoning_sent: 0,
        stream_keepalive: std::time::Duration::ZERO,
        include_usage: plan.request.include_usage,
        include_timings: plan.include_timings,
        continuous_usage_stats: plan.request.continuous_usage_stats,
        stream_usage_sent: 0,
        completion: Some(CompletionLane {
            group: std::rc::Rc::clone(group),
            index,
            prompt_index,
            first_choice: choice_index == 0,
            prompt_text,
            store_prefix: choice_index == 0 && prompt_index == distinct_prompt,
            echo_sent: false,
        }),
        chat_group: None,
        generated: 0,
        prefill: None,
        per_request: RequestTiming {
            cache_owner: admission.cache_owner,
            ..RequestTiming::default()
        },
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: admission.checkpoint_arm,
        host_origin: admission.host_origin,
        prefill_cohort: 1,
        failure: None,
        failure_bundle: None,
        lanes_at_admission: host.completion_lanes_at_admission(),
        session: None,
        images: Vec::new(),
        media: crate::modality::MediaSpans::default(),
        had_images: false,
        vision_feature_lease: None,
        sharded_kv_active: false,
        priority,
        active: host.completion_active(),
    })
}

/// Close one completion lane's prefix admission the way a finished choice does.
///
/// A restore confirms a hit, a full prefill may store its completed prompt
/// span, and every ticket closes exactly once with the lane's own prefill arm.
/// The normal finish and a client cut share this body: the cut adds no new
/// cache policy, it only reaches the same settlement without the answer.
/// `store_prefix` still selects the one eligible choice of a distinct prompt,
/// so a multi-choice cancellation cannot create a second entry.
pub(crate) fn settle_completion_prefix(host: &mut dyn CompletionLaneHost, lane: &mut Live) {
    if lane.resume.prefix_len > 0 {
        host.completion_finish_hit(
            lane.prefix_ticket.take(),
            lane.resume.prefix_len,
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
    } else {
        let store_prefix = lane
            .completion
            .as_ref()
            .is_some_and(|choice| choice.store_prefix);
        let arm = lane_state_arm(lane);
        let stored = host.completion_store(lane, arm, store_prefix);
        if lane.hit_refused {
            // The admitted ticket was a hit and the replacement full prefill is
            // what completed: release it and unpin the admitted source slot.
            host.completion_finish_refused(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        } else {
            host.completion_finish_miss(
                lane.prefix_ticket.take(),
                stored,
                lane.resume.snapshot_slot,
            );
        }
    }
}

impl Serving {
    /// [`settle_completion_prefix`] over the real serving cache.
    pub(crate) fn settle_completion_prefix(&mut self, lane: &mut Live) {
        settle_completion_prefix(self, lane);
    }
}

/// Render and release one finished completion choice through the production
/// finalization body. Only the host's cache-store policy differs for the CPU
/// regression; ticket, snapshot and generation release are the shared path.
pub(crate) fn finish_completion_lane_with(
    host: &mut dyn CompletionLaneHost,
    conn: &mut NetConn,
    mut lane: Live,
    group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
) -> Result<()> {
    // H1: this lane may be named by a prefetched decode launch. Drain it before
    // the abandon/store paths unpin the cached prefix and before the lease can
    // drop when this function returns.
    host.completion_fence_lane(&lane);
    // The group driver has no step plan, so it is refused before admission in
    // a cross-rank world. A lane that still holds a world fact here would have
    // its ticket closed and its pages freed before any plan could carry the
    // fact; keep the contract explicit rather than publishing a state the
    // world is about to retire.
    if lane.sink.is_held() {
        return Err(anyhow::anyhow!(
            "a completion lane reached its finalizer before the step plan that carries its \
             rank-local fact"
        ));
    }
    // A refused state transfer that ends the lane (an `End`, not a re-plan) is
    // a failure, not a hit: the completion finalizer has no other failure
    // branch, so without this it would report the still-admitted restore as a
    // confirmed hit and publish an empty answer.
    if let Some(error) = lane.failure.take() {
        host.completion_abandon(
            lane.prefix_ticket.take(),
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
        return Err(error);
    }
    if lane.gone || group.borrow().cancelled {
        // A cancelled group has no wire: the choices' sockets are already
        // gone. The prompt prefill is a separate product. A lane that completed
        // and verified its prompt checkpoint settles it through the same
        // completion prefix path a finished choice uses (hit confirmation, or
        // a completed miss that may store); a lane still prefilling, refused
        // or failed releases its admission. The answer itself is never stored.
        if lane.cut_keeps_checkpoint() && host.completion_cut_publishable() {
            settle_completion_prefix(host, &mut lane);
        } else {
            host.completion_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        }
        return Ok(());
    }
    let (text, finish) = match completion_choice_text(host.completion_tokenizer(), &lane) {
        Ok(rendered) => rendered,
        Err(error) => {
            host.completion_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
            return Err(error);
        }
    };
    trace_completion(&lane.chunk.id, &lane.out);
    settle_completion_prefix(host, &mut lane);
    let shared = lane.completion.as_ref().map_or_else(
        || std::rc::Rc::clone(group),
        |choice| std::rc::Rc::clone(&choice.group),
    );
    if let Some((prompt, completion, cached)) =
        publish_completion_choice(conn, &mut lane, &shared, text, finish)
    {
        host.completion_record_answer(prompt, completion, cached, conn.token.as_ref());
    }
    Ok(())
}

/// Drive one completion group's waves. This is the production loop: it builds
/// the `(prompt, choice)` rows in index order, admits up to `max_batch` per
/// wave, stages/prepares/decodes through the injected lane operations, and
/// finalizes each choice as it finishes. When fewer slots are available than
/// choices, the remaining choices form a later wave with a fresh admission.
///
/// `Serving` supplies the real engine operations. The CPU test engine supplies
/// deterministic lane transitions over the same driver, so wave replacement,
/// early finish and cleanup are executable without CUDA.
/// Map each prompt index in `prompts[..count]` to the earliest index carrying
/// an equal prompt in O(P * L) time instead of O(P^2 * L) pairwise scans.
pub(crate) fn prompt_first_indices(
    prompts: &[protocols::CompletionPrompt],
    count: usize,
) -> Vec<usize> {
    let mut seen: std::collections::HashMap<&protocols::CompletionPrompt, usize> =
        std::collections::HashMap::with_capacity(count);
    let mut first_prompt_for = Vec::with_capacity(count);
    for (index, prompt) in prompts.iter().take(count).enumerate() {
        first_prompt_for.push(*seen.entry(prompt).or_insert(index));
    }
    first_prompt_for
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_completion_group(
    ops: &mut dyn CompletionLaneOps,
    conn: &mut NetConn,
    plan: &CompletionPlan,
    inputs: &[CompletionInput],
    group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    max_batch: usize,
) -> Result<(), CompletionGroupFailure> {
    let first_prompt_for = prompt_first_indices(&plan.request.prompts, plan.prompts.len());
    let mut pending: std::collections::VecDeque<(usize, usize, usize)> =
        std::collections::VecDeque::with_capacity(plan.choices());
    for (prompt_index, _) in plan.prompts.iter().enumerate() {
        for choice_index in 0..plan.request.n {
            pending.push_back((
                prompt_index * plan.request.n + choice_index,
                prompt_index,
                choice_index,
            ));
        }
    }
    let mut header_started = false;
    let mut decode_steps = 0i64;
    while !pending.is_empty() {
        if group.borrow().cancelled {
            return Ok(());
        }
        // A stop abandons the whole group before another wave is admitted
        // (#563, review 3604/3612). A later wave would stage a fresh cohort and
        // launch a step after the flag, which is the same hazard the batch
        // driver's loop-top check closes: on the world-less path nothing else
        // fails the step. `release_completion` is this driver's terminal
        // release: it fences the armed successor first (an unproven launch is
        // retained, its pages withheld) and then returns every prefix pin and
        // snapshot row, so no lane's state is freed while a graph can write it.
        if crate::serve::shutdown::requested() {
            return Err(CompletionGroupFailure::Error(shutdown::error()));
        }
        let take = max_batch.max(1).min(pending.len());
        let wave: Vec<(usize, usize, usize)> = pending.drain(..take).collect();
        let mut lanes = Vec::with_capacity(take);
        for (slot, (index, prompt_index, choice_index)) in wave.iter().copied().enumerate() {
            let stream = match conn.stream.try_clone() {
                Ok(stream) => stream,
                Err(error) => {
                    ops.release_completion(&mut lanes);
                    if header_started {
                        // A fd allocation failure is a server fault, not an
                        // offline client: close without inventing an offline
                        // completion.
                        return Ok(());
                    }
                    return Err(CompletionGroupFailure::Error(error.into()));
                }
            };
            let prompt = &plan.prompts[prompt_index];
            // Every choice answers on its own connection, cloned from the
            // request's socket: the grant recorded for the parent is the one
            // this lane's writer must carry.
            let mut lane_conn = NetConn::new(stream);
            lane_conn.direct = conn.direct.clone();
            lane_conn.cors_origin = conn.cors_origin.clone();
            match ops.admit_completion(
                lane_conn,
                prompt.body.clone(),
                inputs[prompt_index].clone(),
                slot,
                &mut lanes,
                group,
                plan,
                index,
                prompt_index,
                first_prompt_for[prompt_index],
                prompt.prompt_text.clone(),
                choice_index,
            ) {
                Ok(lane) => lanes.push(lane),
                Err(refusal) => {
                    ops.release_completion(&mut lanes);
                    if header_started {
                        return Err(CompletionGroupFailure::Error(completion_refusal_error(
                            refusal,
                        )));
                    }
                    return Err(CompletionGroupFailure::Refusal(refusal));
                }
            }
        }
        if let Err(error) = ops.stage_completion(&mut lanes) {
            ops.release_completion(&mut lanes);
            return Err(CompletionGroupFailure::Error(error));
        }
        if plan.request.stream && !header_started {
            if conn.begin_sse().is_err() {
                ops.release_completion(&mut lanes);
                ops.note_completion_offline(&plan.id, 0);
                return Ok(());
            }
            header_started = true;
        }
        if plan.request.stream {
            let mut lost = false;
            for lane in lanes.iter_mut() {
                if !write_completion_echo(lane) {
                    lost = true;
                    break;
                }
            }
            if lost {
                group.borrow_mut().cancelled = true;
                ops.release_completion_cut(&mut lanes);
                ops.note_completion_offline(&plan.id, 0);
                return Ok(());
            }
        }
        // The group's 200 is committed and no byte may follow until the first
        // choice finishes prefilling. Keep the stream alive across that gap;
        // the timer is paused before the decode/finish path writes a frame, so
        // the two never write at once.
        let keepalive = if plan.request.stream {
            match conn.clone_writer() {
                Ok(socket) => StreamKeepAlive::spawn_writer(
                    socket,
                    conn.keepalive_interval,
                    SSE_KEEPALIVE_FRAME,
                ),
                Err(_) => StreamKeepAlive::disabled(),
            }
        } else {
            StreamKeepAlive::disabled()
        };
        for lane in lanes.iter_mut() {
            if let Err(error) = ops.prepare_completion(lane) {
                keepalive.pause();
                ops.release_completion(&mut lanes);
                return Err(CompletionGroupFailure::Error(error));
            }
        }
        keepalive.pause();
        let (done, mut lives): (Vec<Live>, Vec<Live>) =
            lanes.into_iter().partition(|lane| lane.done);
        let mut done = done.into_iter();
        while let Some(lane) = done.next() {
            if let Err(error) = ops.finish_completion(conn, lane, group) {
                ops.release_completion(&mut lives);
                let mut rest: Vec<Live> = done.collect();
                ops.release_completion(&mut rest);
                return Err(CompletionGroupFailure::Error(error));
            }
        }
        loop {
            if lives.is_empty() || group.borrow().cancelled {
                break;
            }
            // The batch driver's loop-top check, at this driver's inner seam
            // (#563, review 3604/3612). Without it a stop that lands in
            // `finish_completion` leaves the group decoding: `finish_completion`
            // -> `fence_prefetch_naming` abandons the armed successor (and may
            // clear `dense_inflight`), then the next `decode_completion` stages
            // and launches another step with no inflight, advancing from a
            // pending page the abandoned graph already advanced. The next choice
            // then publishes that step's token — a wrong result. Stop instead,
            // and let the terminal release fence what the stop could not prove.
            if crate::serve::shutdown::requested() {
                ops.release_completion(&mut lives);
                return Err(CompletionGroupFailure::Error(shutdown::error()));
            }
            let done = match ops.decode_completion(&mut lives, decode_steps) {
                Ok(done) => done,
                Err(error) => {
                    ops.release_completion(&mut lives);
                    return Err(CompletionGroupFailure::Error(error));
                }
            };
            decode_steps += 1;
            let mut done = done.into_iter();
            while let Some(lane) = done.next() {
                if let Err(error) = ops.finish_completion(conn, lane, group) {
                    ops.release_completion(&mut lives);
                    let mut rest: Vec<Live> = done.collect();
                    ops.release_completion(&mut rest);
                    return Err(CompletionGroupFailure::Error(error));
                }
            }
        }
        if group.borrow().cancelled {
            ops.release_completion_cut(&mut lives);
            return Ok(());
        }
    }
    Ok(())
}

/// Convert a pre-SSE refusal into a server error for the wave driver. The
/// caller answers `CompletionGroupRefusal` before the driver only; once the
/// driver is running, a refusal is an internal error or a close.
pub(crate) fn completion_refusal_error(refusal: CompletionGroupRefusal) -> anyhow::Error {
    match refusal {
        CompletionGroupRefusal::Protocol(error) => {
            anyhow::anyhow!("completion admission refused: {}", error.message)
        }
        CompletionGroupRefusal::Context(message) => {
            anyhow::anyhow!("completion admission refused: {message}")
        }
        CompletionGroupRefusal::Capacity { message, code } => {
            anyhow::anyhow!("completion admission capacity ({code}): {message}")
        }
        CompletionGroupRefusal::PrefixCacheMiss(miss) => anyhow::anyhow!(
            "prefix cache miss: cached {} of {} prompt tokens (required >= {})",
            miss.cached_tokens,
            miss.prompt_tokens,
            miss.required_tokens
        ),
        CompletionGroupRefusal::Server(error) => error,
    }
}

#[cfg(test)]
mod prompt_dedup_tests {
    use super::*;

    #[test]
    fn prompt_first_indices_matches_pairwise_oracle_for_text_and_tokens() {
        let prompts = vec![
            protocols::CompletionPrompt::Text("alpha".into()),
            protocols::CompletionPrompt::Tokens(vec![1, 2, 3]),
            protocols::CompletionPrompt::Text("alpha".into()),
            protocols::CompletionPrompt::Text("beta".into()),
            protocols::CompletionPrompt::Tokens(vec![1, 2, 3]),
            protocols::CompletionPrompt::Tokens(vec![1, 2, 4]),
            protocols::CompletionPrompt::Text("beta".into()),
        ];
        let want: Vec<usize> = (0..prompts.len())
            .map(|i| (0..i).find(|&p| prompts[p] == prompts[i]).unwrap_or(i))
            .collect();
        assert_eq!(prompt_first_indices(&prompts, prompts.len()), want);
        assert_eq!(prompt_first_indices(&prompts, 4), &want[..4]);
    }
}
