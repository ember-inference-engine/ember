//! Whole-line serving diagnostics and the frozen M3R enqueue trace.
//!
//! Every serving-path line goes through [`out`] or [`err`], which format the
//! whole line first and then write it under one process-wide lock
//! ([`ember_core::log`]).  This keeps the `[ batch ]` trace parseable when the
//! driver merges stdout and stderr onto one pipe.
//!
//! The trace text is frozen: `[ batch ] enqueue offset_us <digits>` is matched
//! by `tools/concurrent_gate.py`'s `TRACE_ENQUEUE_RE`.  Do not add fields to
//! this line; the driver's fields are part of the pre-registration.

use std::fmt;
use std::sync::OnceLock;

pub(crate) use ember_core::log::Stream;

fn env_flag(cell: &'static OnceLock<bool>, key: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(key).is_some())
}

pub(crate) fn trace_plan_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_PLAN").is_some())
}

fn trace_ladder_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    env_flag(&ENABLED, "EMBER_TRACE_LADDER")
}

/// Cached process-lifetime check for `EMBER_TRACE_PLE`.
#[inline]
pub(crate) fn trace_ple_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_PLE").is_some())
}

/// Cached process-lifetime check for `EMBER_TRACE_RESUME`.
#[inline]
pub(crate) fn trace_resume_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_RESUME").is_some())
}

/// Cached process-lifetime check for `EMBER_TRACE_IMAGE`.
#[inline]
pub(crate) fn trace_image_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_IMAGE").is_some())
}

/// Cached process-lifetime check for `EMBER_TRACE_COMPLETION`.
#[inline]
pub(crate) fn trace_completion_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_COMPLETION").is_some())
}

/// Cached process-lifetime read for `EMBER_TRACE_WORDS`.
#[inline]
pub(crate) fn trace_words_env() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| std::env::var("EMBER_TRACE_WORDS").ok())
        .as_deref()
}

/// Cached process-lifetime check for `EMBER_TRACE_HEADS`.
#[inline]
pub(crate) fn trace_heads_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_HEADS").is_some())
}

/// Cached process-lifetime read for `EMBER_DUMP_NODE`.
#[inline]
pub(crate) fn dump_node_env() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| std::env::var("EMBER_DUMP_NODE").ok())
        .as_deref()
}

/// Cached process-lifetime check for `EMBER_DUMP_NODE`.
#[inline]
pub(crate) fn dump_node_enabled() -> bool {
    dump_node_env().is_some()
}

/// Cached process-lifetime read for `EMBER_DUMP_BUFFER`.
#[inline]
pub(crate) fn dump_buffer_env() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| std::env::var("EMBER_DUMP_BUFFER").ok())
        .as_deref()
}

/// Write one whole line to stdout.
pub(crate) fn out(args: fmt::Arguments<'_>) {
    ember_core::log::line(Stream::Out, args);
}

/// Write one whole line to stderr.
pub(crate) fn err(args: fmt::Arguments<'_>) {
    ember_core::log::line(Stream::Err, args);
}

/// The frozen gate's per-request enqueue trace.
pub(crate) fn trace_batch_enqueue(offset_us: u128) {
    if trace_batch_enabled() {
        out(format_args!("[ batch ] enqueue offset_us {offset_us}"));
    }
}

/// Whether the dense step trace is enabled. A caller that must measure the
/// step for the line skips the clock when the boot is untraced.
pub(crate) fn trace_batch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    env_flag(&ENABLED, "EMBER_TRACE_BATCH")
}

/// Whether a lane's prefill arm decision is printed.
///
/// `EMBER_TRACE_TOKENS` carries the per-token records and is too large for a
/// ladder; a measurement that needs the arm counts (which lane ran dense and
/// why) enables `EMBER_TRACE_BATCH`, so the arm line follows that switch too.
/// The line is one per admission, not one per token.
pub(crate) fn trace_arms_enabled() -> bool {
    static TOKENS_ENABLED: OnceLock<bool> = OnceLock::new();
    env_flag(&TOKENS_ENABLED, "EMBER_TRACE_TOKENS") || trace_batch_enabled()
}

/// One dense decode step's width and duration, for replay attribution.
///
/// `tools/replay-anatomy.py` pairs this line with the plan's lane count so a
/// replay can price a step by cover width. For a step `decode_dense_wave`
/// launches, the duration is the one that path already measures for the cost
/// policy. A prefetched step times its drain for this trace or for opt-in
/// calibration; tracing alone never adds a sample to the policy.
pub(crate) fn trace_dense_step(rank: usize, wave: u64, step: i64, lanes: usize, us: u64) {
    if trace_batch_enabled() {
        out(format_args!(
            "[ step ] rank {rank} wave {wave} step {step} lanes {lanes} us {us}"
        ));
    }
}

/// One session-cache store a completed full prefill suppressed, for replay
/// attribution.
///
/// `tools/replay-anatomy.py` groups the four ranks' lines by
/// `(wave, reason)` inside one 50 ms window and reports the unique events next
/// to the hit share, so a replay can attribute a drop to the gate that caused
/// it. `reason` is the stable label behind
/// `ember_session_store_suppressed_total{reason}`. Behind `EMBER_TRACE_PLAN`:
/// the default boot stays silent and pays only the cached switch read on a
/// store that a session cache already suppressed.
pub(crate) fn trace_store_suppressed(rank: usize, wave: u64, snapshot: i64, reason: &str) {
    if trace_plan_enabled() {
        out(format_args!(
            "[ store ] rank {rank} wave {wave} snapshot {snapshot} suppressed reason {reason}"
        ));
    }
}

/// One join the world demoted from a cache hit to a full prefill.
///
/// Emitted where the demotion actually runs, so the line count is one per join
/// per rank. `total` is that rank's [`crate::serve::Metrics::session_world_misses`]
/// after this event. `tools/replay-anatomy.py` groups the ranks' lines by
/// `(wave, slot)` inside one 50 ms window. Behind `EMBER_TRACE_PLAN`; the
/// periodic default summary line is unchanged.
pub(crate) fn trace_world_miss(rank: usize, wave: u64, slot: i64, total: u64) {
    if trace_plan_enabled() {
        out(format_args!(
            "[ session ] rank {rank} wave {wave} slot {slot} world miss total {total}"
        ));
    }
}

/// One MTP prefill rung's launch.
///
/// One line per launch, not per step boundary: a join may advance several
/// rungs between two `[ batch ] cohort` lines. Only the final suffix prefill
/// carries the admission record; earlier lines identify the rung. Behind
/// `EMBER_TRACE_LADDER`.
pub(crate) fn trace_mtp_prefill(
    slot: i64,
    rung: usize,
    rungs: usize,
    admission: Option<&ember_core::mtp::Record>,
) {
    // The default boot must not format a line it will not write. A test that
    // asserts the per-boundary shape asks for the capture explicitly, so an
    // unopted test (and the default browser/test thread) allocates nothing and
    // no line crosses tests.
    let enabled = trace_ladder_enabled();
    #[cfg(not(test))]
    if !enabled {
        return;
    }
    #[cfg(test)]
    if !enabled && !MTP_PREFILL_CAPTURE.with(|capture| capture.get()) {
        return;
    }
    let line = match admission {
        Some(record) => {
            format!("[ mtp ] prefill 1 launches, slot={slot}, admission=Some({record:?})")
        }
        None => format!("[ mtp ] prefill 1 launches, slot={slot}, rung={rung}/{rungs}"),
    };
    #[cfg(test)]
    MTP_PREFILL_LINES.with(|lines| lines.borrow_mut().push(line.clone()));
    if enabled {
        err(format_args!("{line}"));
    }
}

#[cfg(test)]
thread_local! {
    /// The lines this thread emitted through [`trace_mtp_prefill`]. A
    /// four-rank test has one thread per rank, so each rank can count its own
    /// per-boundary rungs without a global capture or a log pipe.
    static MTP_PREFILL_LINES: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Whether this thread asked [`trace_mtp_prefill`] to format its line even
    /// with `EMBER_TRACE_LADDER` unset. Off by default: the capture must not
    /// allocate on a boot that writes nothing.
    static MTP_PREFILL_CAPTURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask [`trace_mtp_prefill`] to capture this thread's lines without the log
/// switch. One test opts in; [`take_mtp_prefill_lines`] clears it again.
#[cfg(test)]
pub(crate) fn capture_mtp_prefill_lines() {
    MTP_PREFILL_CAPTURE.with(|capture| capture.set(true));
}

/// Take the MTP prefill lines this thread emitted.
#[cfg(test)]
pub(crate) fn take_mtp_prefill_lines() -> Vec<String> {
    MTP_PREFILL_CAPTURE.with(|capture| capture.set(false));
    MTP_PREFILL_LINES.with(|lines| std::mem::take(&mut *lines.borrow_mut()))
}

/// The request-rejection warning written by the serving path.
pub(crate) fn log_request_rejected(message: impl fmt::Display) {
    err(format_args!("[  warn  ] request rejected: {message}"));
}

/// The API a generation route answers with, for the request log's `api` field.
///
/// `/anthropic/v1/messages` and `/chat/completions` are the same handlers under
/// their alternate spellings, so the raw path is canonicalised first. The
/// Ollama rows use the chat template and the literal prompt path respectively,
/// but their wire protocol is neither, so they get their own name rather than
/// being reported as `openai-chat`.
pub(crate) fn api_name(path: &str) -> &'static str {
    let path = crate::serve::canonical_route(path.split('?').next().unwrap_or(path));
    match path {
        "/v1/completions" => "completions",
        "/v1/messages" => "anthropic-messages",
        "/v1/responses" => "openai-responses",
        "/api/chat" | "/api/generate" => "ollama",
        _ => "openai-chat",
    }
}

/// Format the once-per-boot `[    OK    ] Sampling.` line from the effective
/// [`ember_core::SamplingPolicy`] (package-declared `DefaultSamplingParameters`
/// when present, else `generation_config.json`/CLI fallback) so every
/// `server.log` records the served defaults and clamp/pin ranges directly.
pub(crate) fn format_sampling_boot_line(
    policy: &ember_core::SamplingPolicy,
    greedy: bool,
) -> String {
    let s = &policy.defaults;
    let mode = if policy.pinned {
        "declared"
    } else {
        "fallback"
    };
    let ranges = if !policy.pinned {
        "unpinned".to_string()
    } else {
        let r = &s.ranges;
        let mut parts = Vec::new();
        fn push_range<T: std::fmt::Display>(
            parts: &mut Vec<String>,
            name: &str,
            range: Option<ember_core::manifest::SamplingRange<T>>,
        ) {
            if let Some(bound) = range {
                parts.push(format!("{name}={}..={}", bound.min, bound.max));
            }
        }
        push_range(&mut parts, "T", r.temperature);
        push_range(&mut parts, "top_k", r.top_k);
        push_range(&mut parts, "top_p", r.top_p);
        push_range(&mut parts, "min_p", r.min_p);
        push_range(&mut parts, "rep", r.repetition_penalty);
        push_range(&mut parts, "pres", r.presence_penalty);
        push_range(&mut parts, "freq", r.frequency_penalty);
        if parts.is_empty() {
            "ranges all-pinned".to_string()
        } else {
            format!("ranges {}", parts.join(" "))
        }
    };
    let greedy_suffix = if greedy { " · --greedy" } else { "" };
    format!(
        "[    OK    ] Sampling.  {mode} · T={} top_p={} top_k={} min_p={} rep={} pres={} freq={} seed={} · {ranges}{greedy_suffix}",
        s.temperature,
        s.top_p,
        s.top_k,
        s.min_p,
        s.repeat_penalty,
        s.presence_penalty,
        s.frequency_penalty,
        s.seed,
    )
}

/// What the client asked for, never its text: the request-shape facts the
/// JSONL log and a failure bundle's header both carry.
///
/// Counts and flags only. `max_tokens` is the body's requested budget (`null`
/// when absent), not the boot default the turn ran to; `thinking` is whether
/// the request's own controls enable reasoning. The shape is resolved once at
/// the record site from the request body the lane renders, so a route that
/// normalizes its body (Messages, Completions, Responses) reports the same
/// controls the renderer saw.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub(crate) struct RequestShape {
    /// `openai-chat`, `anthropic-messages`, `completions`, `openai-responses`
    /// or `ollama`.
    pub(crate) api: &'static str,
    /// The requested output budget; `null` when the body carried none.
    pub(crate) max_tokens: Option<u64>,
    pub(crate) stream: bool,
    pub(crate) ignore_eos: bool,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<i64>,
    pub(crate) min_p: Option<f64>,
    pub(crate) repetition_penalty: Option<f64>,
    pub(crate) presence_penalty: Option<f64>,
    pub(crate) frequency_penalty: Option<f64>,
    pub(crate) seed: Option<u64>,
    /// How many tools the request declared (server tools excluded).
    pub(crate) tools_declared: u32,
    /// The kind of `tool_choice`: `auto`, `none`, `required`, `function` or
    /// `other`; `null` when the body carried none.
    pub(crate) tool_choice: Option<&'static str>,
    /// Whether the request's controls enable thinking.
    pub(crate) thinking: bool,
    /// How many client `stop` sequences the request named.
    pub(crate) stop_sequences: u32,
}

impl Default for RequestShape {
    fn default() -> Self {
        Self {
            api: "openai-chat",
            max_tokens: None,
            stream: false,
            ignore_eos: false,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            tools_declared: 0,
            tool_choice: None,
            thinking: false,
            stop_sequences: 0,
        }
    }
}

impl RequestShape {
    /// Read the shape from the request body the lane renders.
    ///
    /// `budget` overrides `max_tokens` when the route kept the requested zero
    /// budget out of its canonical body. `max_completion_tokens` is the current
    /// OpenAI spelling and is read when `max_tokens` is absent or `null` (the
    /// validators count `null` as absent); the chat validator refuses a
    /// disagreement before a lane exists.
    pub(crate) fn from_body(
        api: &'static str,
        body: &serde_json::Value,
        budget: Option<u64>,
    ) -> Self {
        let max_tokens = budget.or_else(|| {
            body.get("max_tokens")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    body.get("max_completion_tokens")
                        .and_then(serde_json::Value::as_u64)
                })
        });
        let tool_choice = match body.get("tool_choice") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(kind)) => Some(match kind.as_str() {
                "auto" => "auto",
                "none" => "none",
                "required" => "required",
                _ => "other",
            }),
            Some(serde_json::Value::Object(_)) => Some("function"),
            Some(_) => None,
        };
        let stop_sequences = match body.get("stop") {
            Some(serde_json::Value::String(_)) => 1,
            Some(serde_json::Value::Array(items)) => u32::try_from(items.len()).unwrap_or(u32::MAX),
            _ => 0,
        };
        Self {
            api,
            max_tokens,
            stream: body
                .get("stream")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            ignore_eos: body
                .get("ignore_eos")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            temperature: body.get("temperature").and_then(serde_json::Value::as_f64),
            top_p: body.get("top_p").and_then(serde_json::Value::as_f64),
            top_k: body.get("top_k").and_then(serde_json::Value::as_i64),
            min_p: body.get("min_p").and_then(serde_json::Value::as_f64),
            repetition_penalty: body
                .get("repetition_penalty")
                .and_then(serde_json::Value::as_f64),
            presence_penalty: body
                .get("presence_penalty")
                .and_then(serde_json::Value::as_f64),
            frequency_penalty: body
                .get("frequency_penalty")
                .and_then(serde_json::Value::as_f64),
            seed: body.get("seed").and_then(serde_json::Value::as_u64),
            tools_declared: body
                .get("tools")
                .and_then(serde_json::Value::as_array)
                .and_then(|tools| u32::try_from(tools.len()).ok())
                .unwrap_or(0),
            tool_choice,
            thinking: thinking_requested(body),
            stop_sequences,
        }
    }
}

/// Whether the request's own thinking controls enable reasoning.
///
/// The renderer resolves the boot default and this package's template on top,
/// so this is the request's half of that answer: `thinking_mode` wins, then an
/// explicit boolean in any spelling, then a declared effort (which enables
/// thinking except for the legacy templates' `none`). Validation has already
/// refused conflicting or wrongly typed controls before a lane exists, so this
/// reads them without allocating or re-reporting an error.
fn thinking_requested(body: &serde_json::Value) -> bool {
    let kwargs = body.get("chat_template_kwargs");
    if let Some(mode) = kwargs
        .and_then(|kwargs| kwargs.get("thinking_mode"))
        .and_then(serde_json::Value::as_str)
    {
        return mode == "thinking";
    }
    let two_spellings = |name: &str| {
        body.get(name)
            .or_else(|| kwargs.and_then(|kwargs| kwargs.get(name)))
    };
    for name in ["thinking", "enable_thinking"] {
        if let Some(value) = two_spellings(name) {
            if let Some(enabled) = value.as_bool() {
                return enabled;
            }
            if name == "thinking" {
                if let Some(kind) = value.get("type").and_then(serde_json::Value::as_str) {
                    return kind == "enabled";
                }
            }
        }
    }
    two_spellings("reasoning_effort").is_some_and(|effort| match effort {
        // `off` is the legacy templates' alias for `none`: both disable
        // thinking (`legacy_effort_level` maps either to no effort).
        serde_json::Value::String(text) => !matches!(text.as_str(), "none" | "off" | "0"),
        serde_json::Value::Number(_) => true,
        _ => false,
    })
}

/// The request-side facts the JSONL log reports beside the shared counts.
///
/// Kept out of the `[ request ]` line so its frozen text and its unit fixture
/// do not change; a boot with `--request-log` off never reads these beyond
/// leaving the defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RequestExtras<'a> {
    pub(crate) model: &'a str,
    /// The agent's session header, when it sent one.
    pub(crate) session: Option<&'a str>,
    /// Reasoning tokens inside `completion_tokens`; 0 when the protocol does
    /// not report them.
    pub(crate) reasoning: u64,
    /// Generation requests active on this rank when this one was admitted
    /// (excluding itself).
    pub(crate) lanes_at_admission: u16,
    /// Generation requests active at publication, including this one.
    pub(crate) lanes_at_finish: u16,
    pub(crate) tool_calls: u32,
    pub(crate) tool_calls_parsed: u32,
    pub(crate) status: u16,
    /// `None` for an ordinary success. A fatal class names a failed/cut turn;
    /// `tool_frame_unstructured_as_text`, `tool_frame_undeclared_as_text`,
    /// `native_tool_malformed` and `native_tool_capped` name a model
    /// tool-call mistake the turn passed
    /// through with a normal 200 answer (`docs/997` §2).
    pub(crate) error_class: Option<&'a str>,
    pub(crate) stream_cut: bool,
    /// The failure bundle this turn wrote, by file name; `None` when none was.
    pub(crate) failure_bundle: Option<&'a str>,
    /// What the client was sent on a turn whose native tool frame failed:
    ///
    /// * `text_with_frames` - the raw text, whose frame markers the client can
    ///   see, with a normal finish and no call;
    /// * `text` - a text answer that carries no frame marker (a cap before the
    ///   frame, a frame the parser did not quote);
    /// * `calls` - the parsed call(s), with the anomaly named;
    /// * `error` - a typed terminal refusal, no body.
    ///
    /// `None` for a turn that failed no frame.
    pub(crate) frame_outcome: Option<&'a str>,
    /// Native tool-frame opening markers in the assistant content the client
    /// received. Counts only, like every other log field.
    pub(crate) frame_markers: u32,
    /// What the request asked for, flattened into the JSONL record's top level.
    pub(crate) shape: RequestShape,
    /// Whether this request restored a prompt at the previous reply's exact
    /// end under `--exact-continue`. Request-side only; the `[ request ]`
    /// line does not carry it.
    pub(crate) reply_continue_hit: bool,
    /// Dual-mode execution mode (`narrow`, `wide`, `narrow_to_wide`,
    /// `wide_to_narrow`), or `None` when dual-mode is inactive.
    pub(crate) exec_mode: Option<&'static str>,
    /// Where `cached_tokens` came from (`local`, `peer_p2p`, `host_tier`, or `none`).
    pub(crate) prefix_source: &'static str,
    /// Why this turn did not reuse the longest available prefix, or `None`.
    pub(crate) prefix_miss_reason: Option<&'static str>,
    /// Longest matching prefix checkpoint (in tokens) held on any sibling DP
    /// rank at admission when `prefilled_tokens > 0` under dual-mode.
    pub(crate) peer_best_tokens: Option<u64>,
    /// Sibling DP rank holding `peer_best_tokens`, when `peer_best_tokens > 0`.
    pub(crate) peer_best_rank: Option<usize>,
}

impl<'a> RequestExtras<'a> {
    /// An answered request with no extra facts (the historical tests).
    pub(crate) fn answered(model: &'a str) -> Self {
        Self {
            model,
            session: None,
            reasoning: 0,
            lanes_at_admission: 0,
            lanes_at_finish: 0,
            tool_calls: 0,
            tool_calls_parsed: 0,
            status: 200,
            error_class: None,
            stream_cut: false,
            failure_bundle: None,
            frame_outcome: None,
            frame_markers: 0,
            shape: RequestShape::default(),
            reply_continue_hit: false,
            exec_mode: None,
            prefix_source: "none",
            prefix_miss_reason: None,
            peer_best_tokens: None,
            peer_best_rank: None,
        }
    }
}

/// The failure join a finished turn publishes to the request log.
///
/// `failure_bundle` is the written bundle's file name, `frame_outcome` what
/// the client was sent on a failed native frame, and `frame_markers` the
/// opening markers in the assistant content. All three are `None`/0 for a turn
/// that failed no frame, which is why the reply seams pass `Default`.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FrameFacts<'a> {
    pub(crate) failure_bundle: Option<&'a str>,
    pub(crate) frame_outcome: Option<&'a str>,
    pub(crate) frame_markers: u32,
}

/// One finished request's server-side numbers.
///
/// This is the single record the `[ request ]` line and the per-request
/// `/metrics` histograms are both derived from, so a scrape and the log cannot
/// report different numbers for the same request. Counts are tokens, durations
/// are microseconds, and every field is rank-local: the four ranks agree on the
/// counts and not on the clocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RequestRecord<'a> {
    pub(crate) rank: usize,
    /// The public envelope's ID, or the engine ID for an API without one.
    pub(crate) id: &'a str,
    pub(crate) prompt: u64,
    /// Prompt tokens restored from the session cache.
    pub(crate) cached: u64,
    /// Prompt tokens actually prefilled (`prompt - cached`).
    pub(crate) prefill: u64,
    /// Wall time of the whole prefill ladder, from its first rung's start.
    /// `prefill_measured` says whether this path actually sampled that span:
    /// zero alone cannot distinguish a sub-microsecond prefill from a path
    /// that never measured one.
    pub(crate) prefill_us: u64,
    pub(crate) prefill_measured: bool,
    pub(crate) join_runnable: usize,
    /// Arrival to admission: time spent queued behind an earlier wave.
    pub(crate) queue_us: u64,
    /// Admission to the first published token. The client-visible first-token
    /// wait is `queue_us + ttft_us`. `ttft_measured` is the first-token clock's
    /// presence, not a claim inferred from output length.
    pub(crate) ttft_us: u64,
    pub(crate) ttft_measured: bool,
    /// Admission to the first published answer-content byte, on the same clock
    /// as `ttft_us`. A reasoning preamble publishes tokens before the answer,
    /// so this can be later than `ttft_us`; `0` means it was not measured.
    /// The `[ request ]` line deliberately does not print it.
    pub(crate) first_content_us: u64,
    pub(crate) first_content_measured: bool,
    pub(crate) out: u64,
    /// First to last published token. The first token is the TTFT, so the
    /// decode rate is `(out - 1) / decode_us`.
    pub(crate) decode_us: u64,
    /// Dense step widths this request ran in; `0` when it never decoded.
    pub(crate) width_min: u16,
    pub(crate) width_max: u16,
    /// Decode steps this request ran degraded by the decode-stage vote, and
    /// the last one's reason (`None` with zero steps).
    pub(crate) gate_degrades: u32,
    pub(crate) gate_degrade_reason: Option<crate::rank_group::DegradeReason>,
    pub(crate) finish: &'a str,
    /// The JSONL log's request-side facts. Defaults keep a hand-built record
    /// (a unit fixture) complete and harmless with the log off.
    pub(crate) extras: RequestExtras<'a>,
    /// Whether this request is the boot self-test's internal traffic. The
    /// line is still written (the boot log is the diagnostic), but it names
    /// the origin so a reader can exclude it; the JSONL log is suppressed for
    /// the whole window instead.
    pub(crate) internal: bool,
}

impl RequestRecord<'_> {
    /// Decode throughput, tokens per second after the first token. `None` when
    /// the request published no second token or the clock did not advance.
    pub(crate) fn decode_tokens_per_second(&self) -> Option<f64> {
        let decoded = self.out.saturating_sub(1);
        (decoded > 0 && self.decode_us > 0)
            .then(|| decoded as f64 * 1_000_000.0 / self.decode_us as f64)
    }

    /// Prefill throughput, tokens per second over the whole ladder.
    pub(crate) fn prefill_tokens_per_second(&self) -> Option<f64> {
        (self.prefill > 0 && self.prefill_us > 0)
            .then(|| self.prefill as f64 * 1_000_000.0 / self.prefill_us as f64)
    }

    /// The one line per finished request, default on.
    ///
    /// `tools/request-metrics.py` parses this exact text and the unit fixture
    /// pins it: change both together. Every field is a `key value` pair so a
    /// reader can ignore a future field it does not know. A request that ran
    /// a degraded decode step appends `gate_degrades N gate_degrade_reason R`;
    /// every other line is unchanged.
    pub(crate) fn line(&self) -> String {
        let mut line = format!(
            "[ request ] rank {} id {} prompt {} cached {} prefill {} prefill_us {} \
             queue_us {} ttft_us {} out {} decode_us {} widths {}-{} finish {} join_runnable {}",
            self.rank,
            self.id,
            self.prompt,
            self.cached,
            self.prefill,
            self.prefill_us,
            self.queue_us,
            self.ttft_us,
            self.out,
            self.decode_us,
            self.width_min,
            self.width_max,
            self.finish,
            self.join_runnable,
        );
        if let Some(reason) = self.gate_degrade_reason {
            use std::fmt::Write as _;
            let _ = write!(
                line,
                " gate_degrades {} gate_degrade_reason {}",
                self.gate_degrades,
                reason.token()
            );
        }
        if self.internal {
            line.push_str(" internal=self_test");
        }
        line
    }
}

/// Emit one finished request's `[ request ]` line.
///
/// Default on: one line per request is negligible beside the request itself, and
/// the line is the only server-side record of a turn's split. A rank thread
/// keeps its own last line for a test (see [`last_request_line`]).
pub(crate) fn request_done(record: &RequestRecord<'_>) {
    let line = record.line();
    #[cfg(test)]
    last_request_line(|slot| *slot = Some(line.clone()));
    out(format_args!("{line}"));
}

/// The session header a client used, if any.
///
/// `X-Agent-Replay-Session` is the recorder's header, `X-Session-Id` is the
/// generic spelling a harness may send, and `X-DeepSeek-Harness-Session-Id` is
/// the native DeepSeek Harness (`dsh`) session header. Explicit replay/generic
/// headers take precedence over `X-DeepSeek-Harness-Session-Id` so replay
/// proxies can override a captured session id cleanly. All three are only a
/// grouping/reclamation key - no prompt text and no credential.
pub(crate) fn session_header(headers: &str) -> Option<&str> {
    let mut dsh_session = None;
    for line in headers.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        if name.eq_ignore_ascii_case("x-agent-replay-session")
            || name.eq_ignore_ascii_case("x-session-id")
        {
            return Some(value);
        }
        if dsh_session.is_none() && name.eq_ignore_ascii_case("x-deepseek-harness-session-id") {
            dsh_session = Some(value);
        }
    }
    dsh_session
}

/// How many tool calls a finished reply carried.
///
/// The rendered body is the one place all three shapes agree; a partial call
/// cut by the token cap still counts (it was published as a call), and a
/// malformed call is a typed failure with no body to count.
pub(crate) fn reply_tool_calls(resp: &serde_json::Value) -> u32 {
    let message_calls = resp["choices"]
        .as_array()
        .map(|choices| {
            choices
                .iter()
                .map(|choice| {
                    choice["message"]["tool_calls"]
                        .as_array()
                        .map_or(0, |calls| calls.len())
                })
                .sum::<usize>()
        })
        .unwrap_or(0);
    let output_calls = resp["output"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter(|item| item["type"] == "function_call")
                .count()
        })
        .unwrap_or(0);
    u32::try_from(message_calls + output_calls).unwrap_or(u32::MAX)
}

/// Reasoning tokens a finished reply's usage reports, if it does.
pub(crate) fn reply_reasoning_tokens(resp: &serde_json::Value) -> u64 {
    resp["usage"]["completion_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .or_else(|| resp["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64())
        .unwrap_or(0)
}

#[cfg(test)]
thread_local! {
    /// The last `[ request ]` line this thread emitted. A rank runs on its own
    /// thread, so a four-rank test reads each rank's own line.
    static LAST_REQUEST_LINE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn last_request_line<R>(body: impl FnOnce(&mut Option<String>) -> R) -> R {
    LAST_REQUEST_LINE.with(|slot| body(&mut slot.borrow_mut()))
}

/// Take the last `[ request ]` line this thread emitted, if any.
#[cfg(test)]
pub(crate) fn take_last_request_line() -> Option<String> {
    last_request_line(Option::take)
}

macro_rules! serve_out {
    ($($arg:tt)*) => {
        $crate::serve_log::out(format_args!($($arg)*))
    };
}

macro_rules! serve_err {
    ($($arg:tt)*) => {
        $crate::serve_log::err(format_args!($($arg)*))
    };
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    const THREADS: usize = 4;
    const PER_THREAD: usize = 2_000;

    /// Child side: real production emit functions, many threads, both streams.
    fn child_body() {
        serve_out!("F2-BEGIN");
        let mut handles = Vec::new();
        for thread in 0..THREADS {
            handles.push(std::thread::spawn(move || {
                for index in 0..PER_THREAD {
                    let offset = thread * PER_THREAD + index + 1;
                    super::trace_batch_enqueue(offset as u128);
                }
            }));
        }
        for thread in 0..THREADS {
            handles.push(std::thread::spawn(move || {
                for index in 0..PER_THREAD {
                    super::log_request_rejected(format!(
                        "capacity wait slot={} reason=page_lease_busy ctx={thread}",
                        index % 7
                    ));
                }
            }));
        }
        for handle in handles {
            handle.join().expect("emitter thread");
        }
        serve_out!("F2-END");
    }

    /// The regression that fails at the old head: with `println!`/`eprintln!`
    /// bodies, stderr's piecewise writes split the enqueue lines and the
    /// line-anchored gate parser loses them.  The child is the crate's own test
    /// binary, so this exercises the production emitters, not a copy.
    #[test]
    fn concurrent_rejections_do_not_break_enqueue_lines() {
        if std::env::var_os("EMBER_SERVE_LOG_ATOMICITY_CHILD").is_some() {
            child_body();
            return;
        }

        let (mut reader, writer) = UnixStream::pair().expect("socket pair");
        let writer_err = writer.try_clone().expect("clone write end");
        let mut command = std::process::Command::new(std::env::current_exe().expect("test exe"));
        command
            .args([
                "--exact",
                "serve_log::tests::concurrent_rejections_do_not_break_enqueue_lines",
                "--nocapture",
            ])
            .env("EMBER_SERVE_LOG_ATOMICITY_CHILD", "1")
            .env("EMBER_TRACE_BATCH", "1")
            .stdout(std::process::Stdio::from(OwnedFd::from(writer)))
            .stderr(std::process::Stdio::from(OwnedFd::from(writer_err)));
        let mut child = command.spawn().expect("spawn test child");
        // The parent must not keep a write end: read_to_end needs EOF.
        drop(command);

        reader
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("read timeout");
        let mut data = Vec::new();
        reader.read_to_end(&mut data).expect("drain child output");
        let status = child.wait().expect("wait for test child");
        assert!(status.success(), "test child failed: {status}");

        let text = String::from_utf8_lossy(&data);
        let begin = text.find("F2-BEGIN\n").expect("F2-BEGIN sentinel");
        let end = text.find("F2-END\n").expect("F2-END sentinel");
        let body = &text[begin + "F2-BEGIN\n".len()..end];

        let mut enqueues = 0;
        let mut anchored = 0;
        let mut warnings = 0;
        let mut offsets = Vec::new();
        let mut bad = Vec::new();
        for line in body.split('\n') {
            if line.contains("[ batch ] enqueue offset_us") {
                enqueues += 1;
                let ok = line
                    .strip_prefix("[ batch ] enqueue offset_us ")
                    .is_some_and(|rest| {
                        !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit())
                    });
                if ok {
                    anchored += 1;
                    offsets.push(
                        line.strip_prefix("[ batch ] enqueue offset_us ")
                            .expect("anchored prefix")
                            .parse::<u128>()
                            .expect("numeric enqueue offset"),
                    );
                } else if bad.len() < 5 {
                    bad.push(line.to_string());
                }
            }
            if line.starts_with("[  warn  ] request rejected: ") {
                warnings += 1;
                assert!(
                    !line.contains("[ batch ]"),
                    "a rejection line swallowed an enqueue line: {line}"
                );
            }
        }

        let expected = THREADS * PER_THREAD;
        assert_eq!(enqueues, expected, "enqueue lines lost or duplicated");
        assert_eq!(anchored, enqueues, "merged enqueue lines: {bad:#?}");
        assert_eq!(offsets.len(), expected, "enqueue offsets lost");
        let mut unique = offsets.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), expected, "duplicate enqueue offsets");
        assert_eq!(unique.first(), Some(&1), "first enqueue offset");
        assert_eq!(
            unique.last(),
            Some(&(expected as u128)),
            "last enqueue offset"
        );
        assert_eq!(warnings, expected, "rejection lines lost or duplicated");
    }

    /// The step trace is a new observable only when `EMBER_TRACE_BATCH` is on:
    /// the default boot must not gain a line.  The child is the crate's own
    /// test binary, so it runs the production emitter and format string.
    #[test]
    fn the_step_trace_is_silent_without_the_switch() {
        if std::env::var_os("EMBER_STEP_TRACE_CHILD").is_some() {
            super::trace_dense_step(0, 7, 3, 2, 1_234);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let run = |trace: bool| {
            let mut command = std::process::Command::new(&exe);
            command
                .args([
                    "--exact",
                    "serve_log::tests::the_step_trace_is_silent_without_the_switch",
                    "--nocapture",
                ])
                .env("EMBER_STEP_TRACE_CHILD", "1")
                .env_remove("EMBER_TRACE_BATCH");
            if trace {
                command.env("EMBER_TRACE_BATCH", "1");
            }
            command.output().expect("test child")
        };
        let quiet = run(false);
        assert!(quiet.status.success());
        let text = String::from_utf8_lossy(&quiet.stdout);
        assert!(
            !text.contains("[ step ]"),
            "the default path emitted a step trace: {text}"
        );
        let loud = run(true);
        assert!(loud.status.success());
        let text = String::from_utf8_lossy(&loud.stdout);
        assert!(
            text.contains("[ step ] rank 0 wave 7 step 3 lanes 2 us 1234"),
            "the traced path did not emit the step line: {text}"
        );
    }

    /// The light round switch enables the `[ round ]` line but not the batch
    /// trace: the child checks the resolved switches and the step emitter.
    /// Before the light flag existed `WorldRoundTrace::from_env` was `None`
    /// here, so the regression fails on the old switch logic.
    #[test]
    fn the_light_round_switch_does_not_enable_the_batch_trace() {
        if std::env::var_os("EMBER_LIGHT_ROUND_CHILD").is_some() {
            assert!(
                !super::trace_batch_enabled(),
                "EMBER_TRACE_ROUND must not enable the batch trace"
            );
            assert!(
                crate::serve::WorldRoundTrace::from_env().is_some(),
                "EMBER_TRACE_ROUND must enable the round line"
            );
            super::trace_dense_step(0, 7, 3, 2, 1234);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let output = std::process::Command::new(&exe)
            .args([
                "--exact",
                "serve_log::tests::the_light_round_switch_does_not_enable_the_batch_trace",
                "--nocapture",
            ])
            .env("EMBER_LIGHT_ROUND_CHILD", "1")
            .env("EMBER_TRACE_ROUND", "1")
            .env_remove("EMBER_TRACE_BATCH")
            .output()
            .expect("test child");
        assert!(
            output.status.success(),
            "test child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            !text.contains("[ step ]"),
            "the light round switch emitted a batch step line: {text}"
        );
    }

    /// The session-cache lines are new observables only when
    /// `EMBER_TRACE_PLAN` is on: the default boot must not gain a line, and
    /// the exact field order is the contract `tools/replay-anatomy.py` reads.
    /// The child runs the production emitters and format strings.
    #[test]
    fn the_session_cache_trace_is_silent_without_the_switch() {
        if std::env::var_os("EMBER_SESSION_TRACE_CHILD").is_some() {
            super::trace_store_suppressed(0, 7, 9, "equal_span");
            super::trace_world_miss(0, 7, 3, 1);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let run = |trace: bool| {
            let mut command = std::process::Command::new(&exe);
            command
                .args([
                    "--exact",
                    "serve_log::tests::the_session_cache_trace_is_silent_without_the_switch",
                    "--nocapture",
                ])
                .env("EMBER_SESSION_TRACE_CHILD", "1")
                .env_remove("EMBER_TRACE_PLAN");
            if trace {
                command.env("EMBER_TRACE_PLAN", "1");
            }
            command.output().expect("test child")
        };
        let quiet = run(false);
        assert!(quiet.status.success());
        let text = String::from_utf8_lossy(&quiet.stdout);
        assert!(
            !text.contains("[ store ]") && !text.contains("[ session ] rank"),
            "the default path emitted a session trace: {text}"
        );
        let loud = run(true);
        assert!(loud.status.success());
        let text = String::from_utf8_lossy(&loud.stdout);
        assert!(
            text.contains("[ store ] rank 0 wave 7 snapshot 9 suppressed reason equal_span"),
            "the traced path did not emit the store line: {text}"
        );
        assert!(
            text.contains("[ session ] rank 0 wave 7 slot 3 world miss total 1"),
            "the traced path did not emit the world-miss line: {text}"
        );
    }

    #[test]
    fn request_shape_records_counts_and_flags_never_text() {
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "do not log me"}],
            "max_tokens": 16,
            "stream": true,
            "ignore_eos": true,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": -1,
            "min_p": 0.05,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "seed": 42,
            "tools": [
                {"type": "function", "function": {"name": "a"}},
                {"type": "function", "function": {"name": "b"}},
            ],
            "tool_choice": {"type": "function", "function": {"name": "a"}},
            "stop": ["END", "STOP"],
            "thinking": {"type": "enabled"},
        });
        let shape = super::RequestShape::from_body("openai-chat", &body, None);
        assert_eq!(shape.api, "openai-chat");
        assert_eq!(shape.max_tokens, Some(16));
        assert!(shape.stream);
        assert!(shape.ignore_eos);
        assert_eq!(shape.temperature, Some(0.2));
        assert_eq!(shape.top_p, Some(0.9));
        assert_eq!(shape.top_k, Some(-1));
        assert_eq!(shape.min_p, Some(0.05));
        assert_eq!(shape.repetition_penalty, Some(1.05));
        assert_eq!(shape.presence_penalty, Some(0.1));
        assert_eq!(shape.frequency_penalty, Some(0.2));
        assert_eq!(shape.seed, Some(42));
        assert_eq!(shape.tools_declared, 2);
        assert_eq!(shape.tool_choice, Some("function"));
        assert!(shape.thinking);
        assert_eq!(shape.stop_sequences, 2);
        let json = serde_json::to_value(shape).expect("shape serializes");
        let object = json.as_object().expect("shape is an object");
        for key in [
            "api",
            "max_tokens",
            "stream",
            "ignore_eos",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "tools_declared",
            "tool_choice",
            "thinking",
            "stop_sequences",
        ] {
            assert!(object.contains_key(key), "missing {key}: {json}");
        }
        assert!(
            !json.to_string().contains("do not log me"),
            "the shape must carry no prompt text: {json}"
        );
    }

    #[test]
    fn request_shape_reads_the_alias_and_reports_absent_as_null() {
        let alias = serde_json::json!({
            "max_completion_tokens": 9,
            "stop": "END",
            "tool_choice": "auto",
            "thinking": {"type": "disabled"},
        });
        let shape = super::RequestShape::from_body("openai-chat", &alias, None);
        assert_eq!(shape.max_tokens, Some(9));
        assert_eq!(shape.stop_sequences, 1);
        assert_eq!(shape.tool_choice, Some("auto"));
        assert!(!shape.thinking);

        let absent = super::RequestShape::from_body("completions", &serde_json::json!({}), None);
        assert_eq!(absent.max_tokens, None);
        assert_eq!(absent.temperature, None);
        assert_eq!(absent.top_p, None);
        assert_eq!(absent.top_k, None);
        assert_eq!(absent.min_p, None);
        assert_eq!(absent.repetition_penalty, None);
        assert_eq!(absent.presence_penalty, None);
        assert_eq!(absent.frequency_penalty, None);
        assert_eq!(absent.seed, None);
        assert!(!absent.stream);
        assert_eq!(absent.tools_declared, 0);
        assert_eq!(absent.tool_choice, None);
        assert_eq!(absent.stop_sequences, 0);
        assert!(!absent.thinking);

        // A present `null` is absent to the validators, so it must not shadow
        // the alias the served budget reads.
        let null_then_alias = serde_json::json!({
            "max_tokens": null,
            "max_completion_tokens": 100,
        });
        let shape = super::RequestShape::from_body("openai-chat", &null_then_alias, None);
        assert_eq!(shape.max_tokens, Some(100));
        let null_only = super::RequestShape::from_body(
            "openai-chat",
            &serde_json::json!({"max_tokens": null}),
            None,
        );
        assert_eq!(null_only.max_tokens, None);

        // `off` is the legacy alias that disables thinking, like `none`.
        let off = super::RequestShape::from_body(
            "openai-chat",
            &serde_json::json!({"reasoning_effort": "off"}),
            None,
        );
        assert!(!off.thinking, "reasoning_effort off disables thinking");
        let none = super::RequestShape::from_body(
            "openai-chat",
            &serde_json::json!({"reasoning_effort": "none"}),
            None,
        );
        assert!(!none.thinking, "reasoning_effort none disables thinking");
        let high = super::RequestShape::from_body(
            "openai-chat",
            &serde_json::json!({"reasoning_effort": "high"}),
            None,
        );
        assert!(high.thinking, "reasoning_effort high enables thinking");

        // A zero-budget route omits `max_tokens` from its canonical body; the
        // caller passes the requested value so the record keeps the 0.
        let zero = super::RequestShape::from_body(
            "completions",
            &serde_json::json!({"stream": false}),
            Some(0),
        );
        assert_eq!(zero.max_tokens, Some(0));
    }

    #[test]
    fn format_sampling_boot_line_distinguishes_declared_ranges_and_fallback() {
        use ember_core::manifest::{Sampling, SamplingRange, SamplingRanges};
        use ember_core::SamplingPolicy;

        let dsv41 = SamplingPolicy::package(Sampling {
            seed: 0,
            temperature: 1.0,
            top_k: -1,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: SamplingRanges {
                temperature: Some(SamplingRange {
                    min: 0.01,
                    max: 2.0,
                }),
                repetition_penalty: Some(SamplingRange { min: 1.0, max: 1.1 }),
                ..SamplingRanges::default()
            },
        });
        assert_eq!(
            super::format_sampling_boot_line(&dsv41, false),
            "[    OK    ] Sampling.  declared · T=1 top_p=1 top_k=-1 min_p=0 rep=1 pres=0 freq=0 seed=0 · ranges T=0.01..=2 rep=1..=1.1"
        );
        assert!(super::format_sampling_boot_line(&dsv41, true).ends_with(" · --greedy"));

        let pinned = SamplingPolicy::package(Sampling {
            top_k: -1,
            top_p: 1.0,
            ..Sampling::default()
        });
        assert!(super::format_sampling_boot_line(&pinned, false).ends_with(" · ranges all-pinned"));

        let fallback = SamplingPolicy::fallback(Sampling {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            ..Sampling::default()
        });
        assert_eq!(
            super::format_sampling_boot_line(&fallback, false),
            "[    OK    ] Sampling.  fallback · T=0.7 top_p=0.95 top_k=20 min_p=0 rep=1 pres=0 freq=0 seed=0 · unpinned"
        );
    }

    /// CPU cost of the shape read. Not part of the default suite: run
    /// `cargo test --release -p ember-cli --bin ember request_shape_cost --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn request_shape_cost() {
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "stream": false,
            "temperature": 0.7,
            "top_p": 0.95,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "tool_choice": "auto",
            "stop": ["END"],
            "thinking": {"type": "enabled"},
        });
        let rounds = 1_000_000u32;
        let start = std::time::Instant::now();
        let mut acc = 0u64;
        for _ in 0..rounds {
            let shape = super::RequestShape::from_body("openai-chat", &body, None);
            acc = acc.wrapping_add(shape.max_tokens.unwrap_or(0) + u64::from(shape.tools_declared));
        }
        let ns = start.elapsed().as_nanos() as f64 / f64::from(rounds);
        println!("request_shape_cost {ns:.1} ns/request (acc {acc})");
    }

    #[test]
    fn api_name_names_every_generation_route() {
        assert_eq!(super::api_name("/v1/chat/completions"), "openai-chat");
        assert_eq!(super::api_name("/chat/completions?x=1"), "openai-chat");
        assert_eq!(super::api_name("/v1/messages"), "anthropic-messages");
        assert_eq!(
            super::api_name("/anthropic/v1/messages"),
            "anthropic-messages"
        );
        assert_eq!(super::api_name("/v1/completions"), "completions");
        assert_eq!(super::api_name("/v1/responses"), "openai-responses");
        assert_eq!(super::api_name("/api/chat"), "ollama");
        assert_eq!(super::api_name("/api/generate"), "ollama");
    }

    #[test]
    fn session_header_accepts_dsh_fallback_and_preserves_replay_precedence() {
        assert_eq!(
            super::session_header("x-deepseek-harness-session-id: dsh-42\r\n"),
            Some("dsh-42")
        );
        assert_eq!(
            super::session_header(
                "x-deepseek-harness-session-id: dsh-42\r\nX-Session-Id: gen-1\r\n"
            ),
            Some("gen-1")
        );
        assert_eq!(
            super::session_header(
                "x-deepseek-harness-session-id: dsh-42\r\nX-Agent-Replay-Session: replay-7\r\n"
            ),
            Some("replay-7")
        );
        assert_eq!(
            super::session_header("x-deepseek-harness-session-id:   \r\n"),
            None
        );
    }
}
