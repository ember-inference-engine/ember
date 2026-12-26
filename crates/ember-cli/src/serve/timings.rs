//! Opt-in per-request server-side timing telemetry (`timings`, parity with
//! `inference#1002`, Refs #2334).
//!
//! Strictly Class A opt-in: omitted by default so OpenAI buffered JSON bodies
//! and SSE chunk streams remain byte-for-byte identical unless the caller
//! requests timings via JSON (`"timings": true` or `"include_timings": true`)
//! or the `X-Ember-Timings: 1` / `X-Ember-Timings: true` HTTP header.
//!
//! Populated entirely from existing [`RequestTiming`] and [`LaneTiming`] clocks
//! already maintained on every request, adding zero extra syscalls or GPU
//! synchronization on either the default or opt-in path.

use std::time::Instant;

use serde::Serialize;

use super::{ChatInput, LaneTiming, RequestTiming};

/// HTTP request header enabling server-side `timings` without altering the
/// client's JSON body (`1`, `true`, `yes`, or `on`, case-insensitive).
pub(crate) const TIMINGS_HEADER: &str = "x-ember-timings";

/// Validate optional top-level `"timings"` and `"include_timings"` JSON fields.
/// Absent or `null` values are neutral; non-booleans return a clear error.
pub(crate) fn validate_timings_json(req: &serde_json::Value) -> Result<(), String> {
    for key in ["timings", "include_timings"] {
        if let Some(value) = req.get(key) {
            if !value.is_null() && !value.is_boolean() {
                return Err(format!("{key} must be a boolean"));
            }
        }
    }
    Ok(())
}

/// Whether the JSON request body opted into per-request server-side `timings`.
pub(crate) fn request_include_timings(req: &serde_json::Value) -> bool {
    req.get("timings").and_then(serde_json::Value::as_bool) == Some(true)
        || req
            .get("include_timings")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
}

/// Carry `"timings"` / `"include_timings"` onto a canonical chat body built
/// from a non-chat protocol route (e.g. `/v1/completions`).
pub(crate) fn carry_include_timings(src: &serde_json::Value, dst: &mut serde_json::Value) {
    if let Some(dst_obj) = dst.as_object_mut() {
        for key in ["timings", "include_timings"] {
            if let Some(value) = src.get(key) {
                if !value.is_null() {
                    dst_obj.insert(key.to_string(), value.clone());
                }
            }
        }
    }
}

/// Parse the optional `X-Ember-Timings` HTTP request header.
pub(crate) fn parse_timings_header(headers: &str) -> bool {
    let Some(raw) = super::header_value(headers, TIMINGS_HEADER) else {
        return false;
    };
    let trimmed = raw.trim();
    trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Apply `X-Ember-Timings` onto a prepared [`ChatInput`].
pub(crate) fn apply_header_timings(input: &mut ChatInput, headers: &str) {
    if parse_timings_header(headers) {
        input.include_timings = true;
    }
}

/// Per-request server-side latency & throughput breakdown surfaced under
/// top-level `"timings"` when opted in.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RequestTimings {
    /// Prompt tokens restored from prefix/session cache (`<= prompt_total_n`).
    pub(crate) cache_n: u64,
    /// Prompt tokens actually evaluated (prefilled) on this request.
    pub(crate) prompt_n: u64,
    /// Total prompt token count (`cache_n + prompt_n`).
    pub(crate) prompt_total_n: u64,
    /// Generated completion token count.
    pub(crate) predicted_n: u64,
    /// Wall time spent queued before prefill/execution started (ms).
    pub(crate) queue_ms: f64,
    /// Measured prefill wall time (ms).
    pub(crate) prompt_ms: f64,
    /// Average milliseconds per evaluated prompt token (`prompt_ms / prompt_n`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_per_token_ms: Option<f64>,
    /// Evaluated prompt throughput (`prompt_n * 1000 / prompt_ms`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_per_second: Option<f64>,
    /// Decode wall time from first published token to final token (ms).
    pub(crate) predicted_ms: f64,
    /// Average milliseconds per decode interval (`predicted_ms / intervals`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) predicted_per_token_ms: Option<f64>,
    /// Decode throughput in tokens/sec (`intervals * 1000 / predicted_ms`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) predicted_per_second: Option<f64>,
    /// Server-side time to first published token from arrival/start (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ttft_ms: Option<f64>,
    /// Server-side time to first answer-content byte (after reasoning preamble, ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) first_content_ms: Option<f64>,
    /// Total server-side request latency from arrival/start to completion (ms).
    pub(crate) total_ms: f64,
    /// Median inter-token latency across published decode intervals (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) itl_p50_ms: Option<f64>,
    /// 99th-percentile inter-token latency across published decode intervals (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) itl_p99_ms: Option<f64>,
}

fn finite_nonneg(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn rate_opt(tokens: u64, ms: f64) -> (Option<f64>, Option<f64>) {
    if tokens == 0 || !ms.is_finite() || ms <= 0.0 {
        return (None, None);
    }
    let per_tok = ms / tokens as f64;
    let tps = (tokens as f64) * 1000.0 / ms;
    (
        per_tok.is_finite().then_some(per_tok),
        tps.is_finite().then_some(tps),
    )
}

fn nearest_rank_quantile(samples: &[f64], q: f64) -> Option<f64> {
    let mut finite: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let idx = ((finite.len() as f64 * q).ceil() as usize)
        .saturating_sub(1)
        .min(finite.len() - 1);
    Some(finite[idx])
}

impl RequestTimings {
    /// Compute the opt-in `timings` block from existing per-request and lane
    /// clocks. Never triggers additional syscalls or synchronization.
    pub(crate) fn from_parts(
        per_request: &RequestTiming,
        timing: &LaneTiming,
        started: Instant,
        finished: Instant,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
    ) -> Self {
        let cache_n = cached_tokens.min(prompt_tokens);
        let prompt_n = prompt_tokens.saturating_sub(cache_n);
        let origin = per_request.enqueued_at.unwrap_or(started);
        let exec_start = per_request.prefill_started.unwrap_or(started);
        let queue_ms = match per_request.enqueued_at {
            Some(enq) => {
                finite_nonneg(exec_start.saturating_duration_since(enq).as_secs_f64() * 1000.0)
            }
            None => 0.0,
        };
        let total_ms =
            finite_nonneg(finished.saturating_duration_since(origin).as_secs_f64() * 1000.0);
        let ttft_ms = timing.first.map(|first| {
            finite_nonneg(first.saturating_duration_since(origin).as_secs_f64() * 1000.0)
        });
        let first_content_ms = timing
            .first_content
            .map(|fc| finite_nonneg(fc.saturating_duration_since(origin).as_secs_f64() * 1000.0));
        let prompt_ms = if per_request.prefill_measured {
            finite_nonneg(per_request.prefill_us as f64 / 1000.0)
        } else if prompt_n > 0 {
            timing.first.map_or(0.0, |first| {
                finite_nonneg(first.saturating_duration_since(exec_start).as_secs_f64() * 1000.0)
            })
        } else {
            0.0
        };
        let (prompt_per_token_ms, prompt_per_second) = rate_opt(prompt_n, prompt_ms);

        let predicted_ms = match (timing.first, timing.last) {
            (Some(first), Some(last)) if last > first => {
                finite_nonneg(last.saturating_duration_since(first).as_secs_f64() * 1000.0)
            }
            (Some(first), _) if completion_tokens > 0 => {
                finite_nonneg(finished.saturating_duration_since(first).as_secs_f64() * 1000.0)
            }
            _ => 0.0,
        };
        // Inter-token decode intervals: token 0 is attributed to TTFT/prefill,
        // so `completion_tokens - 1` intervals span `first..last`. For a
        // single-token reply, only report a rate if decode time was nonzero.
        let decode_units = if completion_tokens > 1 {
            completion_tokens - 1
        } else {
            completion_tokens
        };
        let (predicted_per_token_ms, predicted_per_second) = rate_opt(decode_units, predicted_ms);
        let itl_p50_ms = nearest_rank_quantile(&timing.itl_ms, 0.50);
        let itl_p99_ms = nearest_rank_quantile(&timing.itl_ms, 0.99);

        Self {
            cache_n,
            prompt_n,
            prompt_total_n: prompt_tokens,
            predicted_n: completion_tokens,
            queue_ms,
            prompt_ms,
            prompt_per_token_ms,
            prompt_per_second,
            predicted_ms,
            predicted_per_token_ms,
            predicted_per_second,
            ttft_ms,
            first_content_ms,
            total_ms,
            itl_p50_ms,
            itl_p99_ms,
        }
    }
}

/// Attach `"timings"` as a top-level field on a JSON object response.
pub(crate) fn attach_request_timings(resp: &mut serde_json::Value, timings: &RequestTimings) {
    if let Some(obj) = resp.as_object_mut() {
        if let Ok(val) = serde_json::to_value(timings) {
            obj.insert("timings".to_string(), val);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::serve::wire::{
        serialize_chat_reply_body_with_logprobs, write_completions_tail,
        write_completions_tail_with_timings, write_sse_tail_into, write_zero_completion_stream,
        write_zero_completion_stream_with_timings, ChunkMeta,
    };

    #[test]
    fn timings_controls_parse_validate_and_default_off() {
        assert!(!request_include_timings(&serde_json::json!({})));
        assert!(!request_include_timings(
            &serde_json::json!({"timings": false})
        ));
        assert!(!request_include_timings(
            &serde_json::json!({"include_timings": null})
        ));
        assert!(request_include_timings(
            &serde_json::json!({"timings": true})
        ));
        assert!(request_include_timings(
            &serde_json::json!({"include_timings": true})
        ));

        for bad in [
            serde_json::json!({"timings": "yes"}),
            serde_json::json!({"timings": 1}),
            serde_json::json!({"include_timings": []}),
        ] {
            assert!(validate_timings_json(&bad).is_err(), "{bad}");
            assert!(
                !crate::serve::type_errors(&bad).is_empty(),
                "type_errors must refuse {bad}"
            );
        }

        assert!(parse_timings_header(
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Timings: 1\r\n"
        ));
        assert!(parse_timings_header(
            "POST /v1/chat/completions HTTP/1.1\r\nx-ember-timings: TRUE\r\n"
        ));
        assert!(!parse_timings_header(
            "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Timings: 0\r\n"
        ));
        assert!(!parse_timings_header(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        ));

        let mut dst = serde_json::json!({"messages": []});
        carry_include_timings(&serde_json::json!({"timings": true}), &mut dst);
        assert_eq!(dst["timings"], serde_json::json!(true));
    }

    #[test]
    fn request_timings_computes_queue_prefill_decode_and_itl_quantiles() {
        let enq = Instant::now();
        let prefill_start = enq + Duration::from_millis(12);
        let first_tok = prefill_start + Duration::from_millis(40);
        let first_content = first_tok + Duration::from_millis(20);
        let last_tok = first_tok + Duration::from_millis(100);
        let finished = last_tok + Duration::from_millis(2);

        let per_request = RequestTiming {
            enqueued_at: Some(enq),
            prefill_started: Some(prefill_start),
            prefill_us: 40_000,
            prefill_measured: true,
            ..RequestTiming::default()
        };
        let timing = LaneTiming {
            seen: 11,
            first: Some(first_tok),
            first_content: Some(first_content),
            last: Some(last_tok),
            itl_ms: vec![8.0, 9.0, 10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 11.0, 20.0],
        };

        let out = RequestTimings::from_parts(
            &per_request,
            &timing,
            prefill_start,
            finished,
            1000,
            600,
            11,
        );
        assert_eq!(out.cache_n, 600);
        assert_eq!(out.prompt_n, 400);
        assert_eq!(out.prompt_total_n, 1000);
        assert_eq!(out.predicted_n, 11);
        assert!((out.queue_ms - 12.0).abs() < 1e-6);
        assert!((out.prompt_ms - 40.0).abs() < 1e-6);
        assert!((out.prompt_per_token_ms.unwrap() - 0.1).abs() < 1e-6);
        assert!((out.prompt_per_second.unwrap() - 10_000.0).abs() < 1e-3);
        assert!((out.predicted_ms - 100.0).abs() < 1e-6);
        assert!((out.predicted_per_token_ms.unwrap() - 10.0).abs() < 1e-6);
        assert!((out.predicted_per_second.unwrap() - 100.0).abs() < 1e-6);
        assert!((out.ttft_ms.unwrap() - 52.0).abs() < 1e-6);
        assert!((out.first_content_ms.unwrap() - 72.0).abs() < 1e-6);
        assert!((out.total_ms - 154.0).abs() < 1e-6);
        assert_eq!(out.itl_p50_ms, Some(10.0));
        assert_eq!(out.itl_p99_ms, Some(20.0));
    }

    #[test]
    fn default_path_is_byte_identical_and_opt_in_emits_timings_on_buffered_and_sse() {
        let base_resp = serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1_765_000_000u64,
            "model": "dsv41",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
                "logprobs": null
            }],
            "usage": {"prompt_tokens": 16, "completion_tokens": 2, "total_tokens": 18},
            "ember": {"cached_tokens": 8}
        });
        let meta = ChunkMeta {
            id: "chatcmpl-1".to_string(),
            model: "dsv41".to_string(),
            created: 1_765_000_000,
        };

        // 1. Default (no timings): buffered & SSE bodies never contain `"timings"`.
        let default_wire = serialize_chat_reply_body_with_logprobs(&base_resp, None, None);
        assert!(!default_wire.contains("\"timings\""));
        let mut default_sse_no_usage = Vec::new();
        write_sse_tail_into(
            &mut default_sse_no_usage,
            &base_resp,
            &meta,
            true,
            false,
            false,
            false,
        );
        let default_sse_no_usage_str = String::from_utf8(default_sse_no_usage).unwrap();
        assert!(!default_sse_no_usage_str.contains("\"timings\""));

        let mut default_sse_with_usage = Vec::new();
        write_sse_tail_into(
            &mut default_sse_with_usage,
            &base_resp,
            &meta,
            true,
            true,
            false,
            false,
        );
        let default_sse_with_usage_str = String::from_utf8(default_sse_with_usage).unwrap();
        assert!(!default_sse_with_usage_str.contains("\"timings\""));

        // 2. Opt-in timings attached: buffered, SSE without include_usage, and SSE with include_usage.
        let now = Instant::now();
        let timings = RequestTimings::from_parts(
            &RequestTiming {
                prefill_us: 10_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming {
                seen: 2,
                first: Some(now + Duration::from_millis(10)),
                first_content: Some(now + Duration::from_millis(10)),
                last: Some(now + Duration::from_millis(20)),
                itl_ms: vec![10.0],
            },
            now,
            now + Duration::from_millis(20),
            16,
            8,
            2,
        );
        let mut with_timings = base_resp.clone();
        attach_request_timings(&mut with_timings, &timings);

        let opt_wire = serialize_chat_reply_body_with_logprobs(&with_timings, None, None);
        let parsed_buf: serde_json::Value = serde_json::from_str(&opt_wire).unwrap();
        assert_eq!(parsed_buf["timings"]["cache_n"], 8);
        assert_eq!(parsed_buf["timings"]["prompt_n"], 8);
        assert_eq!(parsed_buf["timings"]["predicted_n"], 2);

        let mut sse_no_usage = Vec::new();
        write_sse_tail_into(
            &mut sse_no_usage,
            &with_timings,
            &meta,
            true,
            false,
            false,
            false,
        );
        let sse_no_usage_str = String::from_utf8(sse_no_usage).unwrap();
        assert!(
            sse_no_usage_str.starts_with(&default_sse_no_usage_str),
            "existing finish frame must stay byte-identical before the opt-in timings frame"
        );
        let frames: Vec<serde_json::Value> = sse_no_usage_str
            .split("\n\n")
            .filter_map(|f| f.strip_prefix("data: "))
            .map(|j| serde_json::from_str(j).unwrap())
            .collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1]["choices"], serde_json::json!([]));
        assert_eq!(frames[1]["timings"]["cache_n"], 8);

        let mut sse_with_usage = Vec::new();
        write_sse_tail_into(
            &mut sse_with_usage,
            &with_timings,
            &meta,
            true,
            true,
            false,
            false,
        );
        let sse_with_usage_str = String::from_utf8(sse_with_usage).unwrap();
        let frames_u: Vec<serde_json::Value> = sse_with_usage_str
            .split("\n\n")
            .filter_map(|f| f.strip_prefix("data: "))
            .map(|j| serde_json::from_str(j).unwrap())
            .collect();
        assert_eq!(frames_u.len(), 2);
        assert_eq!(frames_u[1]["usage"]["prompt_tokens"], 16);
        assert_eq!(frames_u[1]["timings"]["prompt_n"], 8);

        // 3. Completions SSE tail: default `None` matches `write_completions_tail` byte-for-byte.
        let usage =
            serde_json::json!({"prompt_tokens": 16, "completion_tokens": 2, "total_tokens": 18});
        let mut comp_default = Vec::new();
        write_completions_tail(&mut comp_default, &meta, &[0], "stop", &usage, false, false);
        let mut comp_none = Vec::new();
        write_completions_tail_with_timings(
            &mut comp_none,
            &meta,
            &[0],
            "stop",
            &usage,
            false,
            false,
            None,
        );
        assert_eq!(comp_default, comp_none);

        let mut comp_with_timings = Vec::new();
        write_completions_tail_with_timings(
            &mut comp_with_timings,
            &meta,
            &[0],
            "stop",
            &usage,
            true,
            false,
            with_timings.get("timings"),
        );
        let comp_str = String::from_utf8(comp_with_timings).unwrap();
        assert!(comp_str.contains("\"timings\":{"), "{comp_str}");
        assert!(comp_str.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn completion_group_timings_is_opt_in_and_aggregates_choices() {
        let now = Instant::now();
        let make_state = |include_timings: bool| crate::serve::CompletionGroupState {
            id: "cmpl-grp".to_string(),
            created: 1_765_000_000,
            model: "dsv41".to_string(),
            streaming: true,
            include_usage: false,
            include_timings,
            continuous_usage_stats: false,
            echo: false,
            started: now,
            first_token: None,
            last_token: None,
            prefill_us: 0,
            prefill_measured: false,
            itl_ms: Vec::new(),
            total: 2,
            finished: 0,
            cancelled: false,
            choices: vec![None; 2],
            prompt_tokens: vec![32],
            cached_tokens: vec![16],
            generated: vec![0; 2],
        };

        let mut off = make_state(false);
        off.set_generated(0, 4);
        off.record_choice(0, "a".to_string(), "stop");
        off.set_generated(1, 5);
        off.record_choice(1, "b".to_string(), "stop");
        let off_body = off.response();
        assert!(off_body.get("timings").is_none());
        let mut off_sse = Vec::new();
        off.finish_stream(&mut off_sse);
        assert_eq!(String::from_utf8(off_sse).unwrap(), "data: [DONE]\n\n");

        let mut on = make_state(true);
        on.set_generated(0, 4);
        on.note_lane_timing(
            true,
            &RequestTiming {
                prefill_us: 12_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming {
                seen: 4,
                first: Some(now + Duration::from_millis(12)),
                first_content: Some(now + Duration::from_millis(12)),
                last: Some(now + Duration::from_millis(42)),
                itl_ms: vec![10.0, 10.0, 10.0],
            },
        );
        on.record_choice(0, "a".to_string(), "stop");
        on.set_generated(1, 5);
        // Sibling choice (`first_choice: false`) must NOT inflate `prompt_ms`
        // for the same prompt position, while still contributing decode clocks.
        on.note_lane_timing(
            false,
            &RequestTiming {
                prefill_us: 8_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming {
                seen: 5,
                first: Some(now + Duration::from_millis(15)),
                first_content: Some(now + Duration::from_millis(15)),
                last: Some(now + Duration::from_millis(55)),
                itl_ms: vec![10.0, 10.0, 10.0, 10.0],
            },
        );
        on.record_choice(1, "b".to_string(), "stop");
        let on_body = on.response();
        assert_eq!(on_body["timings"]["cache_n"], 16);
        assert_eq!(on_body["timings"]["prompt_n"], 16);
        assert_eq!(on_body["timings"]["predicted_n"], 9);
        assert_eq!(on_body["timings"]["prompt_ms"], 12.0);
        assert_eq!(on_body["timings"]["itl_p50_ms"], 10.0);

        // Multi-prompt: each prompt position's `first_choice` lane contributes
        // its prefill time once, matching `prompt_tokens.iter().sum()`.
        let mut two_prompts = make_state(true);
        two_prompts.prompt_tokens = vec![32, 24];
        two_prompts.cached_tokens = vec![16, 4];
        two_prompts.note_lane_timing(
            true,
            &RequestTiming {
                prefill_us: 12_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming::default(),
        );
        two_prompts.note_lane_timing(
            false,
            &RequestTiming {
                prefill_us: 99_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming::default(),
        );
        two_prompts.note_lane_timing(
            true,
            &RequestTiming {
                prefill_us: 8_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming::default(),
        );
        let two_body = two_prompts.response();
        assert_eq!(two_body["timings"]["prompt_n"], 36);
        assert_eq!(two_body["timings"]["prompt_ms"], 20.0);

        let mut on_sse = Vec::new();
        on.finish_stream(&mut on_sse);
        let on_sse_str = String::from_utf8(on_sse).unwrap();
        assert!(on_sse_str.contains("\"timings\":{"), "{on_sse_str}");
        assert!(on_sse_str.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn zero_budget_completion_stream_timings_is_opt_in() {
        let tokenizer = crate::serve::tests::wire_tokenizer();
        let req = crate::serve::completion::completion_plan(
            &tokenizer,
            &serde_json::json!({
                "model": "dsv41",
                "prompt": "hello",
                "max_tokens": 0,
                "stream": true,
                "timings": true,
            }),
        )
        .expect("valid zero-budget request");
        assert!(req.include_timings);

        let mut base = Vec::new();
        write_zero_completion_stream(&mut base, &req, "dsv41", 4).expect("base stream");
        let mut opt_none = Vec::new();
        write_zero_completion_stream_with_timings(&mut opt_none, &req, "dsv41", 4, None)
            .expect("none timings stream");
        assert_eq!(base, opt_none, "None timings must be byte-identical");

        let now = Instant::now();
        let timings = RequestTimings::from_parts(
            &RequestTiming::default(),
            &LaneTiming::default(),
            now,
            now + Duration::from_millis(2),
            4,
            0,
            0,
        );
        let mut with_t = Vec::new();
        write_zero_completion_stream_with_timings(&mut with_t, &req, "dsv41", 4, Some(&timings))
            .expect("timings stream");
        let text = String::from_utf8(with_t).unwrap();
        assert!(text.contains("\"timings\":{"), "{text}");
        assert!(text.contains("\"prompt_total_n\":4"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"));

        // Buffered zero-budget reply also attaches opt-in timings cleanly.
        let mut buffered = crate::serve::completion::completion_zero_reply(&req, "dsv41", 4);
        assert!(buffered.get("timings").is_none());
        attach_request_timings(&mut buffered, &timings);
        assert_eq!(buffered["timings"]["prompt_total_n"], 4);
        assert_eq!(buffered["timings"]["predicted_n"], 0);
    }

    #[test]
    fn chat_group_timings_is_opt_in_and_counts_pioneer_prefill_once() {
        let now = Instant::now();
        let make_group = |include_timings: bool| {
            let mut g = crate::serve::chat_group::ChatGroupState::new(
                "chatcmpl-grp".to_string(),
                1_765_000_000,
                "dsv41".to_string(),
                2,
                32,
                true,
                false,
                false,
            );
            g.include_timings = include_timings;
            g.started = now;
            g.cached_tokens = 16;
            g
        };

        let mut off = make_group(false);
        off.set_generated(0, 3);
        off.record_choice(0, serde_json::json!({"message": {"content": "a"}}));
        off.set_generated(1, 4);
        off.record_choice(1, serde_json::json!({"message": {"content": "b"}}));
        assert!(off.buffered_response().get("timings").is_none());
        let mut off_sse = Vec::new();
        off.finish_stream(&mut off_sse);
        assert_eq!(String::from_utf8(off_sse).unwrap(), "data: [DONE]\n\n");

        let mut on = make_group(true);
        on.set_generated(0, 3);
        on.note_lane_timing(
            true,
            &RequestTiming {
                prefill_us: 14_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming {
                seen: 3,
                first: Some(now + Duration::from_millis(14)),
                first_content: Some(now + Duration::from_millis(14)),
                last: Some(now + Duration::from_millis(34)),
                itl_ms: vec![10.0, 10.0],
            },
        );
        on.record_choice(0, serde_json::json!({"message": {"content": "a"}}));
        on.set_generated(1, 4);
        on.note_lane_timing(
            false,
            &RequestTiming {
                prefill_us: 50_000,
                prefill_measured: true,
                ..RequestTiming::default()
            },
            &LaneTiming {
                seen: 4,
                first: Some(now + Duration::from_millis(16)),
                first_content: Some(now + Duration::from_millis(16)),
                last: Some(now + Duration::from_millis(46)),
                itl_ms: vec![10.0, 10.0, 10.0],
            },
        );
        on.record_choice(1, serde_json::json!({"message": {"content": "b"}}));
        let body = on.buffered_response();
        assert_eq!(body["timings"]["cache_n"], 16);
        assert_eq!(body["timings"]["prompt_n"], 16);
        assert_eq!(body["timings"]["predicted_n"], 7);
        assert_eq!(body["timings"]["prompt_ms"], 14.0);
        assert_eq!(body["timings"]["itl_p50_ms"], 10.0);

        let mut on_sse = Vec::new();
        on.finish_stream(&mut on_sse);
        let sse = String::from_utf8(on_sse).unwrap();
        assert!(sse.contains("\"timings\":{"), "{sse}");
        assert!(sse.ends_with("data: [DONE]\n\n"));
    }
}
