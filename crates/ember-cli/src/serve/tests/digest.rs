//! CPU tests for the request histograms and `GET /v1/ember/digest`: one
//! scripted set of requests covering a success, an error, a cut stream and a
//! degraded gate, read through the production route and bearer gate.

use super::*;

fn record<'a>(
    session: Option<&'a str>,
    prompt: u64,
    cached: u64,
    out: u64,
    ttft_us: u64,
    decode_us: u64,
) -> crate::serve_log::RequestRecord<'a> {
    crate::serve_log::RequestRecord {
        rank: 0,
        id: "digest-1",
        prompt,
        cached,
        prefill: prompt.saturating_sub(cached),
        prefill_us: 100_000,
        prefill_measured: true,
        join_runnable: 2,
        queue_us: 2_000,
        ttft_us,
        ttft_measured: ttft_us != 0,
        first_content_us: ttft_us,
        first_content_measured: ttft_us != 0,
        out,
        decode_us,
        width_min: 4,
        width_max: 8,
        gate_degrades: 0,
        gate_degrade_reason: None,
        finish: "stop",
        extras: crate::serve_log::RequestExtras {
            model: "replay-model",
            session,
            reasoning: 0,
            lanes_at_admission: 4,
            lanes_at_finish: 3,
            tool_calls: 0,
            tool_calls_parsed: 0,
            status: 200,
            error_class: None,
            stream_cut: false,
            failure_bundle: None,
            frame_outcome: None,
            frame_markers: 0,
            shape: crate::serve_log::RequestShape {
                max_tokens: Some(12),
                ..crate::serve_log::RequestShape::default()
            },
            ..crate::serve_log::RequestExtras::answered("replay-model")
        },
        internal: false,
    }
}

/// The five new per-request histograms take one observation from the same
/// record the `[ request ]` line prints, and land in the buckets their values
/// name.
#[test]
fn the_five_request_series_take_their_values_from_the_record() {
    let record = record(Some("cell-1"), 1_000, 800, 51, 150_000, 500_000);
    let mut metrics = Metrics::default();
    record_request(&mut metrics, &record);
    let body = metrics_body(&metrics);
    let json = metrics_json(&metrics, None);
    for (name, count, sum) in [
        // queue 2 ms + TTFT 150 ms + decode 500 ms = 0.652 s.
        ("ember_request_duration_seconds", 1_u64, 0.652_f64),
        ("ember_request_prompt_tokens", 1, 1_000.0),
        ("ember_request_completion_tokens", 1, 51.0),
        ("ember_request_cached_share", 1, 0.8),
        // The requested budget, not the boot default or the output count.
        ("ember_request_max_tokens", 1, 12.0),
    ] {
        assert!(
            body.contains(&format!("\n{name}_count {count}\n")),
            "Prometheus is missing {name}_count={count}:\n{body}"
        );
        assert_eq!(json[format!("{name}_count")], serde_json::json!(count));
        let observed = json[format!("{name}_sum")]
            .as_f64()
            .unwrap_or_else(|| panic!("json {name}_sum is not a number"));
        assert!(
            (observed - sum).abs() < 1e-6,
            "json {name}_sum is {observed}, expected {sum}"
        );
    }
    for line in [
        // 0.652 s lands in the 1 s bucket; 1,000 tokens in 1,024; 51 tokens
        // in 64; a 0.8 restored share in 0.9.
        "ember_request_duration_seconds_bucket{le=\"1\"} 1",
        "ember_request_prompt_tokens_bucket{le=\"1024\"} 1",
        "ember_request_completion_tokens_bucket{le=\"64\"} 1",
        "ember_request_cached_share_bucket{le=\"0.9\"} 1",
        "ember_request_max_tokens_bucket{le=\"16\"} 1",
    ] {
        assert!(body.contains(line), "missing {line}:\n{body}");
    }
}

/// The route is bearer-gated and answers counts only. The scripted set has
/// two answered turns, one native-tool error, one cut stream and one degraded
/// turn; the digest reports each class and the ten-session view without ever
/// naming a prompt.
#[test]
fn the_digest_route_requires_a_bearer_and_counts_the_scripted_set() {
    let mut serving = replay_serving(false, &[], false);
    // Requests and the later scrape belong to the same digest minute.
    serving.metrics.digest.freeze_clock();
    serving.api_keys = Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("s3cr3t")));
    let denied = run_handle_request_raw(&mut serving, "GET", "/v1/ember/digest", Vec::new(), "");
    assert!(
        denied.starts_with("HTTP/1.1 401"),
        "the digest must require a bearer: {denied}"
    );

    let mut first = record(Some("cell-1"), 1_000, 800, 51, 150_000, 500_000);
    first.extras.reply_continue_hit = true;
    finish_request(&mut serving.metrics, &first);
    finish_request(
        &mut serving.metrics,
        &record(Some("cell-1"), 500, 0, 10, 50_000, 100_000),
    );
    let mut error = record(Some("cell-2"), 400, 0, 1, 0, 0);
    error.extras.status = 500;
    error.extras.error_class = Some("native_tool_parse");
    error.extras.shape.tools_declared = 1;
    error.finish = "error";
    finish_request(&mut serving.metrics, &error);
    // A malformed frame that answered 200 with the frame text: the digest
    // counts the failed tool turn and the session whose last turn it was.
    let mut frame = record(Some("cell-4"), 700, 0, 3, 0, 0);
    frame.extras.error_class = Some("native_tool_frame_malformed");
    frame.extras.shape.tools_declared = 2;
    frame.extras.failure_bundle = Some("failure-000007.json.gz");
    frame.extras.frame_outcome = Some("text_with_frames");
    frame.extras.frame_markers = 2;
    finish_request(&mut serving.metrics, &frame);
    let mut degraded = record(Some("cell-3"), 200, 0, 20, 20_000, 200_000);
    degraded.gate_degrades = 1;
    degraded.gate_degrade_reason = Some(crate::rank_group::DegradeReason::RoundSplit);
    finish_request(&mut serving.metrics, &degraded);

    // A cut lane has no `[ request ]` line or HTTP histogram, but the digest
    // still counts it.
    let mut cut = record(Some("cell-2"), 300, 200, 2, 100_000, 100_000);
    cut.extras.stream_cut = true;
    cut.extras.error_class = Some("client_gone");
    serving
        .metrics
        .digest
        .observe(&cut, std::time::Instant::now());

    let reply = run_handle_request_raw(
        &mut serving,
        "GET",
        "/v1/ember/digest",
        Vec::new(),
        "Authorization: Bearer s3cr3t\r\n",
    );
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "the digest must answer with a valid bearer: {reply}"
    );
    let body = response_body(&reply);
    assert_eq!(body["schema"], "ember-digest/1");
    assert_eq!(body["since_boot"]["requests"], 6);
    assert_eq!(body["since_boot"]["errors_total"], 3);
    assert_eq!(
        body["since_boot"]["errors_by_class"]["native_tool_parse"],
        1
    );
    assert_eq!(
        body["since_boot"]["errors_by_class"]["native_tool_frame_malformed"],
        1
    );
    assert_eq!(body["since_boot"]["errors_by_class"]["client_gone"], 1);
    assert_eq!(body["since_boot"]["tool_turns"], 2);
    assert_eq!(body["since_boot"]["tool_failures"], 2);
    assert_eq!(
        body["since_boot"]["tool_failures_by_class"]["native_tool_frame_malformed"],
        1
    );
    assert_eq!(body["since_boot"]["tool_failure_share"], 1.0);
    assert_eq!(body["since_boot"]["sessions_ended_by_tool_failure"], 1);
    assert_eq!(body["since_boot"]["anomalies_total"], 2);
    assert_eq!(body["since_boot"]["anomalies_by_class"]["stream_cut"], 1);
    assert_eq!(
        body["since_boot"]["anomalies_by_class"]["gate_degrade_round_split"],
        1
    );
    assert_eq!(body["since_boot"]["turn_resume_hits"], 2);
    assert_eq!(body["last_hour"]["requests"], 6);
    assert_eq!(body["last_hour"]["sessions_ended_by_tool_failure"], 1);
    let sessions = body["since_boot"]["sessions"]
        .as_array()
        .expect("the ten-session array");
    assert_eq!(sessions[0]["name"], "cell-1");
    assert_eq!(sessions[0]["requests"], 2);
    assert_eq!(sessions[0]["tokens"], 1_561);
    let frame_session = sessions
        .iter()
        .find(|session| session["name"] == "cell-4")
        .expect("the failed-frame session is listed");
    assert_eq!(frame_session["last_tool_failure"], true);
}
