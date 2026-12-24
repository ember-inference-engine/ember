//! The `completion` routes tests; split out of `completion.rs` unchanged.
use super::super::protocol::status_line;
use super::*;

#[test]
fn messages_plan_and_reply_are_anthropic_shaped() {
    let tokenizer = wire_tokenizer();
    let body = serde_json::json!({
        "model": "m", "max_tokens": 4,
        "system": "be brief",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let (_, plan) = messages_plan(&body).expect("valid messages request");
    let reply =
        messages_reply(&plan, "m", &tokenizer, &[4], &[1, 2], 0, false).expect("reply decodes");
    // Exhaustive by design: a lane's reply plan must not grow another owner
    // of the prompt that admission just normalized.
    let MessagesPlan { id, stop_sequences } = plan;
    assert_eq!(reply["id"], id);
    assert!(stop_sequences.is_empty());
    assert_eq!(reply["type"], "message");
    assert_eq!(reply["role"], "assistant");
    assert_eq!(reply["content"][0]["type"], "text");
    assert_eq!(reply["content"][0]["text"], "hi there");
    assert_eq!(reply["stop_reason"], "max_tokens");
    assert_eq!(reply["stop_sequence"], serde_json::Value::Null);
    assert_eq!(
        reply["usage"],
        serde_json::json!({
            "input_tokens": 1,
            "output_tokens": 2,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        })
    );
}

#[test]
fn structured_output_is_routed_on_chat_messages_and_ollama_only() {
    assert!(structured_output_route("/v1/chat/completions"));
    assert!(structured_output_route("/v1/messages"));
    assert!(structured_output_route("/api/chat"));
    assert!(structured_output_route("/api/generate"));
    for path in ["/v1/completions", "/v1/responses", "/api/show"] {
        assert!(!structured_output_route(path), "{path}");
    }
    let (body, _) = messages_plan(&serde_json::json!({
        "model": "m", "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
        "output_config": {"format": {"type": "json_object"}}
    }))
    .expect("a Messages request with output_config");
    assert_eq!(
        body["response_format"],
        serde_json::json!({"type": "json_object"})
    );
    // The chat grammar parser accepts the mapped shape the messages body
    // carries, so the same lane sees exactly one control spelling.
    assert_eq!(
        crate::grammar_serve::response_format_schema(&body),
        Ok(Some(serde_json::json!({"type": "object"})))
    );
}

#[test]
fn messages_route_refusals_answer_the_anthropic_envelope_over_http() {
    for (body, expected) in [
        (
            serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "prefix"}
                ]
            }),
            "assistant-prefill",
        ),
        (
            serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hello"}],
                "output_config": {"format": {"type": "regex"}}
            }),
            "output_config.format type",
        ),
    ] {
        let error = match messages_plan(&body) {
            Ok(_) => panic!("refused before staging"),
            Err(error) => error,
        };
        assert_eq!(error.status, 400);
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reply_protocol_error(
            &mut conn,
            &mut metrics,
            WireProtocol::Messages,
            error.status,
            super::status_line(error.status),
            &error.message,
            None,
        );
        drop(conn);
        let reply = read_reply(client);
        assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
        let body = json_body(&reply);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(expected)),
            "{body}"
        );
        assert_eq!(metrics.errors, 1);
    }
}

#[test]
fn completions_route_refusals_answer_the_openai_envelope_over_http() {
    let tokenizer = wire_tokenizer();
    let error = match completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["x", "y"], "n": 65, "max_tokens": 4}),
    ) {
        Ok(_) => panic!("the fan-out bound is enforced"),
        Err(error) => error,
    };
    assert_eq!(error.status, 400);
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Completions,
        error.status,
        super::status_line(error.status),
        &error.message,
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request_error");
    assert_eq!(body["error"]["param"], serde_json::Value::Null);
    assert!(body["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("independent choices")));
    assert_eq!(metrics.errors, 1);
}

#[test]
fn messages_stop_sequence_is_named_in_the_reply() {
    let tokenizer = wire_tokenizer();
    let (_, plan) = messages_plan(&serde_json::json!({
        "model": "m", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
        "stop_sequences": ["STOP"]
    }))
    .expect("valid messages request");
    let reply =
        messages_reply(&plan, "m", &tokenizer, &[4], &[1, 3, 2], 0, false).expect("reply decodes");
    assert_eq!(reply["content"][0]["text"], "hi");
    assert_eq!(reply["stop_reason"], "stop_sequence");
    assert_eq!(reply["stop_sequence"], "STOP");
}

#[test]
fn metrics_format_decodes_query_components_once() {
    assert_eq!(
        metrics_wants_json("other=1&%66ormat=%6ason", "Accept: text/plain"),
        Ok(true)
    );
    assert_eq!(
        metrics_wants_json("format=promethe%75s", "Accept: application/json"),
        Ok(false)
    );
    assert_eq!(metrics_wants_json("other=x%26format%3Djson", ""), Ok(false));
    for query in ["%66ormat=xml", "format=%256ason", "format=json%26x=1"] {
        assert!(metrics_wants_json(query, "").is_err(), "{query}");
    }
}

#[test]
fn metrics_negotiation_is_explicit_about_unknown_formats() {
    assert_eq!(metrics_wants_json("", ""), Ok(false));
    assert_eq!(metrics_wants_json("format=json", ""), Ok(true));
    assert_eq!(metrics_wants_json("x=1&format=prometheus", ""), Ok(false));
    assert_eq!(metrics_wants_json("", "Accept: application/json"), Ok(true));
    assert_eq!(
        metrics_wants_json("format=json", "Accept: text/plain"),
        Ok(true),
        "an explicit format wins over Accept"
    );
    assert_eq!(
        metrics_wants_json("", "Accept: text/plain, application/json;q=0.5"),
        Ok(false)
    );
    assert_eq!(
        metrics_wants_json("", "Accept: text/plain;q=0.2, application/json;q=0.9"),
        Ok(true)
    );
    assert_eq!(metrics_wants_json("", "Accept: */*"), Ok(false));
    let error = metrics_wants_json("format=yaml", "").unwrap_err();
    assert!(error.contains("unsupported metrics format"), "{error}");
}

#[test]
fn health_and_metrics_are_the_open_routes() {
    for path in ["/health", "/metrics"] {
        assert!(open_route(path), "{path} must stay open");
    }
    for path in [
        "/v1/models",
        "/v1/chat/completions",
        "/api/tags",
        "/v1/messages",
    ] {
        assert!(!open_route(path), "{path} must require the API key");
    }
}

#[test]
fn post_handler_failures_use_the_route_envelope() {
    let error = anyhow::anyhow!("frame failed");
    let (status, body) = error_response_for(WireProtocol::Messages, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let body: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "api_error");
    let (status, body) = error_response_for(WireProtocol::Completions, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let body: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "internal_error");
    let (status, body) = error_response_for(WireProtocol::Chat, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let chat: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(chat["error"]["code"], "internal_error");
}

#[test]
fn health_failure_uses_the_reference_error_object() {
    let body = health_unavailable_body();
    assert_eq!(
        body,
        serde_json::json!({
            "error": {
                "message": "prepared model runtime is unavailable",
                "type": "invalid_request_error",
            }
        })
    );
    assert!(body.get("status").is_none());
}

/// The 200 keeps the reference's `status` object and adds the live warm
/// view. The state moves from `warming` to `done` without changing the
/// status, which is what lets a client wait without turning health into a
/// readiness gate.
#[test]
fn health_ok_body_keeps_status_and_reports_the_warm() {
    let warming = EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 8 << 30,
        warmed_bytes: 3 << 30,
        resident_bytes: 2 << 30,
        locked_bytes: 0,
        ..EngramResidentCounters::default()
    };
    let body: serde_json::Value =
        serde_json::from_str(&health_ok_body_with(warming, GraphsReady::complete()))
            .expect("the route writes JSON");
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../fixtures/api-compat/responses/health.json"
    ))
    .expect("the API-compat health fixture is JSON");
    // The fixture is the reference's body; the `graphs_*` fields are ember's
    // own additive fields, so compare the reference subset exactly and pin
    // the additions separately.
    let mut reference = body.clone();
    let reference = reference
        .as_object_mut()
        .expect("the health body is an object");
    assert_eq!(
        reference.remove("graphs_ready"),
        Some(serde_json::json!(true))
    );
    assert_eq!(
        reference.remove("graphs_seeded"),
        Some(serde_json::json!(0))
    );
    assert_eq!(reference.remove("graphs_lazy"), Some(serde_json::json!(0)));
    assert_eq!(
        reference.remove("graphs_lazy_reason"),
        Some(serde_json::json!("none"))
    );
    // The boot self-test's state is additive process state; `off` on this
    // fixture boot.
    assert_eq!(
        reference.remove("self_test"),
        Some(serde_json::json!({"state": "off"}))
    );
    for key in [
        "ember_keep_alive_reused_total",
        "ember_keep_alive_connections_closed_total",
    ] {
        assert!(
            reference.remove(key).and_then(|v| v.as_u64()).is_some(),
            "{key} must be an integer"
        );
    }
    for key in [
        "ember_prefix_guard_rejects_total",
        "ember_anchors_active",
        "ember_continuations_delta_tokens_saved_total",
        "ember_quarantined_unmapped_graphs_total",
    ] {
        assert_eq!(reference.remove(key), Some(serde_json::json!(0)), "{key}");
    }
    assert_eq!(
        serde_json::Value::Object(std::mem::take(reference)),
        fixture,
        "the reference body and the fixture drifted"
    );
    assert_eq!(body["status"], "ok");
    assert!(body.get("error").is_none());
    assert_eq!(
        body["engram_warm"],
        serde_json::json!({
            "state": "warming",
            "resident_bytes": 2u64 << 30,
            "total_bytes": 8u64 << 30,
            "unsettled_bytes": 0,
        })
    );

    let done: serde_json::Value = serde_json::from_str(&health_ok_body_with(
        EngramResidentCounters {
            state: "done",
            ..warming
        },
        GraphsReady::complete(),
    ))
    .expect("the route writes JSON");
    assert_eq!(done["status"], "ok");
    assert_eq!(
        done["engram_warm"]["state"], "done",
        "the warm finished; the 200 did not move"
    );
    assert_eq!(done["engram_warm"]["resident_bytes"], 2u64 << 30);
}

#[test]
fn unknown_route_body_is_the_documented_404() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_error(
        &mut conn,
        &mut metrics,
        "404 Not Found",
        "no such route",
        "invalid_request_error",
        "not_found",
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 404"), "{reply}");
    assert_eq!(
        json_body(&reply),
        serde_json::json!({
            "error": {
                "message": "no such route",
                "type": "invalid_request_error",
                "param": null,
                "code": "not_found",
            }
        })
    );
    assert_eq!(metrics.errors, 1);
}

/// Every non-`[DONE]` data frame in an SSE body, parsed. The fixture tests
/// compare this against the builders; key order and dynamic exemplars are
/// not part of the wire contract.
pub(crate) fn data_frames(text: &str) -> Vec<serde_json::Value> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("an SSE data frame is JSON"))
        .collect()
}

#[test]
fn api_compat_chat_stream_matches_the_builder() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta {
        id: "chatcmpl-ember-example".into(),
        model: "org/checkpoint".into(),
        created: 1_700_000_000,
    };
    write_sse_delta(&mut conn.stream, "Hel", &meta, true, None, None).expect("first delta");
    write_sse_delta(&mut conn.stream, "lo", &meta, false, None, None).expect("second delta");
    let resp = serde_json::json!({
        "choices": [{"finish_reason": "stop", "logprobs": null}],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "ember": {
            "replay_seconds": 0.5,
            "stage": "contract",
            "cached_tokens": 0,
            "snapshot_slot": 0,
        },
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, true, true, false, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let body = reply.split_once("\r\n\r\n").expect("HTTP headers").1;
    let expected = include_str!("../../../../../../fixtures/api-compat/streams/chat.sse");
    assert_eq!(data_frames(body), data_frames(expected));
    assert_eq!(body.matches("data: [DONE]").count(), 1);
    assert_eq!(expected.matches("data: [DONE]").count(), 1);
}

#[test]
fn an_oversized_body_is_a_413_not_a_malformed_400() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    reject_malformed(
        &mut server.stream,
        &anyhow::anyhow!("request body of 33554433 bytes is too large"),
        &counter,
    );
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 413"), "{reply}");
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../fixtures/api-compat/errors/request.too-large.json"
    ))
    .expect("413 fixture");
    assert_eq!(json_body(&reply), fixture["body"]);
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn an_oversized_ollama_body_keeps_the_ollama_envelope() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    let error = anyhow::Error::new(MalformedRead {
        path: "/api/generate".to_string(),
        detail: "request body of 33554433 bytes is too large".to_string(),
        too_large: true,
        too_many_headers: false,
    });
    reject_malformed(&mut server.stream, &error, &counter);
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 413"), "{reply}");
    let body = json_body(&reply);
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|message| message.contains("too large")),
        "{body}"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}

/// Commit a real stream, disconnect its reader, and let the socket writer
/// observe the broken pipe before exercising the next publication.
fn disconnected_stream_lane() -> Live {
    use std::io::Write;

    let (mut conn, mut client) = pair();
    conn.begin_sse().expect("commit the stream");
    read_until_contains(&mut client, "\r\n\r\n");
    close_client(&conn, client);
    conn.stream
        .shutdown(std::net::Shutdown::Write)
        .expect("close writer");
    let mut live = test_live(conn);
    live.streaming = true;
    assert!(begin_lane_stream(&mut live).expect("attach stream writer"));
    let writer = live.sink.writer().expect("the stream writer");
    // On Linux, `StreamMux` polls the newly attached socket with `POLLRDHUP`
    // and can observe the peer FIN from `close_client`, mark `failed`, and
    // retire the writer before this write runs — in which case enqueue returns
    // `BrokenPipe` (see `MuxQueue::try_push_and_refill`). Otherwise the probe
    // frame is queued: on Linux `StreamMux` observes the peer close / write
    // error, sets `failed`, and retires; on non-Linux or fallback
    // `StreamOutKind::Thread` (which has no idle peer-FIN poller), retirement
    // depends on the worker's write of that queued frame failing on the
    // half-closed socket, setting `failed`, and exiting — asserted by
    // `wait_until_retired()` and `writer.failed()` below.
    if let Err(err) = writer.write_all(b"data: {}\n\n") {
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::BrokenPipe,
            "expected Ok(()) or BrokenPipe when probing a disconnected writer, got: {err}"
        );
    }
    writer.wait_until_retired();
    assert!(writer.failed(), "the writer saw the disconnect");
    live
}

#[test]
fn a_mid_stream_disconnect_is_a_client_gone_abort_not_an_answer() {
    let mut live = disconnected_stream_lane();
    live.out = vec![1];
    let err = stream_delta(&mut live, &wire_tokenizer(), false)
        .expect_err("a disconnected writer cannot publish");
    assert!(err.downcast_ref::<ClientGone>().is_some(), "{err:#}");
    let mut metrics = Metrics::default();
    assert!(cancel_gone_lane(&mut live, &err, &mut metrics));
    assert!(live.gone && live.done && live.stopped);
    assert_eq!(metrics.offline_completions, 1);
}

#[test]
fn native_stream_disconnect_is_a_client_gone_cancellation() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
        ChoiceFrame::Open,
    );
    let mut live = disconnected_stream_lane();
    live.req = request.into();
    live.out = ids;
    live.native = Some(NativeStream::new(config, "resp"));
    let err = stream_delta(&mut live, &tokenizer, true)
        .expect_err("a disconnected native writer cannot publish");
    assert!(err.downcast_ref::<ClientGone>().is_some(), "{err:#}");
    let mut metrics = Metrics::default();
    assert!(cancel_gone_lane(&mut live, &err, &mut metrics));
    assert!(live.gone && live.done && live.stopped);
    assert_eq!(metrics.offline_completions, 1);
}

#[test]
fn only_a_client_disconnect_cancels_a_lane() {
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    let mut metrics = Metrics::default();
    assert!(!cancel_gone_lane(
        &mut live,
        &anyhow::anyhow!("device fault"),
        &mut metrics
    ));
    assert!(!live.gone, "a device error must reach the caller");
    assert_eq!(metrics.offline_completions, 0);
}

#[test]
fn the_active_gauge_returns_to_zero_and_offline_completions_are_counted() {
    let mut metrics = Metrics::default();
    {
        let _a = ActiveRequests::enter(&metrics);
        let _b = ActiveRequests::enter(&metrics);
        assert_eq!(
            metrics
                .active_requests
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
    }
    assert_eq!(
        metrics
            .active_requests
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    note_offline_completion(&mut metrics, "chatcmpl-test", 7);
    let body = metrics_body(&metrics);
    assert!(body.contains("\nember_active_requests 0\n"), "{body}");
    assert!(
        body.contains("\nember_offline_completions_total 1\n"),
        "{body}"
    );
    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_active_requests"], 0);
    assert_eq!(json["ember_offline_completions_total"], 1);
}

/// A rank's gather series separate a resident round from one that faulted:
/// the faulted round lands in the millisecond buckets and moves the major-fault
/// counter, which is how a device run reads the first request's evictions per
/// rank port. A boot without full delivery renders no gather series.
#[test]
fn the_engram_gather_series_count_time_rows_and_major_faults() {
    let quiet = metrics_body(&Metrics::default());
    assert!(!quiet.contains("ember_engram_gather_"), "{quiet}");
    assert!(metrics_json(&Metrics::default(), None)
        .get("ember_engram_gather_major_faults_total")
        .is_none());

    let gather = std::sync::Arc::new(crate::engram_delivery::EngramGatherCounters::default());
    let metrics = Metrics {
        engram_gather: Some(std::sync::Arc::clone(&gather)),
        ..Metrics::default()
    };
    // The workers write through their own clone after the metrics exist.
    gather.observe(40_000, 96, 0);
    gather.observe(3_000_000, 96, 7);
    let body = metrics_body(&metrics);
    for line in [
        "ember_engram_gather_seconds_bucket{le=\"0.000025\"} 0",
        "ember_engram_gather_seconds_bucket{le=\"0.00005\"} 1",
        "ember_engram_gather_seconds_bucket{le=\"0.0025\"} 1",
        "ember_engram_gather_seconds_bucket{le=\"0.01\"} 2",
        "ember_engram_gather_seconds_bucket{le=\"+Inf\"} 2",
        "ember_engram_gather_seconds_count 2",
        "ember_engram_gather_seconds_max 0.003",
        "ember_engram_gather_rows_total 192",
        "ember_engram_gather_major_faults_total 7",
    ] {
        assert!(body.contains(&format!("\n{line}\n")), "{line}:\n{body}");
    }
    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_engram_gather_seconds_count"], 2);
    assert_eq!(json["ember_engram_gather_rows_total"], 192);
    assert_eq!(json["ember_engram_gather_major_faults_total"], 7);
}

/// In a multi-rank world (`/metrics` routed to rank 0), rank 0 aggregates
/// every local rank's Engram gather counters through `RankWorld`'s registry so
/// gathers, rows, latencies, and major page faults from ranks 1..W are visible
/// without double-counting rank 0.
#[test]
fn multi_rank_engram_gather_metrics_aggregate_all_local_ranks() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        std::time::Duration::from_secs(5),
    )
    .expect("four-rank world");

    // Empty registry (e.g. `--engram skip`) renders no gather series.
    let skipped = Metrics {
        engram_gather: None,
        engram_gather_registry: Some(std::sync::Arc::clone(world.engram_gather_registry())),
        ..Metrics::default()
    };
    assert!(!metrics_body(&skipped).contains("ember_engram_gather_"));

    let rank_counters: Vec<_> = (0..4)
        .map(|_| std::sync::Arc::new(crate::engram_delivery::EngramGatherCounters::default()))
        .collect();
    for counters in &rank_counters {
        world.register_engram_gather(std::sync::Arc::clone(counters));
    }
    let rank0_metrics = Metrics {
        engram_gather: Some(std::sync::Arc::clone(&rank_counters[0])),
        engram_gather_registry: Some(std::sync::Arc::clone(world.engram_gather_registry())),
        ..Metrics::default()
    };

    rank_counters[0].observe(20_000, 48, 0);
    rank_counters[1].observe(40_000, 96, 2);
    rank_counters[2].observe(3_000_000, 144, 5);
    rank_counters[3].observe(8_000_000, 192, 9);

    let body = metrics_body(&rank0_metrics);
    for line in [
        "ember_engram_gather_seconds_bucket{le=\"0.000025\"} 1",
        "ember_engram_gather_seconds_bucket{le=\"0.00005\"} 2",
        "ember_engram_gather_seconds_bucket{le=\"0.0025\"} 2",
        "ember_engram_gather_seconds_bucket{le=\"0.01\"} 4",
        "ember_engram_gather_seconds_bucket{le=\"+Inf\"} 4",
        "ember_engram_gather_seconds_count 4",
        "ember_engram_gather_seconds_max 0.008",
        "ember_engram_gather_rows_total 480",
        "ember_engram_gather_major_faults_total 16",
    ] {
        assert!(body.contains(&format!("\n{line}\n")), "{line}:\n{body}");
    }
    let json = metrics_json(&rank0_metrics, None);
    assert_eq!(json["ember_engram_gather_seconds_count"], 4);
    assert_eq!(json["ember_engram_gather_rows_total"], 480);
    assert_eq!(json["ember_engram_gather_major_faults_total"], 16);
}

#[test]
fn a_stream_resume_header_is_refused_only_on_streaming_requests() {
    let headers = "POST /v1/chat/completions HTTP/1.1\r\nLast-Event-ID: 12\r\n";
    assert!(requests_stream_resume(
        headers,
        &serde_json::json!({"stream": true})
    ));
    assert!(!requests_stream_resume(
        headers,
        &serde_json::json!({"stream": false})
    ));
    assert!(!requests_stream_resume(
        "POST /v1/chat/completions HTTP/1.1\r\n",
        &serde_json::json!({"stream": true})
    ));
}

/// Both batch admission seams run `prepare_batch_request` before
/// `chat_input`; the refusal is therefore a real 400 answer, not only a
/// helper boolean. The second half pins the header alone as harmless when
/// the request is not streaming.
#[test]
fn a_batch_admission_with_last_event_id_is_refused_before_tokenization() {
    let headers = "POST /v1/chat/completions HTTP/1.1\r\nLast-Event-ID: 12\r\n";
    let streaming = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    assert!(prepare_batch_request(
        &mut conn,
        &mut metrics,
        "/v1/chat/completions",
        headers,
        streaming,
        None,
        false,
        WireProtocol::Chat,
    )
    .is_none());
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert_eq!(
        json_body(&reply)["error"]["code"],
        "stream_resume_unsupported"
    );
    assert_eq!(metrics.errors, 1, "the refusal counts once");

    let not_streaming =
        br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let req = prepare_batch_request(
        &mut conn,
        &mut metrics,
        "/v1/chat/completions",
        headers,
        not_streaming,
        None,
        false,
        WireProtocol::Chat,
    )
    .expect("a non-streaming request with the header is admitted");
    assert_eq!(req["stream"], false);
    drop(conn);
    assert!(
        read_reply(client).is_empty(),
        "admission writes no status line"
    );
    assert_eq!(metrics.errors, 0);
}

#[test]
fn a_closed_peer_is_detected_without_reading_its_request() {
    let (conn, client) = pair();
    assert!(!peer_closed(&conn.stream));
    close_client(&conn, client);
    assert!(peer_closed(&conn.stream), "FIN is observable through peek");
}
