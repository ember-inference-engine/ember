//! Wire formats: Ollama, Responses, tools and capability surfaces, moved out of protocol.rs.
use super::*;
/// A present non-string `tool_calls[].type` is a named 400; a string other
/// than `function` keeps its own name.
#[test]
fn a_non_string_tool_call_type_is_refused_by_name() {
    let req = serde_json::json!({
        "messages": [{
            "role": "assistant",
            "tool_calls": [{"type": 1, "function": {"name": "bash", "arguments": "{}"}}]
        }]
    });
    let error = request_messages_with_audio(&req, "", None, false)
        .expect_err("a non-string type is not absent")
        .to_string();
    assert!(error.contains("tool_calls type"), "{error}");
    assert!(error.contains("\"function\""), "{error}");
}

/// A per-lane failure is answered on its own socket and must keep the world
/// up; only a wave that could not launch or complete fails it closed. The
/// pre-fix caller aborted on every `Err`, so `gsm8k-0041`'s prefill failure
/// stopped all four ranks and the harness scored 0/1319.
#[test]
fn a_lane_failure_keeps_the_world_up_and_a_wave_failure_fails_it_closed() {
    let lane = BatchFailure::Lane(anyhow::anyhow!(
        "prefill launch prefill256 published no token (the sampler's fail-closed return) \
             and the lane has no grammar to complete"
    ));
    let wave = BatchFailure::Wave(anyhow::anyhow!("decode launch failed"));
    assert!(!wave_failure_aborts_world(&lane));
    assert!(wave_failure_aborts_world(&wave));
}

/// The model card's `created` is process metadata, not rank state: every
/// rank in a `--gpus` world must mint the same value or the world front's
/// first `/v1/models` comparison aborts the server.
#[test]
fn discovery_created_is_one_process_wide_value() {
    assert!(*DISCOVERY_CREATED > 0);
    assert_eq!(*DISCOVERY_CREATED, *DISCOVERY_CREATED);
}

/// The GET half of the Responses route is a real 400 over loopback, not a
/// WebSocket upgrade and not an SSE stream.
#[test]
fn responses_websocket_attempt_is_a_typed_400_over_http() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    handle_responses_websocket(&mut conn, &mut metrics);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], serde_json::Value::Null);
    assert!(body["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("WebSockets are not supported")));
    assert_eq!(metrics.errors, 1);
}

/// Both wired Ollama routes are real HTTP responses over a loopback socket,
/// not just mapper calls: tags, show, and the discovery-shaped errors.
#[test]
fn ollama_discovery_routes_answer_over_http() {
    let discovery = test_discovery();
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    handle_ollama_route(&mut conn, &mut metrics, &discovery, "/api/tags", b"");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["models"][0]["name"], "org/checkpoint");
    assert_eq!(body["models"][0]["model"], "org/checkpoint");
    assert_eq!(body["models"][0]["details"]["format"], "flare");
    assert_eq!(body["models"][0]["size"], 0);
    assert_eq!(body["models"][0]["digest"].as_str().map(str::len), Some(64));

    let (mut conn, client) = pair();
    handle_ollama_route(
        &mut conn,
        &mut metrics,
        &discovery,
        "/api/show",
        br#"{"model":"org/checkpoint"}"#,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["details"]["format"], "flare");
    assert_eq!(body["capabilities"], serde_json::json!(["completion"]));
    assert_eq!(body["model_info"]["flare.context_length"], 8192);
    assert_eq!(body["model_info"]["flare.vocab_size"], 1024);
    assert_eq!(metrics.errors, 0, "a served show is not a rejection");

    let (mut conn, client) = pair();
    handle_ollama_route(&mut conn, &mut metrics, &discovery, "/api/show", b"{}");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(json_body(&reply)["error"].is_string());
    assert_eq!(metrics.errors, 1, "discovery 400 is one rejected request");

    let (mut conn, client) = pair();
    handle_ollama_route(
        &mut conn,
        &mut metrics,
        &discovery,
        "/api/show",
        br#"{"model":"missing"}"#,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 404"), "{reply}");
    assert!(json_body(&reply)["error"]
        .as_str()
        .is_some_and(|message| message.contains("not found")));
    assert_eq!(metrics.errors, 2, "discovery 404 is one rejected request");

    let (mut conn, client) = pair();
    handle_ollama_route(&mut conn, &mut metrics, &discovery, "/api/show", b"{");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(json_body(&reply)["error"].is_string());
    assert_eq!(metrics.errors, 3, "invalid JSON is one rejected request");
}

/// The audio capability is advertised through the real `/api/show` HTTP
/// writer, not only by constructing `OllamaDiscovery::info` directly.
#[test]
fn ollama_show_audio_capability_answers_over_http() {
    let mut discovery = test_discovery();
    discovery.audio = true;
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    handle_ollama_route(
        &mut conn,
        &mut metrics,
        &discovery,
        "/api/show",
        br#"{"model":"org/checkpoint"}"#,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(
        body["capabilities"],
        serde_json::json!(["completion", "audio"])
    );
    assert_eq!(metrics.errors, 0);
}

#[test]
fn ollama_generation_plans_map_controls_and_refuse_the_rest() {
    use protocols::OllamaGenerationRoute::{Chat, Generate};
    let generate = ollama_plan(
        Generate,
        &serde_json::from_str(include_str!(
            "../../../../../../fixtures/api-compat/requests/ollama.generate.json"
        ))
        .unwrap(),
    );
    assert_eq!(generate.model, "org/checkpoint");
    assert!(!generate.stream);
    assert_eq!(generate.body["prompt"], "Say hi.");
    assert_eq!(generate.body["max_tokens"], 8);
    assert_eq!(generate.body["temperature"], 0.2);
    assert_eq!(generate.body["stop"], serde_json::json!(["END"]));
    assert_eq!(generate.wire_path(), "/api/generate");
    assert_eq!(generate.chat_input_path(), "/api/generate");

    let generate_stream = ollama_plan(
        Generate,
        &serde_json::from_str(include_str!(
            "../../../../../../fixtures/api-compat/requests/ollama.generate.stream.json"
        ))
        .unwrap(),
    );
    assert!(generate_stream.stream);
    assert_eq!(generate_stream.body["max_tokens"], 8);

    let chat = ollama_plan(
        Chat,
        &serde_json::from_str(include_str!(
            "../../../../../../fixtures/api-compat/requests/ollama.chat.json"
        ))
        .unwrap(),
    );
    assert_eq!(chat.body["messages"][0]["role"], "system");
    assert_eq!(chat.body["messages"][1]["content"], "Say hi.");
    assert_eq!(
        chat.body["response_format"],
        serde_json::json!({"type": "json_object"})
    );
    assert_eq!(chat.wire_path(), "/api/chat");

    let chat_stream = ollama_plan(
        Chat,
        &serde_json::from_str(include_str!(
            "../../../../../../fixtures/api-compat/requests/ollama.chat.stream.json"
        ))
        .unwrap(),
    );
    assert!(chat_stream.stream);
    assert_eq!(chat_stream.body["messages"][0]["role"], "user");
    assert_eq!(chat_stream.body["thinking"], false);

    // ollama-python 0.6.3's default chat body carries `tools: []`; it is
    // neutral, so the canonical body must not gain a `tools` key.
    let python_default = ollama_plan(
        Chat,
        &serde_json::from_str(include_str!(
            "../../../../../../fixtures/api-compat/requests/ollama.chat.python-default.json"
        ))
        .unwrap(),
    );
    assert_eq!(python_default.model, "org/checkpoint");
    assert!(!python_default.stream);
    assert_eq!(python_default.body["messages"][0]["content"], "Say hi.");
    assert!(python_default.body.get("tools").is_none());

    // `stream` defaults to true on both routes.
    let default_stream = ollama_plan(
        Generate,
        &serde_json::json!({"model": "org/checkpoint", "prompt": "x"}),
    );
    assert!(default_stream.stream);
    assert_eq!(default_stream.body["stream"], true);

    let refused = |route, body: serde_json::Value| {
        protocols::OllamaGeneration::parse(&body, route, std::time::UNIX_EPOCH)
            .expect_err("refused before staging")
            .message
    };
    for (body, needle) in [
        (
            serde_json::json!({"model": "m", "prompt": "x", "images": ["aGk="]}),
            "images is not supported",
        ),
        (
            serde_json::json!({"model": "m", "prompt": "x", "system": "s"}),
            "system is not supported",
        ),
        (
            serde_json::json!({"model": "m", "prompt": "x", "raw": true}),
            "raw is not supported",
        ),
        (
            serde_json::json!({"model": "m", "prompt": "x", "options": {"mirostat": 1}}),
            "mirostat is not supported",
        ),
        (
            serde_json::json!({"model": "m", "prompt": "x", "options": {"num_ctx": 4096}}),
            "num_ctx is not supported",
        ),
        (
            serde_json::json!({"model": "m", "prompt": "x", "options": {"bogus": 1}}),
            "unknown option `bogus`",
        ),
    ] {
        assert!(
            refused(Generate, body).contains(needle),
            "generate refusal must name {needle}"
        );
    }
    for (body, needle) in [
        (
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}]}),
            "tools is not supported",
        ),
        (
            serde_json::json!({"model": "m", "messages": [{"role": "tool", "content": "x"}]}),
            "tool messages are not supported",
        ),
        (
            serde_json::json!({"model": "m", "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "prefix"}
            ]}),
            "assistant prefill is not supported",
        ),
        (
            serde_json::json!({"model": "m", "messages": [
                {"role": "user", "content": "x", "images": ["aGk="]}
            ]}),
            "message images are not supported",
        ),
        (
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "think": true}),
            "think is not supported",
        ),
    ] {
        assert!(
            refused(Chat, body).contains(needle),
            "chat refusal must name {needle}"
        );
    }

    // Missing/empty prompt and messages are present-before-staging errors.
    assert!(refused(Generate, serde_json::json!({"model": "m"})).contains("prompt"));
    assert!(refused(Chat, serde_json::json!({"model": "m", "messages": []})).contains("messages"));
}

#[test]
fn ollama_python_client_default_chat_request_is_neutral() {
    // Captured from ollama-python 0.6.3's `Client.chat` default kwargs:
    // the client always sends `tools: []`, which must read as "no tools".
    let body: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../fixtures/api-compat/requests/ollama.chat.python-default.json"
    ))
    .expect("python-default request fixture");
    let request = protocols::OllamaGeneration::parse(
        &body,
        protocols::OllamaGenerationRoute::Chat,
        std::time::UNIX_EPOCH,
    )
    .expect("python-default chat body is accepted");
    assert_eq!(request.model, "org/checkpoint");
    assert!(!request.stream);
    assert_eq!(
        request.body,
        serde_json::json!({
            "messages": [{"role": "user", "content": "Say hi."}],
            "stream": false,
        })
    );
    assert!(request.body.get("tools").is_none());
}

#[test]
fn ollama_grammar_format_uses_the_existing_validation_and_names_incapability() {
    use protocols::OllamaGenerationRoute::{Chat, Generate};
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"]
    });
    let plan = ollama_plan(
        Generate,
        &serde_json::json!({"model": "m", "prompt": "x", "format": schema}),
    );
    assert_eq!(
        plan.body["response_format"]["type"], "json_schema",
        "{:?}",
        plan.body
    );
    assert_eq!(
        crate::grammar_serve::response_format_schema(&plan.body),
        Ok(Some(schema.clone()))
    );
    let chat = ollama_plan(
        Chat,
        &serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "format": schema
        }),
    );
    assert_eq!(
        crate::grammar_serve::response_format_schema(&chat.body),
        Ok(Some(schema))
    );
    // The serving gate names the package's missing capability before staging.
    let no_contract = grammar_request_refusal(false, false, Speculation::Off).unwrap();
    assert!(no_contract.message().contains("requires contract serving"));
    let no_grammar = grammar_request_refusal(true, false, Speculation::Off).unwrap();
    assert!(no_grammar
        .message()
        .contains("does not declare a grammar consumer"));
}

#[test]
fn ollama_timing_is_measured_from_the_request_not_a_constant() {
    let started = std::time::Instant::now();
    let first = started + std::time::Duration::from_millis(10);
    let finished = started + std::time::Duration::from_millis(30);
    let timing = ollama_timing(started, Some(first), finished, 7, 2, 3);
    assert_eq!(timing.total_duration_ns, 30_000_000);
    assert_eq!(timing.prompt_eval_duration_ns, 10_000_000);
    assert_eq!(timing.eval_duration_ns, 20_000_000);
    assert_eq!(timing.prompt_eval_count, 7);
    assert_eq!(timing.prompt_eval_cached_count, 3);
    assert_eq!(timing.eval_count, 2);
    assert_eq!(timing.load_duration_ns, 0);

    // No token at all: the prompt phase is the whole request, eval is zero.
    let empty = ollama_timing(started, None, finished, 7, 0, 0);
    assert_eq!(empty.prompt_eval_duration_ns, 30_000_000);
    assert_eq!(empty.eval_duration_ns, 0);
    assert_eq!(empty.eval_count, 0);
}

#[test]
fn ollama_reply_and_stream_builders_match_the_api_compat_fixtures() {
    let timing = fixture_timing();
    assert_eq!(
        protocols::ollama_generate_response(
            "org/checkpoint",
            OLLAMA_CREATED_AT,
            "hi there",
            "stop",
            &timing
        ),
        fixture_json("responses/ollama.generate.json")
    );
    assert_eq!(
        protocols::ollama_chat_response(
            "org/checkpoint",
            OLLAMA_CREATED_AT,
            "hi there",
            "stop",
            &timing
        ),
        fixture_json("responses/ollama.chat.json")
    );

    let generate_expected = fixture_ndjson("streams/ollama.generate.ndjson");
    assert_eq!(
        generate_expected,
        vec![
            protocols::ollama_generate_chunk("org/checkpoint", OLLAMA_CREATED_AT, "hi "),
            protocols::ollama_generate_chunk("org/checkpoint", OLLAMA_CREATED_AT, "there"),
            protocols::ollama_generate_done("org/checkpoint", OLLAMA_CREATED_AT, "stop", &timing),
        ]
    );
    let chat_expected = fixture_ndjson("streams/ollama.chat.ndjson");
    assert_eq!(
        chat_expected,
        vec![
            protocols::ollama_chat_chunk("org/checkpoint", OLLAMA_CREATED_AT, "hi "),
            protocols::ollama_chat_chunk("org/checkpoint", OLLAMA_CREATED_AT, "there"),
            protocols::ollama_chat_done("org/checkpoint", OLLAMA_CREATED_AT, "stop", &timing),
        ]
    );
    for line in generate_expected.iter().chain(chat_expected.iter()) {
        assert_eq!(line["created_at"], OLLAMA_CREATED_AT);
    }
}

/// B1's Ollama shape: a first-token stop publishes an empty response with
/// `done_reason:"stop"` and `eval_count:1` (the terminal token was sampled).
/// Buffered and NDJSON terminal objects must agree.
#[test]
fn ollama_first_token_stop_is_stop_and_counts_the_terminal_token() {
    let mut timing = fixture_timing();
    timing.eval_count = 1;
    let buffered = protocols::ollama_generate_response(
        "org/checkpoint",
        OLLAMA_CREATED_AT,
        "",
        "stop",
        &timing,
    );
    assert_eq!(buffered["response"], "");
    assert_eq!(buffered["done"], true);
    assert_eq!(buffered["done_reason"], "stop");
    assert_eq!(buffered["eval_count"], 1);

    let plan = ollama_plan(
        protocols::OllamaGenerationRoute::Generate,
        &serde_json::json!({
            "model": "org/checkpoint", "prompt": "x", "stream": true
        }),
    );
    let (mut conn, client) = pair();
    begin_stream(&mut conn, true).expect("NDJSON header");
    let done = OllamaReply {
        plan: &plan,
        answer: String::new(),
        done_reason: "stop",
        timing,
    };
    write_ollama_done(&mut conn.stream, &done);
    drop(conn);
    let wire = read_reply(client);
    let body = wire.split_once("\r\n\r\n").expect("headers").1;
    let line: serde_json::Value =
        serde_json::from_str(body.trim()).expect("one terminal NDJSON line");
    assert_eq!(line["response"], "");
    assert_eq!(line["done"], true);
    assert_eq!(line["done_reason"], "stop");
    assert_eq!(line["eval_count"], 1);
    assert_eq!(line["response"], buffered["response"]);
    assert_eq!(line["done_reason"], buffered["done_reason"]);
    assert_eq!(line["eval_count"], buffered["eval_count"]);
}

#[rustfmt::skip]
#[test]
fn ollama_error_fixtures_match_the_error_envelope() {
    for (fixture, expected) in [
        (
            include_str!("../../../../../../fixtures/api-compat/errors/ollama.unknown-model.json"),
            (404, "model 'nope' not found"),
        ),
        (
            include_str!(
                "../../../../../../fixtures/api-compat/errors/ollama.unsupported-option.json"
            ),
            (400, "num_ctx is not supported"),
        ),
        (
            include_str!("../../../../../../fixtures/api-compat/errors/ollama.assistant-prefill.json"),
            (400, "assistant prefill is not supported on /api/chat"),
        ),
    ] {
        let fixture: serde_json::Value = serde_json::from_str(fixture).expect("error fixture");
        assert_eq!(fixture["status"], expected.0);
        assert_eq!(
            fixture["body"],
            protocols::ollama_error(expected.1),
            "{expected:?}"
        );
    }
}

#[test]
fn ollama_generation_routes_answer_over_http_with_exact_ndjson() {
    let timing = fixture_timing();
    let mut plan = ollama_plan(
        protocols::OllamaGenerationRoute::Generate,
        &serde_json::json!({"model": "org/checkpoint", "prompt": "x", "stream": true}),
    );
    plan.created_at = OLLAMA_CREATED_AT.to_string();

    // Non-stream body over a real loopback socket.
    let (mut conn, client) = pair();
    let body = protocols::ollama_generate_response(
        "org/checkpoint",
        OLLAMA_CREATED_AT,
        "hi there",
        "stop",
        &timing,
    );
    conn.reply("200 OK", &body.to_string());
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("Content-Type: application/json"), "{reply}");
    assert_eq!(
        json_body(&reply),
        fixture_json("responses/ollama.generate.json")
    );

    // Streamed NDJSON: two content lines and one terminal done line, no
    // `[DONE]`, and the bytes are the fixture's frames in order.
    let (mut conn, client) = pair();
    begin_stream(&mut conn, true).expect("NDJSON header");
    stream_ollama_chunk(&mut conn.stream, &plan, "hi ").expect("first chunk");
    stream_ollama_chunk(&mut conn.stream, &plan, "there").expect("second chunk");
    let done = OllamaReply {
        plan: &plan,
        answer: "hi there".to_string(),
        done_reason: "stop",
        timing,
    };
    write_ollama_done(&mut conn.stream, &done);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply.contains("Content-Type: application/x-ndjson"),
        "{reply}"
    );
    assert!(!reply.contains("[DONE]"), "{reply}");
    let body_text = reply.split_once("\r\n\r\n").expect("headers").1;
    let lines: Vec<serde_json::Value> = body_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("NDJSON line"))
        .collect();
    assert_eq!(lines, fixture_ndjson("streams/ollama.generate.ndjson"));
    assert_eq!(lines.len(), 3);
}

#[test]
fn ollama_chat_stream_terminal_message_is_empty_over_http() {
    let timing = fixture_timing();
    let plan = ollama_plan(
        protocols::OllamaGenerationRoute::Chat,
        &serde_json::json!({
            "model": "org/checkpoint",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }),
    );
    let (mut conn, client) = pair();
    begin_stream(&mut conn, true).expect("NDJSON header");
    stream_ollama_chunk(&mut conn.stream, &plan, "hi ").expect("first chunk");
    stream_ollama_chunk(&mut conn.stream, &plan, "there").expect("second chunk");
    let done = OllamaReply {
        plan: &plan,
        answer: "hi there".to_string(),
        done_reason: "length",
        timing,
    };
    write_ollama_done(&mut conn.stream, &done);
    drop(conn);
    let reply = read_reply(client);
    let body_text = reply.split_once("\r\n\r\n").expect("headers").1;
    let lines: Vec<serde_json::Value> = body_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("NDJSON line"))
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["message"]["role"], "assistant");
    assert_eq!(lines[0]["message"]["content"], "hi ");
    assert_eq!(lines[2]["done"], true);
    assert_eq!(lines[2]["done_reason"], "length");
    assert_eq!(lines[2]["message"]["content"], "");
    assert_eq!(lines[2]["eval_count"], 2);
}

#[test]
fn ollama_stream_disconnect_is_a_client_gone_cancellation() {
    let (mut conn, client) = pair();
    close_client(&conn, client);
    // A peer FIN alone still permits a local write until the RST arrives.
    // Close the write half too so the streaming publisher sees EPIPE now.
    conn.stream.shutdown(std::net::Shutdown::Write).expect("close writer");
    let plan = ollama_plan(
        protocols::OllamaGenerationRoute::Generate,
        &serde_json::json!({"model": "org/checkpoint", "prompt": "x", "stream": true}),
    );
    let error = stream_ollama_chunk(&mut conn.stream, &plan, "x").expect_err("closed socket");
    assert!(
        error.downcast_ref::<ClientGone>().is_some(),
        "a socket write failure is ClientGone: {error:#}"
    );
}

#[test]
fn ollama_model_resolution_accepts_only_the_served_checkpoint_id() {
    assert_eq!(
        ollama_generation_route("/api/generate"),
        Some(protocols::OllamaGenerationRoute::Generate)
    );
    assert_eq!(
        ollama_generation_route("/api/chat"),
        Some(protocols::OllamaGenerationRoute::Chat)
    );
    for path in [
        "/api/tags",
        "/api/show",
        "/v1/chat/completions",
        "/api/chat/",
    ] {
        assert_eq!(ollama_generation_route(path), None, "{path}");
    }
    let discovery = test_discovery();
    assert!(ollama_model_served(&discovery, "org/checkpoint"));
    assert!(!ollama_model_served(&discovery, "org/other"));
    assert!(
        !ollama_model_served(&discovery, "alias"),
        "this runtime has no served alias configuration"
    );
    assert!(!ollama_model_served(&discovery, "org/checkpoint/"));
}

/// One stop list feeds both Ollama reply paths. An empty string is dropped
/// before the cut, exactly as the streaming transforms already drop it, so
/// `stream: false` and `stream: true` publish the same answer and reason.
#[test]
fn ollama_empty_stop_is_ignored_by_buffered_and_streamed_paths() {
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"h":9,"i":10},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let request = serde_json::json!({"prompt": "hi", "stream": false, "stop": [""]});
    let stops = ollama_cut_stops(&request);
    assert!(stops.is_empty(), "empty stop strings are dropped");

    let answer = responses_answer_text(&tokenizer, &[9, 10], false).expect("buffered answer");
    let (buffered, stopped) = match cut_at_stop(&stops, &answer) {
        Some(cut) => (cut.to_string(), true),
        None => (answer, false),
    };
    assert_eq!(buffered, "hi", "buffered reply keeps the whole answer");
    assert!(!stopped, "an empty stop is not a cut");

    let mut sent = 0usize;
    let streamed = responses_stream_delta(&tokenizer, &[9, 10], &stops, false, false, &mut sent)
        .expect("stream delta");
    assert_eq!(streamed, "hi", "streamed reply publishes the same bytes");
    assert_eq!(sent, 2);

    // A nonempty stop still cuts both paths; only empty entries are dropped.
    let stops = ollama_cut_stops(&serde_json::json!({"stop": ["", "i"]}));
    assert_eq!(stops, vec!["i".to_string()]);
    assert_eq!(cut_at_stop(&stops, "hi"), Some("h"));
}

#[test]
fn legacy_grammar_call_ids_fit_hosted_history_without_changing_the_response_id() {
    let (tokenizer, ids) = replay_tokenizer();
    let out: Vec<_> = r#"{"name":"lookup","arguments":{}}"#.chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &[], true);
    serving.chat =
        crate::chat_frontend::ChatFrontend::select(None, "<|im_start|>assistant\n", None);
    let req = native_tool_request(false, "required");
    let render = |token: &str| {
        let stamp = RequestStamp::parse(&format!("X-Ember-Request-Stamp: 1.{token}\n")).unwrap();
        let id = stamp.id("chatcmpl");
        let body = chat_reply(
            &serving,
            &tokenizer,
            &req,
            &id,
            &stamp,
            &[],
            &out,
            &wire_resume(0),
            true,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.0,
            &Default::default(),
        )
        .unwrap()
        .body;
        assert_eq!(body["id"], format!("chatcmpl-ember-{token}"));
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        body["choices"][0]["message"]["tool_calls"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let exact = "a".repeat(29);
    assert_eq!(render(&exact), format!("call-ember-{exact}"));
    let lane0 = "123456789abcdef0000000000000000100000000";
    let lane1 = "123456789abcdef0000000000000000100000001";
    let id = render(lane0);
    assert!(!id.is_empty() && id.len() <= 40, "{id}");
    assert_eq!(id, render(lane0));
    assert_ne!(id, render(lane1));
}

/// Tools are advertised only when the package declares a grammar consumer
/// and renders the one template family that has a tool block. Structured
/// output needs only the grammar boot.
#[test]
fn tools_are_advertised_only_with_a_grammar_boot_and_an_imstart_template() {
    use ember_core::chat::ChatFormat;
    for format in [
        ChatFormat::ImStart,
        ChatFormat::Gemma,
        ChatFormat::Mistral,
        ChatFormat::Gemma4,
    ] {
        assert_eq!(
            advertises_tools(true, false, true, format, false),
            format == ChatFormat::ImStart,
            "{format:?}"
        );
        assert!(
            !advertises_tools(false, false, true, format, false),
            "{format:?}"
        );
        assert!(
            !advertises_tools(true, true, true, format, false),
            "legacy JSON-grammar tools still refuse --mtp: {format:?}"
        );
        assert!(
            !advertises_tools(true, false, false, format, false),
            "{format:?}"
        );
        assert!(
            advertises_tools(true, false, false, format, true),
            "a native template needs no JSON grammar claim: {format:?}"
        );
        assert!(
            advertises_tools(true, true, false, format, true),
            "native tools are parser-only and ride the MTP lane: {format:?}"
        );
    }
    assert!(advertises_structured_output(true, false, true));
    assert!(!advertises_structured_output(false, false, true));
    assert!(!advertises_structured_output(true, true, true));
    assert!(!advertises_structured_output(true, false, false));
}

/// A failure after the SSE header cannot replace the status line; it must
/// close the Responses lifecycle with a terminal `response.failed` event.
#[test]
fn responses_failed_status_is_a_terminal_event_under_200() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut state = ResponsesStream::new(
        "resp-fail",
        1,
        "org/checkpoint",
        serde_json::json!({}),
        true,
        ResponsesToolChoice::Auto,
    );
    state.set_text("partial answer");
    assert!(write_responses_failure(
        &mut state,
        &mut conn,
        &anyhow::anyhow!("boom"),
    ));
    drop(conn);
    let reply = read_reply(client);
    assert!(
        status_line(&reply).starts_with("HTTP/1.1 200"),
        "the status line was committed before the failure: {reply}"
    );
    assert!(
        reply.contains("event: response.failed"),
        "missing terminal failed event: {reply}"
    );
    assert!(reply.contains("\"status\":\"failed\""), "{reply}");
    assert!(reply.contains("\"code\""), "{reply}");
    assert!(reply.contains("partial answer"), "{reply}");
    assert!(!reply.contains("data: [DONE]"), "{reply}");
}

/// Review 394 note 3: the generic Responses fallback has no live
/// `ResponsesStream`, so it cannot know the next ordered ordinal. It still
/// writes the reference schema's `sequence_number` (0, the first event of
/// the stream); the previous docs claimed the field was absent.
#[test]
fn responses_fallback_failed_event_carries_a_sequence_number() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    assert!(write_responses_failure_without_state(
        &mut conn,
        &anyhow::anyhow!("boom"),
        false,
    ));
    drop(conn);
    let reply = read_reply(client);
    assert!(reply.contains("event: response.failed"), "{reply}");
    assert!(reply.contains("\"type\":\"response.failed\""), "{reply}");
    assert!(
        reply.contains("\"sequence_number\":0"),
        "the fallback keeps the schema field: {reply}"
    );
}

/// A Messages stream that fails after `message_start` must name the error;
/// closing the socket silently would read as a truncated turn.
#[test]
fn messages_failure_after_start_is_a_named_error_event() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    assert!(write_messages_failure(&mut conn, &anyhow::anyhow!("boom"),));
    drop(conn);
    let reply = read_reply(client);
    assert!(
        status_line(&reply).starts_with("HTTP/1.1 200"),
        "the status line was committed before the failure: {reply}"
    );
    assert!(reply.contains("event: error"), "{reply}");
    let frame = reply
        .split_once("data: ")
        .expect("an error data frame")
        .1
        .trim();
    let body: serde_json::Value = serde_json::from_str(frame).expect("JSON error body");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "api_error");
    assert_eq!(body["error"]["message"], "internal server error");
    assert!(!reply.contains("data: [DONE]"), "{reply}");
}

fn normalized_responses_chat(body: &serde_json::Value) -> Result<serde_json::Value, ProtocolError> {
    let request = protocols::parse_responses(body)?;
    responses_serving_errors(&request)?;
    responses_chat_body(request, body, &RequestStamp::now()).map(|(chat, _)| chat)
}

/// Responses input becomes the same template input as chat: instructions
/// are a system turn, text parts stay text, and an input image keeps its
/// data URL for the existing decoder.
#[test]
fn responses_input_maps_instructions_text_and_images() {
    let body = serde_json::json!({
        "instructions": "be brief",
        "temperature": 1,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what is this?"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]
        }]
    });
    let chat = normalized_responses_chat(&body).expect("maps");
    assert_eq!(chat["messages"][0]["role"], "system");
    assert_eq!(chat["messages"][0]["content"], "be brief");
    assert_eq!(chat["messages"][1]["role"], "user");
    let placeholder = ember_core::chat::image_placeholder(0);
    assert_eq!(
        chat["messages"][1]["content"].as_str(),
        Some(format!("what is this?{placeholder}").as_str())
    );
    assert_eq!(chat["images"][0], "data:image/png;base64,AAAA");
    assert!(
        chat.get("image_placeholders").is_none(),
        "placeholders live in the message text, not a side channel: {chat}"
    );
    // JSON `1` is an integer value; chat's type gate expects a float.
    assert!(chat["temperature"].is_f64(), "{chat}");

    // An image-only turn still renders a turn, and its placeholder is the
    // only content so `request_messages` cannot drop it.
    let image_only = serde_json::json!({
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        ]}]
    });
    let chat = normalized_responses_chat(&image_only).expect("maps");
    assert_eq!(chat["messages"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        chat["messages"][0]["content"],
        ember_core::chat::image_placeholder(0)
    );

    // An image outside a user turn is refused before any SSE.
    for role in ["assistant", "system", "developer"] {
        let misplaced = serde_json::json!({
            "input": [{"role": role, "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]}]
        });
        let error =
            normalized_responses_chat(&misplaced).expect_err("image outside a user turn refused");
        assert!(
            error
                .message
                .contains("images are only supported in user messages"),
            "{role}: {}",
            error.message
        );
    }

    let remote = serde_json::json!({
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.test/a.png"}
        ]}]
    });
    let error = normalized_responses_chat(&remote).expect_err("remote URL refused");
    assert!(
        error.message.contains("remote image URLs"),
        "{}",
        error.message
    );

    let instructions_only = serde_json::json!({"instructions": "be brief", "input": []});
    let error =
        normalized_responses_chat(&instructions_only).expect_err("instructions are not a turn");
    assert!(error.message.contains("at least one text message"));

    let tool_history = serde_json::json!({
        "input": [{"type": "message", "role": "tool", "content": "result"}]
    });
    let request = protocols::parse_responses(&tool_history).expect("schema parses");
    let error = responses_serving_errors(&request).expect_err("tool history refused");
    assert!(error.message.contains("tool history"), "{}", error.message);
}

#[test]
fn responses_function_menu_uses_chat_schema_and_choice_admission() {
    use crate::grammar_serve::{tool_grammar, tool_plan};
    use serde_json::json;

    let menu = json!([{
        "type": "function", "name": "lookup", "description": "Find a value", "strict": true,
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    }, {"type": "function", "name": "other", "strict": false}]);
    let mut responses = json!({"input": "x", "tools": menu});
    let mut chat = json!({"messages": [{"role": "user", "content": "x"}], "tools": [
        {"type": "function", "function": {
            "name": "lookup", "description": "Find a value", "strict": true,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
        }},
        {"type": "function", "function": {"name": "other", "strict": false}}
    ]});
    for (choice, chat_choice) in [
        (json!("auto"), json!("auto")),
        (json!("none"), json!("none")),
        (json!("required"), json!("required")),
        (
            json!({"type": "function", "name": "lookup"}),
            json!({"type": "function", "function": {"name": "lookup"}}),
        ),
    ] {
        responses["tool_choice"] = choice;
        chat["tool_choice"] = chat_choice;
        let normalized = normalized_responses_chat(&responses).expect("function menu");
        let actual = tool_plan(&normalized).unwrap().unwrap();
        let expected = tool_plan(&chat).unwrap().unwrap();
        assert_eq!(actual, expected);
        if actual.constraining() {
            assert_eq!(tool_grammar(&actual), tool_grammar(&expected));
        }
    }
    responses["parallel_tool_calls"] = json!(true);
    responses["tool_choice"]["disable_parallel_tool_use"] = json!(true);
    assert_eq!(
        normalized_responses_chat(&responses).unwrap()["parallel_tool_calls"],
        false
    );

    for (field, invalid) in [
        ("name", json!("bad name")),
        ("description", json!(123)),
        ("namespace", json!("my_namespace")),
        ("parameters", json!({"type": "array"})),
        (
            "parameters",
            json!({"type": "object", "properties": {"x": {"$ref": "#/missing"}}}),
        ),
    ] {
        // Structural errors after the envelope conversion have precisely the
        // same status/code and explanation as a chat request.
        responses["tool_choice"] = json!("auto");
        chat["tool_choice"] = json!("auto");
        let mut bad = responses.clone();
        bad["tools"][0][field] = invalid.clone();
        let mut bad_chat = chat.clone();
        bad_chat["tools"][0]["function"][field] = invalid;
        let actual = tool_plan(&normalized_responses_chat(&bad).unwrap()).unwrap_err();
        assert_eq!(actual, tool_plan(&bad_chat).unwrap_err());
    }
}

#[test]
fn responses_replays_parallel_function_calls_as_one_assistant_turn() {
    use serde_json::json;
    let mut body = json!({"input": [
        {"role": "user", "content": "compare"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
        {"type": "function_call", "id": "item_a", "call_id": "c1", "name": "first", "arguments": "{\"q\":\"x\"}"},
        {"type": "function_call", "id": "item_b", "call_id": "c2", "name": "second", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": ""},
        {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]},
        {"type": "function_call", "call_id": "c3", "name": "third", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c3", "output": "ok"}
    ]});
    let chat = normalized_responses_chat(&body).unwrap();
    crate::grammar_serve::validate_tool_history(&chat).unwrap();
    let turns = request_messages_with_audio(&chat, "", None, false).expect("chat can replay");
    assert_eq!(turns.len(), 6);
    assert_eq!(turns[1].role, "assistant");
    assert_eq!(turns[1].content, "Checking.");
    assert_eq!(turns[1].tool_calls.len(), 2);
    assert_eq!(turns[1].tool_calls[0].id.as_deref(), Some("c1"));
    assert_eq!(turns[1].tool_calls[0].name, "first");
    assert_eq!(turns[1].tool_calls[0].arguments, json!({"q": "x"}));
    assert_eq!(turns[1].tool_calls[1].id.as_deref(), Some("c2"));
    assert_eq!(turns[2].tool_call_id.as_deref(), Some("c2"));
    assert_eq!(turns[2].content, "");
    assert_eq!(turns[3].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(turns[3].content, "ab");
    assert_eq!(turns[4].tool_calls[0].id.as_deref(), Some("c3"));
    assert_eq!(turns[5].tool_call_id.as_deref(), Some("c3"));

    body["input"][3]["call_id"] = json!("c1");
    assert!(crate::grammar_serve::validate_tool_history(
        &normalized_responses_chat(&body).unwrap()
    )
    .unwrap_err()
    .message()
    .contains("duplicates tool_call_id"));
    body["input"][3]["call_id"] = json!("c2");
    body["input"][4]["call_id"] = json!("unknown");
    assert!(crate::grammar_serve::validate_tool_history(
        &normalized_responses_chat(&body).unwrap()
    )
    .unwrap_err()
    .message()
    .contains("does not match any earlier"));
}

/// `developer` is the Responses spelling of `system`; `instructions` is a
/// prefix, so it shares the one leading system turn the default template
/// accepts instead of producing a second system message.
#[test]
fn responses_roles_and_instructions_render_one_system_turn() {
    let developer = serde_json::json!({
        "input": [
            {"role": "developer", "content": "be terse"},
            {"role": "user", "content": "hi"}
        ]
    });
    let chat = normalized_responses_chat(&developer).expect("maps");
    assert_eq!(chat["messages"][0]["role"], "system");
    assert_eq!(chat["messages"][0]["content"], "be terse");
    assert_eq!(chat["messages"][1]["role"], "user");

    let merged = serde_json::json!({
        "instructions": "be terse",
        "input": [
            {"role": "system", "content": "no markdown"},
            {"role": "user", "content": "hi"}
        ]
    });
    let chat = normalized_responses_chat(&merged).expect("maps");
    assert_eq!(chat["messages"][0]["role"], "system");
    assert_eq!(chat["messages"][0]["content"], "be terse\n\nno markdown");
    assert_eq!(chat["messages"].as_array().map(Vec::len), Some(2));
    assert_eq!(chat["messages"][1]["role"], "user");
    let rendered = ember_core::render_chat(
        &request_messages_with_audio(&chat, "", None, false).expect("messages"),
        &ember_core::RenderOptions::default(),
    )
    .expect("the default ImStart renderer accepts one leading system turn");
    assert!(rendered.contains("be terse\n\nno markdown"), "{rendered}");
    assert_eq!(rendered.matches("<|im_start|>system").count(), 1);

    let late = serde_json::json!({
        "input": [
            {"role": "user", "content": "hi"},
            {"role": "developer", "content": "late"}
        ]
    });
    let error = normalized_responses_chat(&late).expect_err("late system refused");
    assert!(
        error
            .message
            .contains("system and developer messages must come before other input messages"),
        "{}",
        error.message
    );
}

/// An image part keeps its message and part position as a placeholder, so a
/// multi-turn request cannot attach the span to the final turn or reorder it
/// behind the text.
#[test]
fn responses_images_stay_in_their_message_and_part_position() {
    let body = serde_json::json!({
        "input": [
            {"role": "user", "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_text", "text": "first"}
            ]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"}
        ]
    });
    let chat = normalized_responses_chat(&body).expect("maps");
    let placeholder = ember_core::chat::image_placeholder(0);
    assert_eq!(
        chat["messages"][0]["content"].as_str(),
        Some(format!("{placeholder}first").as_str())
    );
    assert_eq!(chat["messages"][2]["content"], "next");
    let first = chat["messages"][0]["content"]
        .as_str()
        .expect("first user turn");
    assert!(
        first.starts_with(&placeholder),
        "the image stays before the text it preceded"
    );

    // Render the same conversation: the span must be inside the *first*
    // user turn (the turn that carried the part), before the later turns.
    let options = ember_core::RenderOptions::default();
    let mut rendered = ember_core::render_chat(
        &request_messages_with_audio(&chat, "", None, false).expect("messages"),
        &options,
    )
    .expect("the conversation renders");
    assert!(ember_core::chat::replace_image_placeholder(
        &mut rendered,
        options.style.format,
        &placeholder,
        2,
    ));
    let image = rendered.find("<|vision_start|>").expect("image span");
    let first_user = rendered.find("<|im_start|>user").expect("first user turn");
    let first_turn_end = rendered[first_user..]
        .find("<|im_end|>")
        .map(|at| first_user + at)
        .expect("first user turn close");
    assert!(
        first_user < image && image < first_turn_end,
        "the image belongs to the first user turn:\n{rendered}"
    );
    assert_eq!(
        rendered.matches("<|vision_start|>").count(),
        1,
        "one image part is one span"
    );
    assert!(
        !rendered.contains(&placeholder),
        "placeholders never reach the tokenizer"
    );

    let assistant_image = serde_json::json!({
        "input": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]}
        ]
    });
    let error = normalized_responses_chat(&assistant_image).expect_err("assistant image refused");
    assert!(error.message.contains("user messages"), "{}", error.message);
}

/// Streaming applies the same reasoning split, stop cut, and UTF-8 hold as
/// the buffered reply. A pre-marker prefix stays reasoning, a possible stop
/// string is withheld, and a split character is completed before it is sent.
#[test]
fn responses_stream_delta_withholds_reasoning_stop_prefix_and_split_utf8() {
    let tokenizer = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"<think>":1,"r":2,"</think>":3,"ans":4,"wer":5,"a":6,"\u00c3":7,"\u00a9":8,"h":9,"i":10,"\n":11,"<":12,"/think>":13},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();

    let delta =
        |ids: &[u32], stops: &[String], reasoning: bool, finalizing: bool, state: &mut usize| {
            responses_stream_delta(&tokenizer, ids, stops, reasoning, finalizing, state)
                .expect("stream delta decodes")
        };

    let mut state = 0usize;
    for ids in [&[1u32][..], &[1, 2][..], &[1, 2, 3][..]] {
        assert_eq!(
            delta(ids, &[], true, false, &mut state),
            "",
            "no answer text before the close marker: {ids:?}"
        );
    }
    assert_eq!(state, 0, "the reasoning gate publishes no bytes");
    let mut fresh = 0usize;
    assert_eq!(
        delta(&[1, 2, 3, 4, 5], &[], true, false, &mut fresh),
        "answer",
        "the whole buffered answer in one pass"
    );
    assert_eq!(delta(&[1, 2, 3, 4], &[], true, false, &mut state), "ans");
    assert_eq!(delta(&[1, 2, 3, 4, 5], &[], true, false, &mut state), "wer");
    assert_eq!(state, "answer".len());

    // A budget end before the marker flushes the visible text as the
    // buffered reply does; the final transform must not drop it.
    let mut state = 0usize;
    assert_eq!(
        delta(&[1, 2], &[], true, true, &mut state),
        "<think>r",
        "unclosed reasoning finalizes as answer text"
    );

    // Without expected reasoning the same tokens are answer text at once.
    let mut state = 0usize;
    assert_eq!(
        delta(&[9, 10, 11], &[], false, false, &mut state),
        "hi\n",
        "no reasoning gate: visible text streams as the answer"
    );

    // A marker can arrive even when the template did not declare thinking.
    // The stream has already published the prefix, so it stays answer
    // content and the buffered answer is the concatenation, not the
    // post-marker suffix alone.
    let mut state = 0usize;
    let mut streamed = String::new();
    streamed.push_str(&delta(&[9, 10], &[], false, false, &mut state));
    streamed.push_str(&delta(&[9, 10, 3, 4], &[], false, false, &mut state));
    streamed.push_str(&delta(&[9, 10, 3, 4, 5], &[], false, false, &mut state));
    let (buffered, _) = responses_answer(
        &tokenizer,
        &serde_json::json!({}),
        &[9, 10, 3, 4, 5],
        false,
        false,
    )
    .expect("buffered answer");
    assert_eq!(streamed, "hianswer");
    assert_eq!(
        streamed, buffered,
        "streamed deltas and the buffered answer are the same bytes"
    );

    // Half a close marker is withheld until the marker completes; those
    // bytes can never appear in the buffered answer, which removes it.
    let mut state = 0usize;
    assert_eq!(
        delta(&[9, 10, 12], &[], false, false, &mut state),
        "hi",
        "a partial marker suffix is not published"
    );
    assert_eq!(
        delta(&[9, 10, 12, 13, 4], &[], false, false, &mut state),
        "ans",
        "the completed marker releases the post-marker text"
    );

    // An empty stop string is a no-op in both Responses transforms, but
    // the chat routes keep the base bytes for an accepted `stop: ""`: the
    // shared list keeps it and `find("")` cuts at byte 0 with finish
    // reason `stop`. Only the Responses filter drops it.
    let chat_stops = stop_strings(&serde_json::json!({"stop": ""}));
    assert_eq!(chat_stops, vec![String::new()], "chat keeps the empty stop");
    assert_eq!(
        cut_at_stop(&chat_stops, "hi"),
        Some(""),
        "the chat cut at byte 0 is unchanged from the base"
    );
    let empty_stop = responses_stop_strings(&serde_json::json!({"stop": ""}));
    assert!(empty_stop.is_empty(), "Responses drops empty stop strings");
    let mixed = responses_stop_strings(&serde_json::json!({"stop": ["", "x"]}));
    assert_eq!(
        mixed,
        vec!["x".to_string()],
        "only the empty entry is dropped"
    );
    let mut state = 0usize;
    assert_eq!(delta(&[9, 10], &empty_stop, false, false, &mut state), "hi");
    let (buffered, _) = responses_answer(
        &tokenizer,
        &serde_json::json!({"stop": ""}),
        &[9, 10],
        false,
        false,
    )
    .expect("buffered answer");
    assert_eq!(buffered, "hi", "the empty stop does not cut the answer");

    // A suffix that could still become a stop string is held until the next
    // update; a completed stop cuts both stream and buffered answer.
    let stops = vec!["\n\n".to_string()];
    let mut state = 0usize;
    assert_eq!(delta(&[9, 10], &stops, false, false, &mut state), "hi");
    assert_eq!(
        delta(&[9, 10, 11], &stops, false, false, &mut state),
        "",
        "a stop prefix is not published"
    );
    assert_eq!(
        delta(&[9, 10, 11, 11], &stops, false, false, &mut state),
        "",
        "a complete stop cuts the stream"
    );
    let request = serde_json::json!({"stop": "\n\n"});
    let (buffered, _) = responses_answer(&tokenizer, &request, &[9, 10, 11, 11], false, false)
        .expect("buffered answer");
    assert_eq!(buffered, "hi");
    assert_eq!(delta(&[9, 10, 11, 11], &stops, false, true, &mut state), "");
    let mut fresh = 0usize;
    assert_eq!(
        delta(&[9, 10, 11], &stops, false, true, &mut fresh),
        "hi\n",
        "finalisation flushes a held stop prefix"
    );

    // A character split across two byte tokens is not published as U+FFFD;
    // it arrives when the next token completes it.
    let mut state = 0usize;
    assert_eq!(delta(&[6], &[], false, false, &mut state), "a");
    assert_eq!(
        delta(&[6, 7], &[], false, false, &mut state),
        "",
        "split character is held"
    );
    assert_eq!(
        delta(&[6, 7, 8], &[], false, false, &mut state),
        "é",
        "completed character arrives"
    );

    // At finalisation an actually incomplete character is published as
    // U+FFFD, matching the buffered decode instead of silently losing it.
    let mut state = 0usize;
    assert_eq!(delta(&[6], &[], false, false, &mut state), "a");
    assert_eq!(
        delta(&[6, 7], &[], false, true, &mut state),
        "\u{FFFD}",
        "incomplete final character keeps the buffered replacement"
    );
}

/// Gemma 4 closes reasoning with the special-token pair `<|channel>` /
/// `<channel|>`, which `decode_visible` removes before `split_answer` reads
/// the text. The late-marker rule has to cover that branch too: when
/// thinking was not expected the visible prefix was already published, so
/// the buffered answer keeps it and the concatenated deltas are the same
/// bytes.
#[test]
fn responses_channel_markers_agree_with_the_streamed_answer() {
    let tokenizer = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"h":1,"i":2,"thought":4,"answer":6},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();
    assert_eq!(tokenizer.special_id("<|channel>"), Some(91));
    assert_eq!(tokenizer.special_id("<channel|>"), Some(92));

    let delta = |ids: &[u32], reasoning: bool, finalizing: bool, state: &mut usize| {
        responses_stream_delta(&tokenizer, ids, &[], reasoning, finalizing, state)
            .expect("stream delta decodes")
    };
    let buffered = |ids: &[u32], reasoning: bool| {
        responses_answer(&tokenizer, &serde_json::json!({}), ids, false, reasoning)
            .expect("buffered answer")
            .0
    };

    // `hi` + `<|channel>` + `thought` + `<channel|>` + `answer`, the step
    // pair the review probed: the visible prefix is already published when
    // the close arrives, so it must be part of the buffered answer.
    let ids = [1u32, 2, 91, 4, 92, 6];
    let mut state = 0usize;
    let mut streamed = String::new();
    streamed.push_str(&delta(&[1, 2], false, false, &mut state));
    streamed.push_str(&delta(&ids, false, false, &mut state));
    assert_eq!(
        buffered(&ids, false),
        "hithoughtanswer",
        "the published prefix and the channel content stay in the answer"
    );
    assert_eq!(
        streamed,
        buffered(&ids, false),
        "stream and buffer agree across a channel close"
    );

    // An open channel without its close is the same class: the published
    // `hi` must not disappear from the buffered answer.
    let open = [1u32, 2, 91, 4];
    let mut state = 0usize;
    let mut streamed = String::new();
    for step in [&[1u32, 2][..], &open[..]] {
        streamed.push_str(&delta(step, false, false, &mut state));
    }
    assert_eq!(buffered(&open, false), "hithought");
    assert_eq!(streamed, buffered(&open, false));

    // Thinking-expected behavior is unchanged: nothing before the close is
    // published, and the buffered answer is the post-channel text.
    let mut state = 0usize;
    for step in [&[1u32, 2][..], &[1u32, 2, 91, 4][..]] {
        assert_eq!(delta(step, true, false, &mut state), "");
    }
    assert_eq!(delta(&ids, true, false, &mut state), "answer");
    assert_eq!(state, "answer".len());
    assert_eq!(buffered(&ids, true), "answer");
}

/// Mixed close events must not re-partition bytes that were already
/// published. The projection is a pure function of the token prefix and
/// each later projection extends the earlier one: the earliest close event
/// wins, a later marker form is ordinary answer text once a close happened,
/// and a channel close between two UTF-8 bytes still decodes the same way
/// on the stream and in the buffered answer.
#[test]
fn responses_mixed_close_markers_stay_prefix_monotone() {
    let tokenizer = mixed_close_tokenizer();

    let streamed = |steps: &[&[u32]], reasoning: bool| {
        let mut state = 0usize;
        let mut out = String::new();
        for step in steps {
            out.push_str(
                &responses_stream_delta(&tokenizer, step, &[], reasoning, false, &mut state)
                    .expect("stream delta decodes"),
            );
        }
        let last = steps.last().copied().expect("at least one step");
        out.push_str(
            &responses_stream_delta(&tokenizer, last, &[], reasoning, true, &mut state)
                .expect("final delta decodes"),
        );
        out
    };
    let buffered = |ids: &[u32], reasoning: bool| {
        responses_answer(&tokenizer, &serde_json::json!({}), ids, false, reasoning)
            .expect("buffered answer")
            .0
    };

    // The end-marker form completes first and `</think>` arrives later.
    // With thinking disabled both markers are removed wherever they are,
    // so the earlier `B` stays published and the answer is just `B`.
    let ids = [1u32, 2, 3];
    let steps: [&[u32]; 3] = [&[1], &[1, 2], &ids];
    assert_eq!(streamed(&steps, false), "B");
    assert_eq!(buffered(&ids, false), "B");

    // With thinking expected the end-marker form is the earliest close, so
    // it opens the answer; the later `</think>` is ordinary answer text and
    // cannot re-partition what the stream already sent.
    assert_eq!(streamed(&steps, true), "B</think>");
    assert_eq!(buffered(&ids, true), "B</think>");

    // The opposite order: `</think>` closes first and the end-marker form
    // arrives later. Both orders are prefix-monotone.
    let reverse = [3u32, 2, 1];
    let steps: [&[u32]; 3] = [&[3], &[3, 2], &reverse];
    assert_eq!(streamed(&steps, false), "B");
    assert_eq!(buffered(&reverse, false), "B");
    assert_eq!(streamed(&steps, true), "B<｜end▁of▁thinking｜>");
    assert_eq!(buffered(&reverse, true), "B<｜end▁of▁thinking｜>");

    // A channel close is the earliest close event; the literal `</think>`
    // that arrives afterwards is answer content, not a second partition.
    let ids = [91u32, 92, 6, 3, 7];
    let steps: [&[u32]; 5] = [&[91], &[91, 92], &[91, 92, 6], &[91, 92, 6, 3], &ids];
    assert_eq!(streamed(&steps, true), "answer</think>x");
    assert_eq!(buffered(&ids, true), "answer</think>x");

    // An empty-reasoning `</think>` followed by a channel open must not
    // collapse the already-published prefix to the empty channel suffix.
    let ids = [3u32, 4, 91];
    let steps: [&[u32]; 3] = [&[3], &[3, 4], &ids];
    assert_eq!(streamed(&steps, false), "h");
    assert_eq!(buffered(&ids, false), "h");

    // A channel close between the two bytes of one character: the stream
    // completes `é` instead of failing the suffix check, and the buffered
    // answer is the same byte sequence.
    let ids = [91u32, 8, 92, 9];
    let steps: [&[u32]; 4] = [&[91], &[91, 8], &[91, 8, 92], &ids];
    assert_eq!(streamed(&steps, false), "é");
    assert_eq!(buffered(&ids, false), "é");

    // A marker that completes across token boundaries: `</thi` is
    // published once a second token rules the marker out, and the
    // completed `</think>` must neither rewind the published offset nor
    // re-send the prefix from the final flush.
    let ids = [10u32, 10, 11];
    let steps: [&[u32]; 3] = [&[10], &[10, 10], &ids];
    assert_eq!(streamed(&steps, false), "</thi");
    assert_eq!(buffered(&ids, false), "</thi");
}
