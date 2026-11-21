//! The `protocol` serve tests; moved out of `serve.rs` unchanged (wave 3).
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
// ---- HTTP failure routing (CPU-only) -------------------------------------
//
// The request path is GPU-bound, but the seam that decides what a failed
// request looks like is not: these tests drive the same NetConn/note_failure
// code the server uses over a real loopback socket.

/// A connected loopback pair: (server side, client side).
pub(crate) fn pair() -> (NetConn, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (NetConn::new(server), client)
}

pub(crate) fn read_reply(mut client: TcpStream) -> String {
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("read timeout");
    let mut bytes = Vec::new();
    let _ = client.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Assert nothing is readable on the client yet: a held lane published no
/// byte. A closed peer (`Ok(0)`) is also "nothing".
pub(crate) fn assert_no_bytes(client: &mut TcpStream) {
    client
        .set_read_timeout(Some(Duration::from_millis(50)))
        .expect("read timeout");
    let mut byte = [0u8; 64];
    match client.read(&mut byte) {
        Ok(0) => {}
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) => {}
        Ok(n) => panic!(
            "a held lane published {n} byte(s): {:?}",
            String::from_utf8_lossy(&byte[..n])
        ),
        Err(error) => panic!("read: {error}"),
    }
}

/// Read the bytes already on the socket without waiting for close.
pub(crate) fn read_available(client: &mut TcpStream) -> String {
    client
        .set_read_timeout(Some(Duration::from_millis(50)))
        .expect("read timeout");
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match client.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(error) => panic!("read: {error}"),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(crate) fn status_line(reply: &str) -> &str {
    reply.lines().next().expect("a status line")
}

pub(crate) fn json_body(reply: &str) -> serde_json::Value {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    serde_json::from_str(body).expect("a JSON body")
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

pub(crate) fn test_discovery() -> OllamaDiscovery {
    OllamaDiscovery {
        model_id: "org/checkpoint".into(),
        context_length: 8192,
        vocab_size: 1024,
        vision: false,
        audio: false,
        tools: false,
        thinking: false,
        identity: b"identity".into(),
    }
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

// ---- Ollama generation (CPU / loopback) --------------------------------

pub(crate) const OLLAMA_CREATED_AT: &str = "2026-10-28T12:34:56.123456789Z";

pub(crate) fn fixture_json(path: &str) -> serde_json::Value {
    let text = match path {
        "responses/ollama.generate.json" => {
            include_str!("../../../../../fixtures/api-compat/responses/ollama.generate.json")
        }
        "responses/ollama.chat.json" => {
            include_str!("../../../../../fixtures/api-compat/responses/ollama.chat.json")
        }
        "streams/ollama.generate.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.generate.ndjson")
        }
        "streams/ollama.chat.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.chat.ndjson")
        }
        other => panic!("unknown fixture {other}"),
    };
    serde_json::from_str(text).expect("fixture JSON")
}

pub(crate) fn fixture_ndjson(path: &str) -> Vec<serde_json::Value> {
    let text = match path {
        "streams/ollama.generate.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.generate.ndjson")
        }
        "streams/ollama.chat.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.chat.ndjson")
        }
        other => panic!("unknown fixture {other}"),
    };
    text.lines()
        .map(|line| {
            assert!(!line.trim().is_empty(), "blank NDJSON line in {path}");
            serde_json::from_str(line).expect("NDJSON line")
        })
        .collect()
}

pub(crate) fn fixture_timing() -> protocols::OllamaTiming {
    protocols::OllamaTiming {
        total_duration_ns: 30_000_000,
        load_duration_ns: 0,
        prompt_eval_count: 7,
        prompt_eval_cached_count: 3,
        prompt_eval_duration_ns: 10_000_000,
        eval_count: 2,
        eval_duration_ns: 20_000_000,
    }
}

pub(crate) fn ollama_plan(
    route: protocols::OllamaGenerationRoute,
    body: &serde_json::Value,
) -> protocols::OllamaGeneration {
    protocols::OllamaGeneration::parse(body, route, std::time::UNIX_EPOCH)
        .expect("valid Ollama generation request")
}

#[test]
fn ollama_generation_plans_map_controls_and_refuse_the_rest() {
    use protocols::OllamaGenerationRoute::{Chat, Generate};
    let generate = ollama_plan(
        Generate,
        &serde_json::from_str(include_str!(
            "../../../../../fixtures/api-compat/requests/ollama.generate.json"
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
            "../../../../../fixtures/api-compat/requests/ollama.generate.stream.json"
        ))
        .unwrap(),
    );
    assert!(generate_stream.stream);
    assert_eq!(generate_stream.body["max_tokens"], 8);

    let chat = ollama_plan(
        Chat,
        &serde_json::from_str(include_str!(
            "../../../../../fixtures/api-compat/requests/ollama.chat.json"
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
            "../../../../../fixtures/api-compat/requests/ollama.chat.stream.json"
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
            "../../../../../fixtures/api-compat/requests/ollama.chat.python-default.json"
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
        "../../../../../fixtures/api-compat/requests/ollama.chat.python-default.json"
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
    let no_contract = grammar_request_refusal(false, false, false).unwrap();
    assert!(no_contract.message().contains("requires contract serving"));
    let no_grammar = grammar_request_refusal(true, false, false).unwrap();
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

#[test]
fn ollama_error_fixtures_match_the_error_envelope() {
    for (fixture, expected) in [
        (
            include_str!("../../../../../fixtures/api-compat/errors/ollama.unknown-model.json"),
            (404, "model 'nope' not found"),
        ),
        (
            include_str!(
                "../../../../../fixtures/api-compat/errors/ollama.unsupported-option.json"
            ),
            (400, "num_ctx is not supported"),
        ),
        (
            include_str!("../../../../../fixtures/api-compat/errors/ollama.assistant-prefill.json"),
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
fn ollama_refusals_answer_the_ollama_envelope_over_http() {
    let error = protocols::OllamaGeneration::parse(
        &serde_json::json!({
            "model": "m",
            "prompt": "x",
            "options": {"num_ctx": 1}
        }),
        protocols::OllamaGenerationRoute::Generate,
        std::time::UNIX_EPOCH,
    )
    .expect_err("num_ctx is refused");
    assert_eq!(error.status, 400);
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        error.status,
        super::status_line(error.status),
        &error.message,
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert!(body["error"]
        .as_str()
        .is_some_and(|message| message.contains("num_ctx is not supported")));
    assert_eq!(metrics.errors, 1);

    // Unknown model: the same 404 body `/api/show` produces.
    let (mut conn, client) = pair();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        404,
        super::status_line(404),
        "model 'nope' not found",
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 404"), "{reply}");
    assert_eq!(
        json_body(&reply),
        protocols::ollama_error("model 'nope' not found")
    );

    // Malformed JSON is the same envelope and a 400, never an empty 200.
    let parse_error = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let (mut conn, client) = pair();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        400,
        super::status_line(400),
        &format!("invalid JSON request: {parse_error}"),
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(json_body(&reply)["error"]
        .as_str()
        .is_some_and(|message| message.contains("invalid JSON request")));

    // Auth keeps the existing OpenAI-shaped 401 body for `/api/*`, and the
    // body is what the real auth seam writes.
    let auth = protocols::authorize(WireProtocol::Ollama, Some("key"), None, None)
        .expect_err("missing auth");
    assert_eq!(auth["error"]["type"], "authentication_error");
    assert!(auth["error"]["message"].is_string());
    let (mut conn, client) = pair();
    conn.write_error("401 Unauthorized", &auth.to_string());
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 401"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["type"], "authentication_error");
}

#[test]
fn ollama_stream_disconnect_is_a_client_gone_cancellation() {
    let (mut conn, client) = pair();
    client.shutdown(std::net::Shutdown::Both).expect("shutdown");
    drop(client);
    let plan = ollama_plan(
        protocols::OllamaGenerationRoute::Generate,
        &serde_json::json!({"model": "org/checkpoint", "prompt": "x", "stream": true}),
    );
    let mut failure = None;
    for _ in 0..20 {
        match stream_ollama_chunk(&mut conn.stream, &plan, "x") {
            Ok(()) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
    }
    let error = failure.expect("the peer is gone");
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

/// The generic Responses fallback has no live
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
    let request = protocols::parse_responses(&body).expect("valid");
    let chat = responses_chat_body(&request, &body).expect("maps");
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
    let request = protocols::parse_responses(&image_only).expect("valid");
    let chat = responses_chat_body(&request, &image_only).expect("maps");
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
        let request = protocols::parse_responses(&misplaced).expect("schema parses");
        let error = responses_chat_body(&request, &misplaced)
            .expect_err("image outside a user turn refused");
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
    let request = protocols::parse_responses(&remote).expect("valid");
    let error = responses_chat_body(&request, &remote).expect_err("remote URL refused");
    assert!(
        error.message.contains("remote image URLs"),
        "{}",
        error.message
    );

    let instructions_only = serde_json::json!({"instructions": "be brief", "input": []});
    let request = protocols::parse_responses(&instructions_only).expect("schema parses");
    let error =
        responses_chat_body(&request, &instructions_only).expect_err("instructions are not a turn");
    assert!(error.message.contains("at least one text message"));

    let tool_history = serde_json::json!({
        "input": [{"type": "message", "role": "tool", "content": "result"}]
    });
    let request = protocols::parse_responses(&tool_history).expect("schema parses");
    let error = responses_serving_errors(&request).expect_err("tool history refused");
    assert!(error.message.contains("tool history"), "{}", error.message);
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
    let request = protocols::parse_responses(&developer).expect("valid");
    let chat = responses_chat_body(&request, &developer).expect("maps");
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
    let request = protocols::parse_responses(&merged).expect("valid");
    let chat = responses_chat_body(&request, &merged).expect("maps");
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
    let request = protocols::parse_responses(&late).expect("schema parses");
    let error = responses_chat_body(&request, &late).expect_err("late system refused");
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
    let request = protocols::parse_responses(&body).expect("valid");
    let chat = responses_chat_body(&request, &body).expect("maps");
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
    let request = protocols::parse_responses(&assistant_image).expect("schema parses");
    let error =
        responses_chat_body(&request, &assistant_image).expect_err("assistant image refused");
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
    // pair the earlier check probed: the visible prefix is already published when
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

/// The mixed close-event tokenizer: both text close markers, Gemma's
/// channel pair, a marker split across two tokens, and the two byte pieces
/// of one character.
pub(crate) fn mixed_close_tokenizer() -> ember_core::Tokenizer {
    let tokenizer = ember_core::Tokenizer::from_json(
        r#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{
                "<｜end▁of▁thinking｜>":1,"B":2,"</think>":3,
                "h":4,"thought":5,"answer":6,"x":7,
                "\u00c3":8,"\u00a9":9,"</thi":10,"nk>":11
              },"merges":[],"byte_fallback":true}
            }"#
        .as_bytes(),
    )
    .unwrap();
    assert_eq!(tokenizer.special_id("<|channel>"), Some(91));
    assert_eq!(tokenizer.special_id("<channel|>"), Some(92));
    tokenizer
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

/// Drive one `/v1/responses` lane through the batch publication sink and
/// return the answer text its SSE deltas carried.
pub(crate) fn publish_batch_responses(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    steps: &[usize],
    reasoning_expected: bool,
) -> String {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.reply = LaneReply::Responses {
        plan: ResponsesPlan {
            id: "resp_batch".to_string(),
            created_at: 0,
            metadata: serde_json::json!({}),
            parallel_tool_calls: true,
            tool_choice: protocols::ResponsesToolChoice::Auto,
        },
        stream: None,
    };
    live.req = serde_json::json!({"stream": true});
    live.reasoning_expected = reasoning_expected;
    live.ids = ids.to_vec();
    let mut at = 0usize;
    for &end in steps {
        live.out.extend_from_slice(&ids[at..end]);
        at = end;
        stream_protocol_delta(&mut live, tokenizer, false).expect("batch protocol publication");
    }
    live.out.extend_from_slice(&ids[at..]);
    stream_protocol_delta(&mut live, tokenizer, true).expect("batch protocol finalization");
    drop(live);
    let reply = read_reply(client);
    data_frames(&reply)
        .iter()
        .filter_map(|frame| frame["delta"].as_str())
        .collect()
}

/// The batch protocol sink must publish the single-request projection's
/// bytes at every split, including the final publication, and the
/// `/v1/responses` buffered body must agree. The old sink held a trailing
/// partial close marker forever and let a text marker after a channel close
/// re-partition the answer, so the last bytes of the turn disappeared.
#[test]
fn batch_protocol_deltas_match_the_single_request_projection() {
    let tokenizer = mixed_close_tokenizer();
    let batch = |ids: &[u32], reasoning: bool| {
        let steps: Vec<usize> = (1..=ids.len()).collect();
        publish_batch_responses(&tokenizer, ids, &steps, reasoning)
    };
    let single = |ids: &[u32], reasoning: bool| {
        let mut sent = 0usize;
        let mut out = String::new();
        for end in 1..=ids.len() {
            out.push_str(
                &responses_stream_delta(&tokenizer, &ids[..end], &[], reasoning, false, &mut sent)
                    .expect("single-request delta"),
            );
        }
        out.push_str(
            &responses_stream_delta(&tokenizer, ids, &[], reasoning, true, &mut sent)
                .expect("single-request final delta"),
        );
        out
    };
    let buffered = |ids: &[u32], reasoning: bool| {
        responses_answer(&tokenizer, &serde_json::json!({}), ids, false, reasoning)
            .expect("buffered answer")
            .0
    };

    let cases: [&[u32]; 7] = [
        &[1, 2, 3],            // end-marker close first, later `</think>`
        &[3, 2, 1],            // `</think>` close first, later end-marker
        &[91, 5, 92, 6, 3, 7], // channel close first, later `</think>`
        &[91, 92, 6, 3, 7],    // the channel closes immediately
        &[3, 4, 91],           // empty reasoning before a channel open
        &[91, 8, 92, 9],       // channel close inside one character
        &[2, 10],              // the final publication holds a partial marker
    ];
    for ids in cases {
        for reasoning in [false, true] {
            let want = single(ids, reasoning);
            assert_eq!(
                batch(ids, reasoning),
                want,
                "batch {ids:?} reasoning {reasoning}"
            );
            assert_eq!(
                want,
                buffered(ids, reasoning),
                "buffered {ids:?} reasoning {reasoning}"
            );
        }
    }
}

/// The serving layer refuses Responses controls the runtime cannot honor
/// before it commits an SSE header; the parser's accepted shape is not a
/// promise that the route can execute it.
#[test]
fn unsupported_responses_controls_are_refused_before_streaming() {
    let cases = [
        serde_json::json!({"input": "x", "tools": [{"type": "function", "name": "f"}]}),
        serde_json::json!({"input": "x", "include": ["message.output_text.logprobs"]}),
        serde_json::json!({"input": "x", "reasoning": {"effort": "high"}}),
        serde_json::json!({"input": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t"}]}]}),
        serde_json::json!({"input": "x", "text": {"format": {"type": "json_object"}}}),
    ];
    for body in cases {
        let request = protocols::parse_responses(&body).expect("schema parses");
        let error = responses_serving_errors(&request).expect_err("serving refuses it");
        assert!(!error.message.is_empty(), "{body}");
    }
    // the official `output_limit` rejects zero before serving, so the
    // parser is the refusing seam for this one.
    assert!(
        protocols::parse_responses(&serde_json::json!({"input": "x", "max_output_tokens": 0}))
            .is_err()
    );

    for body in [
        serde_json::json!({"input": "x", "stop_token_ids": [1]}),
        serde_json::json!({"input": "x", "stream_options": {"include_usage": true}}),
        serde_json::json!({"input": "x", "reasoning": {}}),
        // A server-side prompt reference is the same stateless class as
        // `previous_response_id`; this runtime resolves neither.
        serde_json::json!({"input": "x", "prompt": {"id": "pmpt_1"}}),
        // `text` is typed and only its `format` is read; a string or an
        // unsupported verbosity would otherwise be dropped.
        serde_json::json!({"input": "x", "text": "hello"}),
        serde_json::json!({"input": "x", "text": {"verbosity": "high"}}),
        // The Responses budget is `max_output_tokens`; the chat aliases are
        // not read and must not silently fall back to the default budget.
        serde_json::json!({"input": "x", "max_tokens": 4}),
        serde_json::json!({"input": "x", "max_completion_tokens": 4}),
    ] {
        let error = responses_body_control_errors(&body).expect_err("dropped control refused");
        assert!(!error.message.is_empty(), "{body}");
    }

    // Neutral shapes still pass: `text` may be absent/null, a `text`
    // object may carry a supported format, and an explicit `max_tokens`
    // alias is the only thing refused above.
    for body in [
        serde_json::json!({"input": "x"}),
        serde_json::json!({"input": "x", "text": null}),
        serde_json::json!({"input": "x", "text": {}}),
        serde_json::json!({"input": "x", "text": {"format": {"type": "text"}}}),
        serde_json::json!({"input": "x", "max_output_tokens": 4}),
        serde_json::json!({"input": "x", "seed": 7}),
    ] {
        responses_body_control_errors(&body).expect("neutral control shapes are accepted");
    }
}

/// A dropped boolean control is a 400 when it is present with the wrong
/// type: `as_bool() == Some(true)` alone would silently accept `"true"` and
/// `1` as if the client had asked for something the route honors.
#[test]
fn responses_typed_flags_are_boolean_only() {
    for body in [
        serde_json::json!({"input": "x", "ignore_eos": "true"}),
        serde_json::json!({"input": "x", "ignore_eos": 1}),
        serde_json::json!({"input": "x", "continue_final_message": "yes"}),
    ] {
        let error = responses_body_control_errors(&body).expect_err("wrong type refused");
        assert!(
            error.message.contains("must be boolean"),
            "{body}: {}",
            error.message
        );
    }
    assert!(
        responses_body_control_errors(&serde_json::json!({"input": "x", "ignore_eos": true}))
            .is_err()
    );
    assert!(responses_body_control_errors(&serde_json::json!({
        "input": "x", "continue_final_message": true
    }))
    .is_err());
    for body in [
        serde_json::json!({"input": "x", "ignore_eos": false}),
        serde_json::json!({"input": "x", "continue_final_message": false}),
        serde_json::json!({"input": "x"}),
    ] {
        responses_body_control_errors(&body).expect("neutral or absent flag is a no-op");
    }
}

/// Discovery advertises vision only where image admission can actually run:
/// contract serving and a declared `visionN` graph. A package with no layout
/// override still uses the Qwen processor, so it must not be suppressed just
/// because `image_geometry` is `None`.
#[test]
fn ollama_vision_capability_follows_the_served_vision_graph() {
    let package =
        |graphs: Vec<ember_core::GraphContract>| crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("/test/package"),
            model: ember_core::ModelContract {
                version: 0,
                vocabulary: 32,
                vision: Default::default(),
                cache: Default::default(),
                frontend: Default::default(),
                audio: None,
                graphs,
            },
            frontend: Default::default(),
            max_sequence_tokens: 8192,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let text = package(vec![graph("init1", 1), graph("decode1", 5)]);
    assert!(!advertises_vision(false, &text));
    assert!(!advertises_vision(true, &text));
    let mut vision = package(vec![graph("init1", 1), graph("decode1", 5)]);
    vision.model.graphs.push(graph("vision256", 7));
    assert!(advertises_vision(true, &vision));
    assert!(!advertises_vision(false, &vision));
}

/// Audio discovery follows the same contract gate as vision. A package with
/// no `AudioCapacity` advertises nothing; a declared one (even one whose
/// version admission will refuse) is reported only on the contract boot.
#[test]
fn audio_capability_is_advertised_only_from_a_declared_contract_surface() {
    let package =
        |audio: Option<ember_core::AudioCapacity>| crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("/test/package"),
            model: ember_core::ModelContract {
                version: 0,
                vocabulary: 32,
                vision: Default::default(),
                cache: Default::default(),
                frontend: Default::default(),
                audio,
                graphs: Vec::new(),
            },
            frontend: Default::default(),
            max_sequence_tokens: 8192,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
    let text = package(None);
    assert!(!advertises_audio(false, &text));
    assert!(!advertises_audio(true, &text), "no declaration, no audio");

    let mut audio = package(None);
    audio.model.audio = Some(ember_core::AudioCapacity {
        version: 1,
        ..ember_core::AudioCapacity::default()
    });
    assert!(advertises_audio(true, &audio));
    assert!(
        !advertises_audio(false, &audio),
        "replay has no audio staging path"
    );

    let mut unknown = package(None);
    unknown.model.audio = Some(ember_core::AudioCapacity {
        version: 99,
        ..ember_core::AudioCapacity::default()
    });
    assert!(
        advertises_audio(true, &unknown),
        "the declaration is discoverable; admission owns the version refusal"
    );
}

pub(crate) fn vision_image(num_patches: u32, image_tokens: u32) -> ember_core::VisionInputs {
    ember_core::VisionInputs {
        width: 0,
        height: 0,
        num_patches,
        positions: ember_core::ImagePositions::default(),
        image_tokens,
        published_features: image_tokens,
        cu_seqlens: [0, 0],
        pixel_values: Vec::new(),
        position_ids: Vec::new(),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        merge_indices: Vec::new(),
    }
}

/// A connected loopback pair whose server side buffers its response, the
/// shape a continuous admission holds until the world confirms the lane.
pub(crate) fn deferred_pair() -> (NetConn, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (NetConn::new_deferred(server), client)
}

pub(crate) fn test_live(conn: NetConn) -> Live {
    Live {
        sink: LaneSink::new(conn).at_slot(0),
        req: serde_json::json!({}),
        reply: LaneReply::Chat,
        ids: vec![1],
        budget: 1,
        eos: EosPolicy::default(),
        holdback: TokenHoldback::default(),
        token_stops: Vec::new(),
        sampling: ember_core::stage::Sampling::default(),
        out: Vec::new(),
        timing: LaneTiming::default(),
        logprobs: None,
        logprob_entries: Vec::new(),
        stream_logprobs: StreamLogprobs::default(),
        grammar: None,
        tool: false,
        native: None,
        reasoning_expected: false,

        logprob_answer_started: true,
        streaming: true,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: 0,
        session_boundary: 0,
        resume: crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 2,
            generation: 1,
            page_base: 0,
        },
        prefix_ticket: None,
        hit_refused: false,
        prefix_view: None,
        pages: Vec::new(),
        pool_lease: None,
        prefix_tag: 0,
        slot: 0,
        state_slot: 1,
        pending: -1,
        stopped: false,
        done: false,
        finish_detail: None,
        steps: 0,
        started: std::time::Instant::now(),
        stamp: RequestStamp::now(),
        chunk: ChunkMeta::new("test-model"),
        sent_role: false,
        reasoning_sent: 0,
        stream_keepalive: std::time::Duration::ZERO,
        include_usage: false,
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: None,
        prefill_cohort: 1,
        failure: None,
        completion: None,
        generated: 0,
        prefill: None,
        per_request: RequestTiming::default(),
        active: None,
    }
}

/// A valid one-token MTP admission for tests that need a sidecar.
pub(crate) fn mtp_test_sidecar() -> crate::mtp_serve::ServingLane {
    let mut tokens = [-1i64; 8];
    tokens[0] = 7;
    let record = ember_core::mtp::Record {
        generation: 3,
        sequence: 1,
        consumed: 1,
        generated: 1,
        sampled: 7,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: 0,
        width: 1,
        tokens,
    };
    crate::mtp_serve::ServingLane::from_admission_record(
        &record,
        3,
        1,
        7,
        4,
        512,
        Vec::new(),
        EosPolicy::default(),
        100,
        false,
        false,
    )
    .expect("a valid MTP admission")
}

/// A continuous lane's MTP admission token is published while its prefill
/// stages, before `start_batch_streams` writes the deferred SSE header. The
/// token must stay off the wire and the header must still come first: on
/// `7aa69177` the delta writer wrote to `conn.stream` directly, so the
/// client read `data:` before `HTTP/1.1 200 OK`.
#[test]
fn an_mtp_admission_token_queues_behind_the_deferred_sse_header() {
    use std::io::Read;
    let (conn, mut client) = deferred_pair();
    client
        .set_read_timeout(Some(Duration::from_millis(50)))
        .expect("read timeout");
    let (tokenizer, ids) = replay_tokenizer();
    let mut lane = test_live(conn);
    lane.mtp = Some(mtp_test_sidecar());
    lane.out = vec![ids[&'A']];
    lane.pending = i64::from(ids[&'A']);
    lane.generated = 1;
    stream_mtp_delta(&mut lane, &tokenizer).expect("publish the admission token");
    assert!(
        lane.sink
            .deferred_bytes()
            .is_some_and(|bytes| !bytes.is_empty()),
        "the token is buffered, not on the socket"
    );
    let mut early = [0u8; 32];
    let error = client
        .read(&mut early)
        .expect_err("the token has not reached the client");
    assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
    lane.sink.begin_sse().expect("buffer the SSE header");
    lane.sink.release_deferred();
    drop(lane);
    let mut bytes = Vec::new();
    client
        .read_to_end(&mut bytes)
        .expect("the released response");
    let text = String::from_utf8(bytes).expect("utf8 response");
    let header_end = text.find("\r\n\r\n").expect("the header terminator");
    assert!(
        text.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{text:?}"
    );
    let token = text.find("data: ").expect("the admission token");
    assert!(
        token > header_end,
        "the token must follow the header, not precede it: {text:?}"
    );
    assert!(text.contains("\"content\":\"A\""), "{text:?}");
}

#[test]
fn unsupported_controls_are_named_not_silently_ignored() {
    // seed/store/return_token_ids/functions/function_call/
    // web_search_options and token stops are request-owned in the official
    // decoder and are accepted here. A remaining unsupported control still
    // names itself.
    for req in [
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "seed": 7,
            "store": true,
            "return_token_ids": true,
            "functions": [],
            "function_call": "auto",
            "web_search_options": {},
        }),
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop_token_ids": [1],
        }),
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop_token_sequences": [[1, 2]],
        }),
    ] {
        assert!(
            request_control_errors(&req).is_empty(),
            "{req}: {:?}",
            request_control_errors(&req)
        );
    }

    let req = serde_json::json!({
        "messages": [],
        "n": 4,
        "tools": [{"type": "function"}],
        "response_format": {"type": "json_object"},
        "logprobs": true,
    });
    let errors = request_control_errors(&req);
    let joined = errors.join("; ");
    assert!(joined.contains("n = 4"), "{joined}");
    assert!(
        !joined.contains("tools"),
        "tools are validated structurally by the tool surface, not blanket-refused: {joined}"
    );
    assert!(
        !joined.contains("response_format"),
        "response_format is parsed by the grammar surface, not the blanket control gate: {joined}"
    );
    assert!(
        !joined.contains("logprobs"),
        "logprobs are parsed by the typed contract, not the blanket control gate: {joined}"
    );

    // Neutral values are no-ops and stay accepted.
    let req = serde_json::json!({
        "messages": [],
        "n": 1,
        "ignore_eos": false,
        "logprobs": null,
        "stream_options": {"include_usage": true},
    });
    assert!(request_control_errors(&req).is_empty());
    assert!(request_include_usage(&req));

    // An unknown stream option and disagreeing budget spellings are refused.
    let req = serde_json::json!({
        "messages": [],
        "stream_options": {"include_usage": true, "continue_": true},
    });
    assert!(
        request_control_errors(&req)[0].contains("stream_options.continue_"),
        "{:?}",
        request_control_errors(&req)
    );
    let req = serde_json::json!({"messages": [], "max_tokens": 8, "max_completion_tokens": 9});
    assert!(
        request_control_errors(&req)[0].contains("disagree"),
        "{:?}",
        request_control_errors(&req)
    );
    // Both spellings, agreeing, is one budget.
    let req = serde_json::json!({"messages": [], "max_tokens": 8, "max_completion_tokens": 8});
    assert!(request_control_errors(&req).is_empty());
    assert_eq!(
        effective_budget(Some(8), 64, 131_072, 10, true).expect("explicit"),
        8
    );
    assert_eq!(
        effective_budget(Some(5), 64, 131_072, 10, true).expect("explicit"),
        5
    );
}

/// `ignore_eos` and `min_tokens` are benchmark-only controls: a normal
/// deployment keeps the typed 400, and the gate admits both without
/// weakening the type/range checks.,.
#[test]
fn eos_suppression_controls_need_the_benchmark_gate() {
    let req = serde_json::json!({
        "messages": [],
        "ignore_eos": true,
        "min_tokens": 4,
    });
    let errors = request_control_errors(&req);
    assert!(
        errors.iter().any(|e| e.contains("ignore_eos")),
        "the un-gated server must name ignore_eos: {errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.contains("min_tokens")),
        "the un-gated server must name min_tokens: {errors:?}"
    );
    assert!(
        request_control_errors_with(&req, true).is_empty(),
        "the benchmark gate admits both controls: {:?}",
        request_control_errors_with(&req, true)
    );

    // Neutral values stay accepted without the gate, and a non-zero count
    // is only accepted with it.
    let neutral = serde_json::json!({
        "messages": [],
        "ignore_eos": false,
        "min_tokens": 0,
    });
    assert!(request_control_errors(&neutral).is_empty());

    // The gate never relaxes the type or sign checks.
    for (body, needle) in [
        (
            serde_json::json!({"messages": [], "ignore_eos": 1}),
            "ignore_eos",
        ),
        (
            serde_json::json!({"messages": [], "min_tokens": -1}),
            "min_tokens",
        ),
        (
            serde_json::json!({"messages": [], "min_tokens": 1.5}),
            "min_tokens",
        ),
    ] {
        let errors = request_control_errors_with(&body, true);
        assert!(
            errors.iter().any(|e| e.contains(needle)),
            "{body}: {errors:?}"
        );
    }
}

/// An omitted `max_tokens` reserves `min(default, declared - prompt)`, so a
/// request flare answers is not refused by reserving the whole default; a
/// prompt that fills the window is an invalid output limit, not a context
/// refusal.
#[test]
fn omitted_max_tokens_is_capped_to_the_remaining_window() {
    let declared = 131_072u64;
    assert_eq!(
        effective_budget(None, 64, declared, 131_048, true).expect("24 remain"),
        24
    );
    assert_eq!(
        effective_budget(None, 64, declared, 131_071, true).expect("1 remains"),
        1
    );
    let err = effective_budget(None, 64, declared, 131_072, true).expect_err("no room for output");
    assert!(format!("{err:#}").contains("output limit"), "{err:#}");
    assert!(
        effective_budget(None, 64, 0, 131_072, true).is_err(),
        "contract mode cannot skip the cap through a zero window"
    );
    assert_eq!(
        effective_budget(None, 64, declared, 131_072, false).expect("template mode"),
        64
    );
    assert_eq!(
        effective_budget(Some(24), 64, declared, 131_048, true).expect("explicit wins"),
        24
    );
}

/// Boundary rows: prompt == declared - 1 admits 1 output token and refuses
/// 2; prompt == declared admits none.
#[test]
fn the_declared_window_boundary_rows() {
    let declared = 131_072u64;
    crate::contract_stage::check_declared_context(131_071, 1, declared)
        .expect("declared - 1 + 1 fits");
    assert!(crate::contract_stage::check_declared_context(131_071, 2, declared).is_err());
    assert!(crate::contract_stage::check_declared_context(131_072, 1, declared).is_err());
    assert_eq!(
        effective_budget(None, 64, declared, 131_071, true).expect("remaining 1"),
        1
    );
    assert!(effective_budget(None, 64, declared, 131_072, true).is_err());
}

pub(crate) fn dsv41_package_sampling() -> ember_core::manifest::Sampling {
    // `ignition/recipes/deepseek41/recipe.py:55-56`, commit `18b16e17`.
    ember_core::manifest::Sampling {
        temperature: 1.0,
        top_p: 1.0,
        top_k: -1,
        min_p: 0.0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0,
        ranges: ember_core::manifest::SamplingRanges {
            top_p: Some(ember_core::manifest::SamplingRange {
                min: 0.95,
                max: 1.0,
            }),
            repetition_penalty: Some(ember_core::manifest::SamplingRange { min: 1.0, max: 1.1 }),
            ..ember_core::manifest::SamplingRanges::default()
        },
    }
}

/// The record the `temperature-range` recipe produces. The current DSV41
/// package (above) declares no temperature range; this one adds the
/// `[0.01, 2.0]` client contract without moving any other default.
pub(crate) fn dsv41_package_sampling_with_temperature_range() -> ember_core::manifest::Sampling {
    let mut sampling = dsv41_package_sampling();
    sampling.ranges.temperature = Some(ember_core::manifest::SamplingRange {
        min: 0.01,
        max: 2.0,
    });
    sampling
}

pub(crate) fn test_defaults() -> Defaults {
    Defaults {
        max_new_tokens: 8,
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        prefix_tokens: None,
    }
}

/// JSON has one numeric type. Numeric values outside a package's range are
/// clamped by the resolver, not refused at the control gate
/// (`helios/src/server/request.rs:528-551`, commit `18b16e17`). The seed is
/// the one control whose integer type is not enough: it must be
/// non-negative. A non-integer `top_k` and a string keep their typed
/// wording.
#[test]
fn sampling_controls_accept_numbers_and_the_keep_all_top_k() {
    for body in [
        serde_json::json!({
            "messages": [],
            "temperature": 0,
            "top_p": 1,
            "top_k": -1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "min_p": 1,
            "repetition_penalty": 2,
        }),
        serde_json::json!({
            "messages": [],
            "temperature": -1.0,
            "top_p": 1.5,
            "top_k": 4_000_000_000u64,
            "presence_penalty": 5.0,
            "repetition_penalty": 0.0,
        }),
        serde_json::json!({"messages": [], "seed": 7}),
    ] {
        assert!(
            request_control_errors(&body).is_empty(),
            "numeric sampling controls are clamped or pinned, not refused: {body}: {:?}",
            request_control_errors(&body)
        );
    }
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "top_k": 1.5})),
        vec!["top_k must be an integer".to_string()]
    );
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "seed": -1})),
        vec!["seed = -1 must be a non-negative integer".to_string()]
    );
    // The official `integer()` does not filter null: `seed: null` is a 400,
    // unlike a float control whose null means "absent".
    for seed in [
        serde_json::json!(null),
        serde_json::json!("7"),
        serde_json::json!(1.0),
    ] {
        assert_eq!(
            request_control_errors(&serde_json::json!({"messages": [], "seed": seed})),
            vec!["seed must be a non-negative integer".to_string()],
            "seed {seed}"
        );
    }
    assert!(
        request_control_errors(&serde_json::json!({"messages": [], "temperature": null}))
            .is_empty(),
        "a null float control is absent, not an error"
    );
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "top_p": "high"})),
        vec!["top_p must be a number".to_string()]
    );
}

/// The package's declared defaults and ranges are the official source. A
/// request with every control is clamped into the declared ranges, and a
/// parameter without a range is pinned at the default — including the
/// `top_k = -1` keep-all sentinel.
#[test]
fn a_declared_package_resolves_like_the_official_runtime() {
    let model = ModelDefaults {
        declared: Some(dsv41_package_sampling()),
        ..ModelDefaults::default()
    };
    let policy = model.policy(&test_defaults());
    let request = ember_core::SamplingRequest {
        seed: Some(42),
        temperature: Some(0.5),
        top_p: Some(0.1),
        top_k: Some(20),
        repetition_penalty: Some(2.0),
        ..ember_core::SamplingRequest::default()
    };
    let resolved = policy.resolve(&request).unwrap();
    assert_eq!(
        [
            resolved.sampling.temperature,
            resolved.sampling.top_p,
            resolved.sampling.min_p,
            resolved.sampling.repeat_penalty,
            resolved.sampling.presence_penalty,
            resolved.sampling.frequency_penalty,
        ],
        [1.0, 0.95, 0.0, 1.1, 0.0, 0.0]
    );
    assert_eq!(resolved.sampling.top_k, -1);
    assert_eq!(resolved.seed, 42);

    // A default client body (no sampling fields) stages the package's own
    // values: top_k -1 is "keep every token", not top-1.
    let default = policy
        .resolve(&ember_core::SamplingRequest::default())
        .unwrap();
    assert_eq!(default.sampling.temperature, 1.0);
    assert_eq!(default.sampling.top_p, 1.0);
    assert_eq!(default.sampling.top_k, -1);
    assert_eq!(default.sampling.repeat_penalty, 1.0);
    assert_eq!(default.sampling.presence_penalty, 0.0);
    assert_eq!(default.sampling.frequency_penalty, 0.0);
    assert_eq!(default.seed, 0);
}

/// Packages with no declared sampling record use Ember's fallback: the
/// client's normal values are kept, `temperature: 0` becomes the default
/// (never `1e-8`), and `top_k = -1` is accepted.
#[test]
fn the_fallback_keeps_client_values_and_zero_temperature_is_the_default() {
    let model = ModelDefaults {
        temperature: Some(0.6),
        top_k: Some(20),
        ..ModelDefaults::default()
    };
    let policy = model.policy(&test_defaults());
    let resolved = policy
        .resolve(&ember_core::SamplingRequest {
            temperature: Some(0.0),
            top_k: Some(-1),
            ..ember_core::SamplingRequest::default()
        })
        .unwrap();
    assert_eq!(resolved.sampling.temperature, 0.6);
    assert_eq!(resolved.sampling.top_k, -1);
    assert_eq!(resolved.sampling.top_p, 0.95);
}

/// `/v1/models` publishes the package's declared defaults and ranges, not
/// invented ones. DSV41 declares top_k -1 and two ranges; a client planning
/// a request can read both. The ranges appear once, under
/// `sampling_ranges`; `sampling_defaults` is scalar-only.
#[test]
fn the_model_card_publishes_the_package_sampling_record() {
    let mut serving = replay_serving(false, &[1], false);
    // A package with no declared record runs Ember's fallback, which keeps
    // client values instead of pinning them at a default. The card must not
    // publish an all-null range block that claims the pinning rule.
    let fallback = model_card(&serving);
    serving.model_defaults.declared = Some(dsv41_package_sampling());
    let card = model_card(&serving);
    assert_eq!(card["flare"]["sampling_defaults"]["top_k"], -1);
    assert_eq!(card["flare"]["sampling_defaults"]["temperature"], 1.0);
    assert_eq!(
        card["flare"]["sampling_defaults"]["repetition_penalty"],
        1.0
    );
    assert!(
        card["flare"]["sampling_defaults"]["ranges"].is_null(),
        "the ranges must not be duplicated inside sampling_defaults"
    );
    assert_eq!(card["flare"]["sampling_declared"], true);
    assert_eq!(card["flare"]["greedy"], false);
    let top_p = &card["flare"]["sampling_ranges"]["top_p"];
    assert!((top_p["min"].as_f64().unwrap() - 0.95).abs() < 1e-6);
    assert_eq!(top_p["max"], 1.0);
    let repetition = &card["flare"]["sampling_ranges"]["repetition_penalty"];
    assert_eq!(repetition["min"], 1.0);
    assert!((repetition["max"].as_f64().unwrap() - 1.1).abs() < 1e-6);
    assert!(card["flare"]["sampling_ranges"]["temperature"].is_null());

    // A package with no declared record runs Ember's fallback, which keeps
    // client values instead of pinning them at a default. The card must not
    // publish an all-null range block that claims the pinning rule.
    assert_eq!(fallback["flare"]["sampling_declared"], false);
    assert!(
        fallback["flare"]["sampling_ranges"].is_null(),
        "a package with no declared record publishes no range block"
    );
    assert_eq!(fallback["flare"]["sampling_defaults"]["top_k"], 20);
    assert_eq!(fallback["flare"]["greedy"], false);

    // `--greedy` is the serve switch, not a client control; the card says
    // so, and a tool that compares exact tokens reads it.
    serving.greedy = true;
    assert_eq!(model_card(&serving)["flare"]["greedy"], true);
}

/// A package that declares a temperature range publishes it under
/// `sampling_ranges.temperature`; the scalar defaults stay scalar-only.
#[test]
fn the_model_card_publishes_the_declared_temperature_range() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let card = model_card(&serving);
    let range = &card["flare"]["sampling_ranges"]["temperature"];
    assert!(
        (range["min"].as_f64().unwrap() - 0.01).abs() < 1e-6,
        "{card}"
    );
    assert_eq!(range["max"], 2.0);
    assert_eq!(card["flare"]["sampling_defaults"]["temperature"], 1.0);
    assert!(
        card["flare"]["sampling_defaults"]["ranges"].is_null(),
        "the ranges must not be duplicated inside sampling_defaults"
    );
}

/// The chat seam resolves the package record and hands the staged block the
/// request's seed and the `-1` keep-all sentinel. On a package with no declared
/// temperature window, a raw zero is not greedy; `--greedy` remains the
/// server-wide top-1 switch.
#[test]
fn a_chat_request_carries_its_seed_and_keep_all_top_k_into_staging() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling());
    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "seed": 9,
        "top_k": -1,
        "temperature": 0,
    });
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(input.sampling.seed, 9);
    assert_eq!(input.sampling.top_k, -1, "zero is not greedy here");
    assert_eq!(input.sampling.temperature, 1.0);
    assert_eq!(input.sampling.top_p, 1.0);

    // The declared ranges clamp in the same seam: top_p.1 ->.95 and
    // repetition 2 -> 1.1; the absent temperature range pins 1.0.
    let ranged = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.5,
        "top_p": 0.1,
        "top_k": 20,
        "repetition_penalty": 2.0,
    });
    let input = chat_input(&serving, &tokenizer, &ranged, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(input.sampling.temperature, 1.0);
    assert_eq!(input.sampling.top_p, 0.95);
    assert_eq!(input.sampling.top_k, -1);
    assert_eq!(input.sampling.repeat_penalty, 1.1);

    serving.greedy = true;
    let greedy = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(greedy.sampling.top_k, 1, "--greedy is explicit");
    assert_eq!(greedy.sampling.seed, 9);
}

/// On a package that declares a temperature range, an out-of-range value is
/// the typed 400 that names the value and the window. Endpoints answer; a
/// package with no declared range keeps clamping.
#[test]
fn an_out_of_range_temperature_is_a_400_naming_the_window() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let (tokenizer, _) = replay_tokenizer();
    let body = |temperature: f64| {
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": temperature,
        })
    };
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    let err = chat_input(&serving, &tokenizer, &body(2.5), "/v1/chat/completions")
        .err()
        .expect("2.5 is outside the declared window");
    let typed = err
        .downcast_ref::<crate::serve::SamplingRefusal>()
        .expect("the resolver refusal keeps its typed 400");
    assert_eq!(typed.status(), "400 Bad Request");
    assert_eq!(typed.code(), "invalid_request");
    assert_eq!(typed.message(), refusal);

    for temperature in [0.01, 2.0, 0.0] {
        chat_input(
            &serving,
            &tokenizer,
            &body(temperature),
            "/v1/chat/completions",
        )
        .unwrap_or_else(|error| panic!("temperature {temperature}: {error:#}"));
    }

    // The current package declares no temperature range; 2.5 is pinned at
    // the default, not a 400.
    let mut current = replay_serving(false, &[1], false);
    current.model_defaults.declared = Some(dsv41_package_sampling());
    let input = chat_input(&current, &tokenizer, &body(2.5), "/v1/chat/completions")
        .expect("no declared range keeps the clamp");
    assert_eq!(input.sampling.temperature, 1.0);

    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");
    assert_eq!(metrics.errors, 1, "the refusal is counted once");
}

/// The declared-window refusal keeps its own message and code outside chat.
/// `/v1/responses` answers the same 400 without the generic `invalid request:`
/// prefix, and the Completions envelope gets the same typed code.
#[test]
fn the_declared_temperature_refusal_keeps_its_code_on_non_chat_routes() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let reply = run_handle_request(
        &mut serving,
        "/v1/responses",
        serde_json::json!({"input": "hi", "temperature": 2.5}),
    );
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");

    let (tokenizer, _) = replay_tokenizer();
    let err = chat_input(
        &serving,
        &tokenizer,
        &serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 2.5,
        }),
        "/v1/chat/completions",
    )
    .err()
    .expect("2.5 is outside the declared window");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_generation_input(&mut conn, &mut metrics, WireProtocol::Completions, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");
}

#[test]
fn a_failed_request_gets_a_json_500_and_one_error_count() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("graph prefill128 was not instantiated near /models/secret/model");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "internal_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "the error message must not be empty: {body}"
    );
    assert!(
        !body.to_string().contains("secret"),
        "host paths stay in the log, not the response: {body}"
    );
    assert_eq!(metrics.errors, 1, "one failed request, one error count");
}

/// A request that does not fit the cache this boot mapped is the client's to
/// fix, so it is a 400 whose body names the limit - not an internal error and
/// not a stream that closes with no reason.
#[test]
fn a_request_past_the_backed_pages_is_a_400_context_limit() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let limit = crate::contract_stage::ContextLimit {
        first_page: 0,
        pages: 684,
        backed: 683,
        page_tokens: 128,
    };
    let err = anyhow::Error::new(limit);
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "context_limit");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("683 pages"), "{message}");
    assert!(message.contains("684 pages"), "{message}");
    assert_eq!(metrics.errors, 1);
}

/// The same error stays a 400 when it arrives wrapped in context, because the
/// ladder propagates it through `with_context` before the seam sees it.
#[test]
fn a_context_limit_survives_the_error_chain() {
    let limit = crate::contract_stage::ContextLimit {
        first_page: 16,
        pages: 16,
        backed: 24,
        page_tokens: 16,
    };
    let err = anyhow::Error::new(limit).context("staging the request's page table");
    let (status, body) = error_response(&err, false);
    assert!(status.starts_with("400"), "{status}");
    assert!(body.contains("context_limit"), "{body}");
}

#[test]
fn a_dead_cuda_context_is_a_503() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("CUDA driver error: illegal memory access at 0x1234");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "context_dead");
    assert_eq!(metrics.errors, 1);
}

#[test]
fn a_two_image_request_past_the_declared_max_is_a_counted_422() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(225, 56), vision_image(576, 144)];
    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 1,
            features_per_request: 4096,
            feature_slots: 1,
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    );
    assert!(rejected, "two images exceed a declared maximum of one");
    assert_eq!(metrics.errors, 1, "the rejection is counted once");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("maximum of 1")),
        "the refusal names the declared dimension: {body}"
    );
}

#[test]
fn the_live_unsupported_image_seam_is_a_counted_422() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(256, 64)];

    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 1024,
            feature_slots: 1,
        },
        |_patches| VisionCoverage::Absent,
    );
    assert!(rejected, "a text-only package must reject the image");
    assert_eq!(metrics.errors, 1);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("no vision graph")),
        "the live seam's message must be the package-capability message: {body}"
    );

    // The same seam accepts an image when the package has a vision bucket,
    // and does not spend an error count on it.
    let (mut conn, _client) = pair();
    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 1024,
            feature_slots: 1,
        },
        |_patches| VisionCoverage::Graph("vision256".to_string()),
    );
    assert!(!rejected);
    assert_eq!(metrics.errors, 1);
}

/// A multi-image request on a package whose largest bucket is smaller than
/// one image's patch count gets the truncation message, not the text-only
/// one: the package has vision graphs, they just cannot cover this image.
#[test]
fn a_strict_multi_image_truncating_bucket_gets_its_own_message() {
    let images = [vision_image(225, 56), vision_image(2048, 512)];
    let message = image_support_error(
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 4096,
            feature_slots: 1,
        },
        |patches| {
            if patches > 1024 {
                VisionCoverage::Truncating {
                    largest: "vision1024".to_string(),
                }
            } else {
                VisionCoverage::Graph("vision1024".to_string())
            }
        },
    )
    .expect("an image past the largest bucket cannot be admitted strictly");
    assert!(message.contains("without truncating"), "{message}");
    assert!(
        message.contains("largest declared: vision1024"),
        "the strict refusal names the largest bucket: {message}"
    );
    assert!(
        !message.contains("text-only"),
        "the package does have vision graphs: {message}"
    );
}

pub(crate) fn chat_input_of(sampling: ember_core::stage::Sampling, budget: i64) -> ChatInput {
    ChatInput {
        ids: vec![1],
        budget,
        eos: EosPolicy::default(),
        token_stops: Vec::new(),
        sampling,
        logprobs: None,
        grammar: None,
        tool: false,
        native: None,
        reasoning_expected: false,

        session_boundary: 0,
        images: Vec::new(),
        audio: None,
        media: crate::modality::MediaSpans::default(),
        streaming: false,
        include_usage: false,
        test: TestControls::default(),
    }
}

pub(crate) fn wave_candidates(count: usize) -> Vec<WaveCandidate> {
    (0..count)
        .map(|lane| {
            let (conn, _client) = pair();
            WaveCandidate {
                stamp: RequestStamp::now(),
                conn,
                req: serde_json::json!({}),
                reply: LaneReply::Chat,
                input: chat_input_of(ember_core::stage::Sampling::default(), 1),
                ownership: PrefixOwnership::Batch {
                    lane,
                    max_batch: count,
                    page_rebinding_measured: true,
                },
                page_base: lane as i64 * 64,
                enqueued_at: std::time::Instant::now(),
            }
        })
        .collect()
}

/// The 32-vs-31 case at the admission seam. A wave of 32 lanes
/// needs 32 pages; a pool of 31 refuses the whole cohort with one typed
/// `KvPoolExhausted`, takes no page, and returns all 32 rows so the caller
/// can answer every client. The same wave against a 32-page pool admits all
/// 32 in one lease.
#[test]
fn a_32_lane_wave_against_31_pool_pages_is_one_typed_refusal() {
    let mut serving = replay_serving(false, &[1], true);
    serving.max_batch = 32;
    // The fixture's 8-row ring cannot admit a 32-lane wave now that a full
    // ring is a typed refusal (that would preempt the pool lease this test
    // exists to check). 64 rows admit the 32-lane wave and its repeat.
    serving.slot_hi = 64;
    serving.kv_pool = Some(PagePool::new(31));

    let mut admitted = match serving.admit_wave(wave_candidates(32)) {
        Ok(lives) => lives,
        Err(_) => panic!("prefix admission precedes the cohort lease"),
    };
    let error = serving
        .lease_pooled_wave(&mut admitted)
        .expect_err("31 pages cannot admit a 32-lane wave");
    let exhausted = error
        .downcast_ref::<KvPoolExhausted>()
        .expect("the refusal is the pool's typed error");
    assert_eq!(exhausted.wanted, 32);
    assert_eq!(exhausted.available, 31);
    assert_eq!(exhausted.shortfall(), 1);
    assert_eq!(admitted.len(), 32, "every row is returned to answer");
    assert!(
        admitted.iter().all(|lane| lane.pool_lease.is_none()),
        "a refused wave holds no page lease"
    );
    assert_eq!(
        serving.kv_pool.as_ref().unwrap().in_use(),
        0,
        "the refusal takes no page"
    );
    drop(admitted);
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 31);

    serving.kv_pool = Some(PagePool::new(32));
    let mut lives = match serving.admit_wave(wave_candidates(32)) {
        Ok(lives) => lives,
        Err(_) => panic!("the pool has room for the cohort"),
    };
    serving
        .lease_pooled_wave(&mut lives)
        .expect("a 32-page pool admits the whole wave");
    assert_eq!(lives.len(), 32);
    assert!(
        lives
            .iter()
            .all(|lane| lane.pool_lease.is_some() && lane.pages.len() == 1),
        "every lane owns exactly its one-page window"
    );
    assert_eq!(serving.kv_pool.as_ref().unwrap().in_use(), 32);
}

#[test]
fn a_page_tag_mismatch_is_a_typed_500() {
    let mismatch = PageTagMismatch {
        row: 3,
        slot: 7,
        page: 42,
        expected: 5,
        found: 6,
    };
    let (status, body) = error_response(&anyhow::Error::new(mismatch), false);
    assert_eq!(status, "500 Internal Server Error");
    assert!(
        body.contains("\"code\":\"page_tag_mismatch\""),
        "the refusal names its code: {body}"
    );
    assert!(body.contains("row 3 slot 7"), "{body}");
    assert!(body.contains("expected tag 5, found 6"), "{body}");
}

#[test]
fn a_wave_capacity_refusal_is_a_typed_503() {
    let (status, body) = error_response(&anyhow::Error::new(PageLeaseBusy), false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"page_lease_busy\""), "{body}");
    let (status, body) = error_response(&anyhow::Error::new(SnapshotCapacity), false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"snapshot_capacity\""), "{body}");
}

/// A batch may mix text and image rows. Only the image row owns a tower; the
/// text rows stay in the decode batch around it and their prefix hits are
/// reset by the tower's page-0 write (`clear_resume_hits_after_tower`).
#[test]
fn mixed_text_and_image_batch_rows_are_routed_by_row() {
    let text = || chat_input_of(ember_core::stage::Sampling::default(), 8);
    let mut image = text();
    image.images = vec![vision_image(225, 56)];
    let rows = [text(), image, text()];
    assert_eq!(
        rows.iter().map(batch_row_is_tower).collect::<Vec<_>>(),
        [false, true, false],
        "the image row takes the single path; both text rows stay batchable"
    );
}

#[test]
fn mixed_settings_on_a_shared_sampling_package_are_a_counted_400() {
    let (first_conn, _first_client) = pair();
    let mut first = test_live(first_conn);
    first.sampling = ember_core::stage::Sampling {
        temperature: 0.1,
        ..Default::default()
    };
    first.budget = 8;
    let lives = vec![first];

    // A different temperature than the admitted lane.
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(ember_core::stage::Sampling::default(), 8),
        true,
    );
    assert!(rejected, "a temperature difference must be rejected");
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_mixed_settings");
    assert_eq!(body["error"]["type"], "invalid_request_error");

    // A different max_tokens than the admitted lane, same rule.
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(lives[0].sampling.clone(), 16),
        true,
    );
    assert!(rejected, "a budget difference must be rejected");
    assert_eq!(metrics.errors, 2);

    // The same settings as the admitted lane, and an empty batch, pass.
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(lives[0].sampling.clone(), 8),
        true,
    );
    assert!(!rejected, "agreeing settings must be admitted");
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &[],
        &chat_input_of(ember_core::stage::Sampling::default(), 8),
        true,
    );
    assert!(!rejected, "the first lane of a batch is never mixed");
    assert_eq!(metrics.errors, 2);
}

#[test]
fn mixed_settings_on_a_per_lane_package_are_honored_not_rejected() {
    // Every store package binds no sampling input in its decode graph: each
    // lane's own init admission carries its settings, so the seam must let
    // disagreeing requests through.
    let (first_conn, _first_client) = pair();
    let mut first = test_live(first_conn);
    first.sampling = ember_core::stage::Sampling {
        temperature: 0.1,
        ..Default::default()
    };
    let lives = vec![first];
    let (mut conn, _client) = pair();
    let mut metrics = Metrics::default();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(ember_core::stage::Sampling::default(), 4),
        false,
    );
    assert!(!rejected);
    assert_eq!(metrics.errors, 0);
}

#[test]
fn malformed_json_stays_a_counted_400_with_a_parseable_body() {
    let parse = serde_json::from_slice::<serde_json::Value>(b"{\"messages\":");
    let err = parse.expect_err("the fixture must not parse");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_request(
        &mut conn,
        &mut metrics,
        "400 Bad Request",
        &format!("invalid JSON request: {err}"),
        "invalid_json",
    );
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"));
    assert_eq!(json_body(&reply)["error"]["code"], "invalid_json");
    assert_eq!(metrics.errors, 1, "inline 4xx is a counted rejection");
}

#[test]
fn inline_401_404_and_503_each_count_once() {
    let mut metrics = Metrics::default();

    let (mut auth, auth_client) = pair();
    reply_error(
        &mut auth,
        &mut metrics,
        "401 Unauthorized",
        "missing or wrong bearer token",
        "invalid_request_error",
        "unauthorized",
    );
    drop(auth);
    assert!(status_line(&read_reply(auth_client)).starts_with("HTTP/1.1 401"));

    let (mut missing, missing_client) = pair();
    reply_error(
        &mut missing,
        &mut metrics,
        "404 Not Found",
        "no such route",
        "invalid_request_error",
        "not_found",
    );
    drop(missing);
    assert!(status_line(&read_reply(missing_client)).starts_with("HTTP/1.1 404"));

    let (mut dead, dead_client) = pair();
    reply_error(
        &mut dead,
        &mut metrics,
        "503 Service Unavailable",
        CONTEXT_DEAD,
        "server_error",
        "context_dead",
    );
    drop(dead);
    assert!(status_line(&read_reply(dead_client)).starts_with("HTTP/1.1 503"));

    assert_eq!(metrics.errors, 3, "one count per rejected request");
}

#[test]
fn a_successful_response_is_unchanged() {
    let (mut conn, client) = pair();
    conn.reply("200 OK", "{\"ok\":true}");
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(
        reply,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\
             Connection: close\r\n\r\n{\"ok\":true}"
    );
}

#[test]
fn a_started_stream_is_not_double_answered() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_delta(&mut conn.stream, "red", &meta, true, None).expect("one delta");

    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("sampler failed after the first token");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a committed stream must not get a second status line: {reply}"
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    assert!(reply.contains("data: "), "the first event is still there");
    assert!(
        !reply.contains("internal server error"),
        "the JSON error body must not be appended to SSE: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

#[test]
fn a_successful_stream_is_unchanged() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_delta(&mut conn.stream, "red", &meta, true, None).expect("one delta");
    write_sse_tail(
        &mut conn.stream,
        &serde_json::json!({
            "choices": [{"finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}
        }),
        &meta,
        true,
        true,
        false,
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(reply.matches("HTTP/1.1").count(), 1);
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    assert!(reply.contains("chat.completion.chunk"));
    assert!(reply.contains("data: "));
    assert!(reply.ends_with("data: [DONE]\n\n"));
    // The tail's two chunks: the finish_reason chunk and (asked for) the usage.
    assert!(reply.contains("\"finish_reason\":\"stop\""));
    assert!(reply.contains("\"usage\""));
}

/// A pooled lane that ended at length names the cause on the SSE terminal
/// chunk too, so a streaming client without `include_usage` sees the typed
/// reason (earlier note 5).
#[test]
fn a_streamed_pool_exhaustion_tail_names_the_finish_detail() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_tail(
        &mut conn.stream,
        &serde_json::json!({
            "choices": [{"finish_reason": "length"}],
            "ember": {"finish_detail": "kv_pool_pages_exhausted"},
        }),
        &meta,
        false,
        false,
        false,
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["choices"][0]["finish_reason"], "length", "{reply}");
    assert_eq!(
        terminal["ember"]["finish_detail"], "kv_pool_pages_exhausted",
        "the terminal chunk names the cause: {reply}"
    );
}

#[test]
fn every_streamed_chunk_carries_id_model_and_created() {
    use std::io::Write as _;
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("qwen3.5-0.8b");
    write_sse_delta(&mut conn.stream, "Red", &meta, true, None).expect("first delta");
    write_sse_delta(&mut conn.stream, " disc", &meta, false, None).expect("second delta");
    let _ = conn.stream.flush();
    drop(conn);

    let reply = read_reply(client);
    let events: Vec<&str> = reply.split("data: ").skip(1).collect();
    assert_eq!(events.len(), 2, "two deltas, two events: {reply}");
    let ids: Vec<String> = events
        .iter()
        .map(|e| serde_json::from_str::<serde_json::Value>(e.trim()))
        .map(|v| v.expect("chunk parses")["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1], "both deltas share the request id");
    let first: serde_json::Value =
        serde_json::from_str(events[0].trim()).expect("first chunk parses");
    assert_eq!(
        first["choices"][0]["delta"]["role"], "assistant",
        "the first delta says who is speaking"
    );
    let second: serde_json::Value =
        serde_json::from_str(events[1].trim()).expect("second chunk parses");
    assert!(
        second["choices"][0]["delta"].get("role").is_none(),
        "only the first delta carries the role"
    );
}

#[test]
fn an_empty_completion_still_carries_the_role() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let resp = serde_json::json!({"choices": [{"finish_reason": "length"}]});
    write_sse_tail(&mut conn.stream, &resp, &meta, false, false, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let role_chunk = reply
        .split("data: ")
        .find(|e| e.contains("\"role\":\"assistant\""))
        .unwrap_or_else(|| panic!("a role-only chunk must precede the finish: {reply}"));
    let parsed: serde_json::Value =
        serde_json::from_str(role_chunk.trim()).expect("the role chunk is JSON");
    assert!(
        parsed["choices"][0]["delta"].get("content").is_none(),
        "the catch-up chunk carries only the role: {parsed}"
    );
}

#[test]
fn wrong_typed_controls_are_refused_not_silently_defaulted() {
    for (name, bad) in [
        ("n", serde_json::json!("4")),
        ("max_tokens", serde_json::json!("8")),
        ("temperature", serde_json::json!("0.7")),
        ("frequency_penalty", serde_json::json!("0.5")),
        ("stream", serde_json::json!("yes")),
        ("stop", serde_json::json!(7)),
        // Found live on GPU (BRIEF-API-GPU row 4): a stringly "true"
        // slipped past the `== Some(true)` refusal and was silently read
        // as the neutral default.
        ("ignore_eos", serde_json::json!("true")),
        ("ignore_eos", serde_json::json!(1)),
        ("continue_final_message", serde_json::json!("false")),
        ("tools", serde_json::json!({"type": "function"})),
        ("tool_choice", serde_json::json!(3)),
        ("tool_choice", serde_json::json!(true)),
        ("parallel_tool_calls", serde_json::json!("true")),
    ] {
        let req = serde_json::json!({"messages": [], name: bad.clone()});
        let errors = request_control_errors(&req);
        assert!(
            errors
                .iter()
                .any(|e| e.contains(name) && e.contains("must be")),
            "{name} with a wrong type must be refused by name: {errors:?}"
        );
    }
    // Correctly typed values still pass the type gate.
    let req = serde_json::json!({
        "messages": [],
        "n": 1,
        "max_tokens": 8,
        "temperature": 0.7,
        "stream": false,
        "stop": ["\n"],
        "ignore_eos": false,
        "continue_final_message": false,
    });
    assert!(request_control_errors(&req).is_empty());
}
#[test]
fn the_usage_chunk_is_sent_only_when_asked_for() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let resp = serde_json::json!({
        "choices": [{"finish_reason": "length"}],
        "usage": {"completion_tokens": 2}
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, true, false, false);
    reply_done(&mut conn.stream);
    drop(conn);
    let reply = read_reply(client);
    assert!(reply.contains("\"finish_reason\":\"length\""));
    assert!(!reply.contains("usage"), "no ask, no usage chunk: {reply}");
}

/// A minimal tool-capable template for the native-format tests. It is written
/// here rather than copied from a model checkpoint: these tests exercise
/// Ember's streaming and parser, and the marker is what selects the native
/// format.
const NATIVE_TEST_TEMPLATE: &str = "\
{% for message in messages %}<|im_start|>{{ message.role }}\n\
{{ message.content }}\n\
<|im_end|>\n\
{% endfor %}{% if tools %}<tools>{% for tool in tools %}\
{{ tool.function.name }} {{ tool|tojson }}\n\
{% endfor %}</tools>{% endif %}\
<function=example_function_name><|im_start|>assistant\n";

pub(crate) fn native_qwen_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        Some(NATIVE_TEST_TEMPLATE),
        "<|im_start|>assistant\n",
        None,
    )
}

pub(crate) fn native_tool_request(parallel: bool, choice: &str) -> serde_json::Value {
    serde_json::json!({
        "tools": [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}},
        ],
        "tool_choice": choice,
        "parallel_tool_calls": parallel,
    })
}

pub(crate) fn qwen_one_call() -> &'static str {
    "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
}

#[test]
fn native_buffered_reply_keeps_parallel_calls_with_unique_ids() {
    let two = "<tool_call>\n<function=lookup>\n<parameter=query>\na\n</parameter>\n</function>\n</tool_call>\n\
                    <tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n</parameter>\n</function>\n</tool_call>";
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        two,
        None,
        true,
        false,
        "resp",
    )
    .expect("native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert!(text.is_empty());
    assert_eq!(message["content"], serde_json::Value::Null);
    let calls = message["tool_calls"].as_array().expect("calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(calls[0]["function"]["arguments"], "{\"query\":\"a\"}");
    assert_eq!(calls[1]["function"]["name"], "compute");
    let ids: std::collections::HashSet<_> = calls
        .iter()
        .map(|call| call["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids.len(), 2, "ids are unique");
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(call["id"], format!("call_resp_{index}"));
    }
}

#[test]
fn native_finish_reason_tracks_stop_eos_and_cap() {
    let front = native_qwen_frontend();
    let request = native_tool_request(true, "auto");
    let (finish, _, _) =
        native_tool_reply(&front, &request, qwen_one_call(), None, true, false, "r")
            .unwrap()
            .unwrap();
    assert_eq!(finish, "tool_calls");
    let (finish, _, _) =
        native_tool_reply(&front, &request, qwen_one_call(), None, false, true, "r")
            .unwrap()
            .unwrap();
    assert_eq!(
        finish, "tool_calls",
        "a complete call survives a client stop and stays executable"
    );
    let (finish, _, _) =
        native_tool_reply(&front, &request, qwen_one_call(), None, false, false, "r")
            .unwrap()
            .unwrap();
    assert_eq!(
        finish, "tool_calls",
        "a complete call after the cap keeps the call and its finish reason"
    );
}

#[test]
fn native_eos_inside_a_call_is_a_typed_failure() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>";
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        true,
        false,
        "r",
    )
    .expect_err("EOS inside a call must not fabricate one");
    assert!(
        error.to_string().contains("incomplete emitted tool call"),
        "{error}"
    );
}

/// A client stop can cut inside a native tool call. The call must not be
/// fabricated from the surviving fragment: the typed incomplete-call
/// contract is retained, exactly as for an EOS inside the frame.
#[test]
fn native_stop_inside_a_call_is_a_typed_failure() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        false,
        true,
        "r",
    )
    .expect_err("a stop-truncated call must not be fabricated");
    assert!(
        error.to_string().contains("incomplete emitted tool call"),
        "{error}"
    );
}

#[test]
fn native_cap_inside_a_call_is_length_with_the_partial_call() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        false,
        false,
        "r",
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["content"], serde_json::Value::Null);
    let calls = message["tool_calls"].as_array().expect("the partial call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    // The stream published the object open, the key and the colon; the
    // value itself was still being parsed, so it was never published.
    assert_eq!(calls[0]["function"]["arguments"], "{\"query\":");
    assert!(!message.to_string().contains("<tool_call>"));
}

#[test]
fn native_cap_keeps_a_prose_answer() {
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        "plain prose",
        None,
        false,
        false,
        "r",
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["content"], "plain prose");
    assert_eq!(text, "plain prose");
    assert!(message.get("tool_calls").is_none());
}

#[test]
fn native_parallel_opt_out_and_named_choice_fail_before_a_second_call() {
    let two = format!("{}\n{}", qwen_one_call(), qwen_one_call());
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(false, "auto"),
        &two,
        None,
        true,
        false,
        "r",
    )
    .expect_err("parallel false must fail");
    assert!(
        error
            .to_string()
            .contains("parallel tool calls are disabled"),
        "{error}"
    );

    let wrong = "<tool_call>\n<function=missing__lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>";
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        wrong,
        None,
        true,
        false,
        "r",
    )
    .expect_err("undeclared name must fail");
    assert!(
        error
            .to_string()
            .contains("undeclared tool missing__lookup"),
        "{error}"
    );

    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "required"),
        "plain prose",
        None,
        true,
        false,
        "r",
    )
    .expect_err("required zero calls must fail");
    assert!(
        error
            .to_string()
            .contains("required tool choice was not satisfied"),
        "{error}"
    );
}

/// One character per token: enough to drive the incremental stream without a
/// package tokenizer, and it makes every prefix a real token prefix.
pub(crate) fn char_tokenizer(
    text: &str,
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    let mut chars: Vec<char> = text.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    let ids: std::collections::HashMap<char, u32> = chars
        .iter()
        .enumerate()
        .map(|(id, ch)| (*ch, id as u32))
        .collect();
    let vocab: serde_json::Map<String, serde_json::Value> = ids
        .iter()
        .map(|(ch, id)| (ch.to_string(), serde_json::json!(id)))
        .collect();
    let doc = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "model": {"vocab": vocab, "merges": []},
    });
    (
        ember_core::Tokenizer::from_json(doc.to_string().as_bytes()).expect("test tokenizer"),
        ids,
    )
}

/// The explicit `tools: []` refusal is the
/// `chat_input` check, extracted so it is executable without a device.
#[test]
fn chat_input_refuses_empty_tools_only_on_a_native_package() {
    let request = serde_json::json!({"tools": [], "tool_choice": "auto"});
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("neutral tools parse")
        .expect("neutral plan");
    assert!(plan.neutral());
    let refusal = native_empty_tools_refusal(Some(&plan), true)
        .expect_err("a native package must refuse an empty declaration");
    assert_eq!(
        refusal.message(),
        "tools must declare at least one function"
    );
    assert_eq!(refusal.code(), "invalid_request");
    assert!(
        native_empty_tools_refusal(Some(&plan), false).is_ok(),
        "a package with no tool surface keeps its capability refusal"
    );
    assert!(
        native_empty_tools_refusal(None, true).is_ok(),
        "a request with no tools key is not an empty declaration"
    );
}

/// `parallel_tool_calls: false` owns the first system turn.
#[test]
fn parallel_tool_calls_false_states_the_policy_in_the_first_system_turn() {
    let request = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "parallel_tool_calls": false,
    });
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    assert_eq!(plan.parallel, Some(false));

    let mut messages = vec![ember_core::Message::user("hi")];
    apply_native_parallel_policy(&mut messages, &plan);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, "Call at most one function.");
    assert_eq!(messages[1].role, "user");

    let mut with_system = vec![
        ember_core::Message::system("be brief"),
        ember_core::Message::user("hi"),
    ];
    apply_native_parallel_policy(&mut with_system, &plan);
    assert_eq!(with_system.len(), 2);
    assert_eq!(
        with_system[0].content,
        "Call at most one function.\n\nbe brief"
    );

    let parallel = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "parallel_tool_calls": true,
    });
    let plan = crate::grammar_serve::tool_plan(&parallel)
        .expect("tool plan")
        .expect("constraining plan");
    let mut untouched = vec![ember_core::Message::user("hi")];
    apply_native_parallel_policy(&mut untouched, &plan);
    assert_eq!(untouched.len(), 1);
    assert_eq!(untouched[0].role, "user");
}

/// The single-request sink used by `handle()` must own a
/// native lane. This drives that sink (not `chat_reply()`) with the exact
/// production parser configuration and asserts that no marker byte is
/// published as content, the argument fragments are incremental, and their
/// concatenation is byte-identical to the buffered call.
#[test]
fn handle_single_request_native_sse_is_incremental_without_markers() {
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
                       <parameter=data>\n{\"a\":[1,true,null]}\n</parameter>\n\
                       <parameter=options>\n{\"scale\":1.5,\"nullable\":null}\n</parameter>\n\
                       </function>\n</tool_call>";
    let request = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "data": {},
                        "options": {
                            "type": "object",
                            "properties": {
                                "scale": {"type": "number"},
                                "nullable": {"type": "string"}
                            }
                        }
                    }
                }
            }
        }],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
    });
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    assert!(
        config
            .schemas
            .as_ref()
            .is_some_and(|schemas| schemas.contains_key("lookup")),
        "the single-request lane uses the production schema map"
    );
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(NativeStream::new(config, chunk.id.as_str()));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    for id in &ids {
        out.push(*id);
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                &request,
                &out,
                false,
                &mut native,
                false,
                &mut role_sent,
                &chunk,
                &tokenizer,
                false,
                &mut saw_tool,
            )
            .expect("single-request native sink"),
            "a native lane must own every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            &request,
            &out,
            false,
            &mut native,
            false,
            &mut role_sent,
            &chunk,
            &tokenizer,
            true,
            &mut saw_tool,
        )
        .expect("single-request native finalization"),
        "the final flush still belongs to the native lane"
    );
    assert!(
        native.as_ref().expect("lane").parser.is_complete(),
        "the fixture closes its call"
    );
    assert!(
        saw_tool,
        "the single-request sink reports the streamed ToolBegin"
    );
    let mut absent_native = None;
    let mut gated_role = false;
    let mut gated_saw_tool = false;
    assert!(
        !stream_single_request_native(
            &mut conn.stream,
            &request,
            &out,
            true,
            &mut absent_native,
            false,
            &mut gated_role,
            &chunk,
            &tokenizer,
            true,
            &mut gated_saw_tool,
        )
        .expect("legacy tool gate"),
        "a legacy JSON-grammar tool lane never enters the native sink"
    );

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_arguments = buffered["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("buffered arguments");
    assert_eq!(
        buffered_arguments,
        r#"{"query":"x","data":{"a":[1,true,null]},"options":{"scale":1.5,"nullable":"null"}}"#,
        "untyped nested JSON keeps its native type; explicit string null becomes \"null\""
    );

    // `handle()` suppresses the terminal blob when the native lane has
    // already published a ToolBegin. Emit the same tail here and assert it
    // does not repeat the call.
    let response = serde_json::json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": buffered,
        }],
    });
    write_sse_tail(
        &mut conn.stream,
        &response,
        &chunk,
        role_sent,
        false,
        native.as_ref().is_some_and(|native| native.saw_tool),
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "no native marker byte may appear as content: {reply}"
    );
    let frames = data_frames(&reply);
    let mut arguments = String::new();
    let mut fragments = 0usize;
    let mut name = None;
    for frame in &frames {
        let Some(call) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
        else {
            continue;
        };
        if let Some(part) = call["function"]["arguments"].as_str() {
            arguments.push_str(part);
            if !part.is_empty() {
                fragments += 1;
            }
        }
        if let Some(got) = call["function"]["name"].as_str() {
            name = Some(got.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("lookup"));
    assert_eq!(arguments, buffered_arguments);
    assert!(
        fragments >= 2,
        "single-request arguments are incremental, not one blob: {reply}"
    );
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| {
                    calls.iter().any(|call| {
                        call["function"]["arguments"].as_str() == Some(buffered_arguments)
                    })
                })
        }),
        "the tail must not repeat the streamed call as one terminal blob: {reply}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| { frame["choices"][0]["finish_reason"] == "tool_calls" }),
        "the single-request stream still carries the success finish: {reply}"
    );
    assert!(
        reply.contains("data: [DONE]"),
        "the single-request stream closes with [DONE]: {reply}"
    );
}

/// The exact single-request native publication sequence `handle()` uses:
/// begin SSE, feed every token through `stream_single_request_native`, then
/// run the finalizing flush. Keeping the transport and parser real lets the
/// terminal-error regressions below force the production seams without a
/// CUDA `Serving`.
pub(crate) struct ForcedSingleNative {
    pub(crate) conn: NetConn,
    pub(crate) client: TcpStream,
    pub(crate) native: NativeStream,
    pub(crate) chunk: ChunkMeta,
    pub(crate) role_sent: bool,
}

pub(crate) fn force_single_request_native(
    request: &serde_json::Value,
    fixture: &str,
) -> ForcedSingleNative {
    let plan = crate::grammar_serve::tool_plan(request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(NativeStream::new(config, chunk.id.as_str()));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    for id in &ids {
        out.push(*id);
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                request,
                &out,
                false,
                &mut native,
                false,
                &mut role_sent,
                &chunk,
                &tokenizer,
                false,
                &mut saw_tool,
            )
            .expect("single-request native sink"),
            "a native lane must own every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            request,
            &out,
            false,
            &mut native,
            false,
            &mut role_sent,
            &chunk,
            &tokenizer,
            true,
            &mut saw_tool,
        )
        .expect("single-request native finalization"),
        "the final flush still belongs to the native lane"
    );
    ForcedSingleNative {
        conn,
        client,
        native: native.expect("forced native lane"),
        chunk,
        role_sent,
    }
}

/// The fixed B2-T contract: a required no-call answer has already published
/// content, but the single-request finalizer must answer `chat_reply`'s
/// finish-time refusal with one typed terminal frame and no success tail.
#[test]
fn handle_single_request_required_no_call_has_one_terminal_error() {
    let request = native_tool_request(true, "required");
    let fixture = "plain prose";
    let mut forced = force_single_request_native(&request, fixture);
    assert!(!forced.native.saw_tool, "prose has no open tool frame");
    assert!(
        forced.native.parser.is_complete(),
        "the required contract is finish-only, so the incomplete guard misses this case"
    );
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect_err("required choice with no call must fail at finish");
    assert!(
        error
            .to_string()
            .contains("required tool choice was not satisfied"),
        "{error}"
    );
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let reply_result = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        forced.native.saw_tool,
    );
    assert!(
        reply_result.is_err(),
        "the finish contract must fail the request"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert_eq!(errors.len(), 1, "exactly one terminal error: {reply}");
    assert_eq!(errors[0]["error"]["code"], "internal_error", "{reply}");
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        streamed, fixture,
        "the prose was already published before the finish contract: {reply}"
    );
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success terminator: {reply}"
    );
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "a failed stream has no success finish: {reply}"
    );
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "{reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// The selected-tool shape takes the same finish-only path as `required`.
#[test]
fn handle_single_request_selected_no_call_has_one_terminal_error() {
    let mut request = native_tool_request(true, "auto");
    request["tool_choice"] = serde_json::json!({
        "type": "function",
        "function": {"name": "lookup"},
    });
    let fixture = "plain prose";
    let mut forced = force_single_request_native(&request, fixture);
    assert!(!forced.native.saw_tool);
    assert!(forced.native.parser.is_complete());
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect_err("selected tool with no call must fail at finish");
    assert!(
        error
            .to_string()
            .contains("required tool choice was not satisfied"),
        "{error}"
    );
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let reply_result = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        forced.native.saw_tool,
    );
    assert!(
        reply_result.is_err(),
        "the selected contract must fail the request"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame.get("error").is_some())
            .count(),
        1,
        "exactly one terminal error: {reply}"
    );
    assert!(!reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "no success finish after the error: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// A required plan that does produce a call keeps the success tail: one
/// `tool_calls` finish, `[DONE]`, no error and no raw marker content.
#[test]
fn handle_single_request_required_call_keeps_the_success_tail() {
    let request = native_tool_request(true, "required");
    let fixture = qwen_one_call();
    let mut forced = force_single_request_native(&request, fixture);
    assert!(forced.native.saw_tool);
    assert!(forced.native.parser.is_complete());
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect("required call")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    let arguments = message["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("arguments")
        .to_string();
    let response = serde_json::json!({
        "choices": [{"finish_reason": finish, "message": message}],
    });
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let delivered = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Ok(response),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        forced.native.saw_tool,
    )
    .expect("a successful required call");
    assert_eq!(delivered["choices"][0]["finish_reason"], "tool_calls");
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    assert!(
        !frames.iter().any(|frame| frame.get("error").is_some()),
        "a successful call has no terminal error: {reply}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "tool_calls"),
        "the success finish remains: {reply}"
    );
    assert!(reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "{reply}"
    );
    let mut streamed = String::new();
    for frame in &frames {
        if let Some(part) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
            .and_then(|call| call["function"]["arguments"].as_str())
        {
            streamed.push_str(part);
        }
    }
    assert_eq!(streamed, arguments);
}

/// The pre-existing truncated-call terminal remains one error: a later
/// finalizer call must not append a second error after it.
#[test]
fn handle_single_request_truncated_call_keeps_one_terminal_error() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let request = native_tool_request(true, "required");
    let mut forced = force_single_request_native(&request, &full[..cut]);
    assert!(forced.native.saw_tool);
    assert!(!forced.native.parser.is_complete());
    let error = anyhow::Error::new(NativeStreamFailure(
        "incomplete emitted tool call".to_owned(),
    ));
    assert!(write_chat_stream_failure(&mut forced.conn, &error, false));
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let repeated = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        forced.native.saw_tool,
    );
    assert!(
        repeated.is_err(),
        "the truncated call remains a request failure"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert_eq!(
        errors.len(),
        1,
        "the incomplete terminal is not repeated: {reply}"
    );
    assert_eq!(errors[0]["error"]["code"], "incomplete_tool_call");
    assert!(!reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "no success finish after a truncated call: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// A streaming lane that ends with an incomplete native tool call is still
/// an answered request: its deltas and one typed terminal frame went to the
/// client, so it publishes the same `[ request ]` line and per-request
/// counters a success does, with `finish error`.
///
/// The gate is the committed SSE 200 (`lane.streaming && lane.sink.started()
/// && lane.sink.is_sse()`), not the absence of a failure: a lane answered
/// with a JSON `500`/`503` before its stream committed publishes no record.
#[test]
fn a_failed_streaming_lane_publishes_one_request_line_and_its_counters() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let partial = &full[..cut];
    let (tokenizer, char_ids) = char_tokenizer(partial);
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    live.req = native_tool_request(true, "auto");
    // The last fixture token is held back: the record must report the
    // published prefix, not the whole prompt fixture.
    let published = ids.len() - 1;
    live.out = ids[..published].to_vec();
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("partial native stream");
    assert!(
        !live.native.as_ref().unwrap().parser.is_complete(),
        "the frame the stop closed is incomplete"
    );
    // A sampled stop id ended the turn inside the call. A token cap is not
    // a failure any more, so the record's error arm needs this stop.
    live.stopped = true;
    live.timing.note(published, std::time::Instant::now());
    let mut serving = replay_serving(false, &ids, false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    let line = crate::serve_log::take_last_request_line()
        .expect("an answered failed lane publishes its one [ request ] line");
    assert!(
        line.contains(&format!("out {published}")),
        "the published tokens are the request's completion count: {line}"
    );
    assert!(
        !line.contains(&format!("out {}", ids.len())),
        "the record must not count the held-back token: {line}"
    );
    assert!(
        line.contains("finish error"),
        "the failure is named: {line}"
    );
    assert_eq!(
        serving.metrics.requests, 1,
        "the request is counted once: {line}"
    );
    assert_eq!(
        serving.metrics.time_to_first_token_seconds.count, 1,
        "its TTFT is sampled: {line}"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 1,
        "its cached sample is counted: {line}"
    );
    assert_eq!(
        serving.metrics.errors, 1,
        "the typed error counter still moves once"
    );
    drop(serving);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "the committed stream keeps its 200: {reply:?}"
    );
    let frames = data_frames(&reply);
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame.get("error").is_some())
            .count(),
        1,
        "the client read one typed terminal frame: {reply}"
    );
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success tail: {reply}"
    );
}

/// A lane cut inside a native tool call still completed its prefill, so it
/// publishes the checkpoint at its prompt boundary instead of abandoning
/// it: the next turn of the conversation restores that span instead of
/// re-prefilling the whole prompt. Before this, every `finish error` turn
/// left no entry.
///
/// The lane carries the typed incomplete-call failure: a stop/EOS inside
/// the emitted frame. A token cap finishes `length` and publishes through
/// the success tail instead.
#[test]
fn a_stopped_native_tool_call_on_a_lane_publishes_its_prompt_boundary_checkpoint() {
    let page = 16usize;
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    live.ids = (0..80).collect();
    live.out = vec![1, 2, 3];
    live.cache_boundary = 64;
    live.session_boundary = 64;
    live.resume.snapshot_slot = 2;
    live.prefill_cohort = 1;
    live.state_arm = StateArm::Dense;
    let mut serving = pooled_hit_serving(page, 8);
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(6)
        .expect("lease");
    live.pages = lease.pages().iter().take(5).map(|id| *id as i32).collect();
    live.pool_lease = Some(lease);
    live.failure = Some(anyhow::Error::new(NativeStreamFailure(
        "incomplete emitted tool call".to_owned(),
    )));
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "the failed lane is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert_eq!(
        serving.cached.len(),
        1,
        "the capped turn published its prompt-boundary checkpoint"
    );
    assert_eq!(serving.cached[0].key.span(), 64);
    assert_eq!(
        serving.cached[0].slot, 2,
        "it holds the lane's snapshot row"
    );

    let next: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the next turn admits");
    assert_eq!(
        admission.resume.prefix_len, 64,
        "the next turn hits the capped turn's checkpoint"
    );
}

/// The single-request path, not just a lane. A streamed native tool call
/// cut inside its frame (a stop/EOS before the call closed) still completed
/// its prefill, so `handle_request` publishes the prompt-boundary checkpoint
/// the conversation's next turn restores. Before this, `handle_request`
/// called `prefix_abandon` on the same typed failure the lane finalizer
/// publishes for, so a single-device `--contract --session-cache on` boot
/// re-prefilled the whole prompt on the next turn.
///
/// The checkpoint boundary comes from the substituted ladder
/// (`ScriptedRun::cache_boundary`): a CPU replay launches no device
/// snapshot, so the script reports the split snapshot the ladder would have
/// accepted.
#[test]
fn a_stopped_native_tool_call_on_the_single_path_publishes_its_checkpoint() {
    let page = 16usize;
    let (_tokenizer, ids) = replay_tokenizer();
    // The call never closes: the parser stays incomplete, which is the
    // typed failure this seam answers.
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nxy";
    let tokens: Vec<u32> = partial.chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    // A native tool prompt carries the template's tool preamble, which is
    // longer than the replay boot's default 64 pages.
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving.chat = native_qwen_frontend();
    serving.render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: serving.chat.style,
        ..ember_core::RenderOptions::default()
    };
    let boundary = 16;
    serving
        .scripted
        .as_mut()
        .expect("scripted run")
        .cache_boundary = boundary;
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(64)}],
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }],
        "tool_choice": "auto",
        "stream": true,
        "max_tokens": 64,
    });
    // `handle_request` answers the cut call with its typed terminal and
    // returns the same failure to its caller; the production driver (and
    // the test harness) treats it as an error, so drive the pair directly.
    let request = |serving: &mut Serving, body: &serde_json::Value| {
        let (mut conn, client) = pair();
        let raw = serde_json::to_vec(body).expect("request json");
        serving
            .handle_request(
                &mut conn,
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                raw,
                String::new(),
                None,
            )
            .expect_err("the cut call is the typed terminal");
        drop(conn);
        read_reply(client)
    };
    let reply = request(&mut serving, &body);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    assert!(
        reply.contains("incomplete emitted tool call"),
        "the client reads the typed terminal: {reply}"
    );
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success tail: {reply}"
    );
    assert_eq!(
        serving.metrics.session_admission_misses, 1,
        "the first turn was a full prefill"
    );
    assert_eq!(
        serving.cached.len(),
        1,
        "the stopped turn published its prompt-boundary checkpoint"
    );
    assert_eq!(serving.cached[0].key.span(), boundary);
    assert!(
        (serving.slot_lo..=serving.slot_hi).contains(&serving.cached[0].slot),
        "it holds the request's snapshot row: {}",
        serving.cached[0].slot
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "the claim closed the reservation"
    );

    // The next turn of the conversation restores that boundary instead of
    // re-prefilling the prompt.
    let reply = request(&mut serving, &body);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    assert_eq!(
        serving.metrics.session_admission_hits, 1,
        "the next turn hits the stopped turn's checkpoint: {reply}"
    );
    assert_eq!(
        serving.cached.len(),
        1,
        "the hit neither replaced nor duplicated the entry"
    );
}

/// A buffered (non-streaming) lane that fails publishes no record: the
/// client receives the JSON error body, so no token ever reached it and
/// the request belongs to `ember_errors_total` only
/// `ember_requests_total`).
#[test]
fn a_failed_buffered_lane_publishes_no_request_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = false;
    live.out = vec![1, 2, 3];
    live.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(0)));
    let mut serving = replay_serving(false, &[1, 2, 3], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert_eq!(
        crate::serve_log::take_last_request_line(),
        None,
        "a lane whose tokens never reached the client publishes no record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.completion_tokens, 0,
        "no completion token is counted"
    );
    assert_eq!(
        serving.metrics.time_to_first_token_seconds.count, 0,
        "no TTFT is sampled"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 0,
        "no cached sample is counted"
    );
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
}

/// A streaming lane that fails before its 200 is committed takes the same
/// JSON error path, even though the terminal marks the connection started
/// afterwards; the gate reads the state before that write.
#[test]
fn a_failed_uncommitted_stream_publishes_no_request_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    assert!(live.streaming, "the lane is a streaming lane");
    assert!(!live.sink.started(), "the header is not committed yet");
    live.out = vec![1, 2, 3];
    live.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(0)));
    let mut serving = replay_serving(false, &[1, 2, 3], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "an uncommitted stream publishes no record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.completion_tokens, 0,
        "no completion token is counted"
    );
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
}

/// A streaming lane that already carries a JSON error status has
/// `started() == true` but no SSE framing; the finalizer must not publish
/// an answer record for it.
#[test]
fn a_started_json_error_is_not_a_committed_stream_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.reply(
        LaneReplyRoute::ChatFinal,
        "500 Internal Server Error",
        r#"{"error":{"message":"already answered"}}"#,
    );
    assert!(live.sink.started(), "the JSON status line is committed");
    assert!(!live.sink.is_sse(), "the response is not an SSE stream");
    live.failure = Some(anyhow::anyhow!("the late failure"));
    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "a JSON error is not a committed stream record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.errors, 1,
        "the late failure is counted once"
    );
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
    assert!(
        !reply.contains("data: "),
        "a JSON error gets no SSE terminal frame: {reply:?}"
    );
}

#[test]
fn native_stream_publishes_incremental_arguments_and_no_terminal_blob() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto");
    live.out = ids;
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    config.declared_tools = Some(vec!["lookup".into()]);
    live.native = Some(NativeStream::new(config, "resp"));
    stream_native_delta(&mut live, &tokenizer, true).expect("native stream");
    drop(live);

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_calls = buffered["tool_calls"].as_array().expect("buffered calls");

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert!(
        frames.len() >= 3,
        "role, begin, argument fragments: {reply}"
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "no native frame byte is published as content: {reply}"
    );
    let mut arguments = String::new();
    let mut fragments = 0usize;
    let mut name = None;
    for frame in &frames {
        let Some(call) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
        else {
            continue;
        };
        if let Some(part) = call["function"]["arguments"].as_str() {
            arguments.push_str(part);
            if !part.is_empty() {
                fragments += 1;
            }
        }
        if let Some(got) = call["function"]["name"].as_str() {
            name = Some(got.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("lookup"));
    assert_eq!(arguments, r#"{"query":"x"}"#);
    assert!(
        fragments >= 2,
        "arguments are incremental, not one terminal blob: {reply}"
    );
    // Buffered and streaming are two projections of one parse: same id,
    // same name, same append-only argument string.
    assert_eq!(buffered_calls.len(), 1);
    assert_eq!(buffered_calls[0]["id"], "call_resp_0");
    assert_eq!(buffered_calls[0]["function"]["name"], "lookup");
    assert_eq!(
        buffered_calls[0]["function"]["arguments"], arguments,
        "the streamed fragments reconstruct the buffered arguments"
    );
}

#[test]
fn native_scalar_whitespace_is_identical_buffered_and_streamed() {
    // Exact fixture: the trailing space commits a string,
    // so buffered and SSE must both reconstruct `{"n":"42 "}`. The old
    // close re-parsed the raw bytes and silently published the number 42.
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=n>\n42 \n</parameter>\n</function>\n</tool_call>";
    let expected = r#"{"n":"42 "}"#;
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto");
    live.out = ids;
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    config.declared_tools = Some(vec!["lookup".into()]);
    live.native = Some(NativeStream::new(config, "resp"));
    stream_native_delta(&mut live, &tokenizer, true).expect("native scalar stream");
    drop(live);

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "resp",
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_arguments = buffered["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("buffered arguments");
    assert_eq!(buffered_arguments, expected);

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let mut arguments = String::new();
    for frame in &frames {
        if let Some(part) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
            .and_then(|call| call["function"]["arguments"].as_str())
        {
            arguments.push_str(part);
        }
    }
    assert_eq!(arguments, buffered_arguments, "SSE vs buffered: {reply}");
    assert_eq!(arguments, expected, "no string<->number coercion: {reply}");
}
