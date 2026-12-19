//! Independence property tests for the wire layer: error envelopes, the bearer
//! decision, SSE framing, and `/v1/completions` parsing. Each case is
//! deterministic and CPU-only; nothing here opens a socket or reads a clock.
use super::*;

// ---------------------------------------------------------------------------
// Error envelopes
// ---------------------------------------------------------------------------

const STATUSES: [u16; 9] = [400, 401, 403, 404, 413, 418, 429, 500, 503];

const MESSAGES: [&str; 6] = [
    "",
    "bad request",
    "quote \" backslash \\",
    "line\nbreak\tand tab",
    "unicode é 世界",
    "<html> & 'quotes'",
];

fn object_keys(value: &Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .unwrap_or_else(|| panic!("expected a JSON object: {value}"))
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

/// The OpenAI error name for a status, written independently of the module's
/// own table so a change to one is caught by the other.
fn openai_kind(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "invalid_request_error",
    }
}

fn anthropic_kind(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500..=599 => "api_error",
        _ => "invalid_request_error",
    }
}

#[test]
fn error_envelopes_have_exactly_the_public_shape() {
    for status in STATUSES {
        for message in MESSAGES {
            let openai = openai_error(status, message);
            assert_eq!(object_keys(&openai), ["error"]);
            let error = &openai["error"];
            assert_eq!(object_keys(error), ["code", "message", "param", "type"]);
            assert_eq!(error["message"], message);
            assert_eq!(error["type"], openai_kind(status));
            assert_eq!(error["code"], openai_kind(status));
            assert_eq!(error["param"], Value::Null);
            for key in ["message", "type", "code"] {
                assert!(error[key].is_string(), "{status} {key} is a string");
            }

            let failure = openai_failure(status, "named_code", message);
            assert_eq!(object_keys(&failure), ["error"]);
            let error = &failure["error"];
            assert_eq!(object_keys(error), ["code", "message", "param", "type"]);
            assert_eq!(error["message"], message);
            assert_eq!(error["type"], openai_kind(status));
            assert_eq!(error["code"], "named_code");
            assert_eq!(error["param"], Value::Null);

            let anthropic = anthropic_error(status, message);
            assert_eq!(object_keys(&anthropic), ["error", "type"]);
            assert_eq!(anthropic["type"], "error");
            let error = &anthropic["error"];
            assert_eq!(object_keys(error), ["message", "type"]);
            assert_eq!(error["message"], message);
            assert_eq!(error["type"], anthropic_kind(status));

            let ollama = ollama_error(message);
            assert_eq!(object_keys(&ollama), ["error"]);
            assert_eq!(ollama["error"], message);
        }
    }
}

#[test]
fn wire_protocol_error_and_failure_agree_on_the_kind() {
    for status in STATUSES {
        for message in MESSAGES {
            for protocol in [
                WireProtocol::Chat,
                WireProtocol::Completions,
                WireProtocol::Messages,
                WireProtocol::Responses,
                WireProtocol::Ollama,
            ] {
                let error = protocol.error(status, message);
                let failure = protocol.failure(status, "named_code", message);
                match protocol {
                    WireProtocol::Messages => {
                        assert_eq!(error, anthropic_error(status, message));
                        // The Anthropic envelope has no code slot; the named
                        // code is dropped rather than smuggled into `type`.
                        assert_eq!(failure, error);
                        assert_eq!(failure["error"]["type"], anthropic_kind(status));
                    }
                    WireProtocol::Ollama => {
                        assert_eq!(error, ollama_error(message));
                        assert_eq!(failure, error);
                    }
                    WireProtocol::Chat | WireProtocol::Completions | WireProtocol::Responses => {
                        assert_eq!(error["error"]["type"], openai_kind(status));
                        assert_eq!(failure["error"]["type"], openai_kind(status));
                        assert_eq!(error["error"]["code"], openai_kind(status));
                        assert_eq!(failure["error"]["code"], "named_code");
                        assert_eq!(error["error"]["param"], Value::Null);
                        assert_eq!(failure["error"]["param"], Value::Null);
                    }
                }
            }
        }
    }
}

#[test]
fn model_not_found_keeps_the_models_api_shape() {
    let (status, body) = model_not_found("org/nope");
    assert_eq!(status, 404);
    assert_eq!(object_keys(&body), ["error"]);
    let error = &body["error"];
    assert_eq!(object_keys(error), ["code", "message", "param", "type"]);
    assert_eq!(error["type"], "invalid_request_error");
    assert_eq!(error["param"], "model");
    assert_eq!(error["code"], "model_not_found");
    assert_eq!(error["message"], "The model `org/nope` does not exist.");
}

#[test]
fn route_paths_map_to_the_documented_family() {
    for path in [
        "/v1/messages",
        "/v1/messages?trace=1",
        "/v1/messages/count_tokens",
        "/anthropic/v1/messages",
        "/anthropic/v1/messages/count_tokens",
        "/v1/files",
        "/v1/files/file-api-aa",
        "/anthropic/v1/files",
        "/anthropic/v1/files/file-api-aa",
    ] {
        assert_eq!(
            WireProtocol::from_path(path),
            WireProtocol::Messages,
            "{path}"
        );
    }
    assert_eq!(
        WireProtocol::from_path("/v1/responses"),
        WireProtocol::Responses
    );
    assert_eq!(
        WireProtocol::from_path("/v1/completions"),
        WireProtocol::Completions
    );
    for path in ["/api/tags", "/api/show", "/api/generate", "/api/chat"] {
        assert_eq!(
            WireProtocol::from_path(path),
            WireProtocol::Ollama,
            "{path}"
        );
    }
    for path in [
        "/v1/chat/completions",
        "/v1/models",
        "/v1/files-not-a-route",
        "/health",
        "/v1/no-such-route",
    ] {
        assert_eq!(WireProtocol::from_path(path), WireProtocol::Chat, "{path}");
    }
}

// ---------------------------------------------------------------------------
// The bearer decision
// ---------------------------------------------------------------------------

/// The 401 body a refusal must carry. Written as a literal, not by calling the
/// module's builders, so the auth test is independent of the envelope test.
fn auth_refusal(protocol: WireProtocol) -> Value {
    match protocol {
        WireProtocol::Messages => json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "missing or invalid API key",
            },
        }),
        _ => json!({
            "error": {
                "message": "missing or invalid API key",
                "type": "authentication_error",
                "param": null,
                "code": "authentication_error",
            },
        }),
    }
}

/// The stated invariant: accept iff at least one route credential is present,
/// every presented route credential matches, and a present `Authorization`
/// header is a Bearer one. `matched` is what `ApiKeys::check` returns for the
/// one valid token.
fn expected_auth(
    protocol: WireProtocol,
    authorization: Option<&str>,
    x_api_key: Option<&str>,
    matched: &Option<std::sync::Arc<str>>,
) -> Result<Option<std::sync::Arc<str>>, Value> {
    let bearer = authorization.and_then(|value| value.strip_prefix("Bearer "));
    let native = if protocol == WireProtocol::Messages {
        x_api_key
    } else {
        None
    };
    let presented = bearer.is_some() || native.is_some();
    let authorization_ok = match authorization {
        None => true,
        Some(_) => bearer == Some("alpha"),
    };
    let native_ok = match native {
        None => true,
        Some(token) => token == "alpha",
    };
    if presented && authorization_ok && native_ok {
        Ok(matched.clone())
    } else {
        Err(auth_refusal(protocol))
    }
}

#[test]
fn auth_matrix_matches_the_stated_credential_invariant() {
    let keys = crate::serve::api_keys::ApiKeys::from_plain("alpha");
    let matched = keys.check("alpha");
    assert!(matched.is_some());
    let authorizations = [
        None,
        Some("Bearer alpha"),
        Some("Bearer nope"),
        Some("Bearer "),
        Some("Basic alpha"),
        Some("bearer alpha"),
    ];
    let native_headers = [None, Some("alpha"), Some("nope"), Some("")];
    for protocol in [WireProtocol::Chat, WireProtocol::Messages] {
        for authorization in authorizations {
            for x_api_key in native_headers {
                assert_eq!(
                    authorize(protocol, Some(&keys), authorization, x_api_key),
                    expected_auth(protocol, authorization, x_api_key, &matched),
                    "{protocol:?} authorization={authorization:?} x-api-key={x_api_key:?}"
                );
            }
        }
        // An open boot authenticates nothing and names nothing.
        assert_eq!(
            authorize(protocol, None, Some("Bearer alpha"), Some("alpha")),
            Ok(None)
        );
    }
}

#[test]
fn auth_names_the_matched_token_among_many_and_prefers_the_bearer() {
    let temp = std::env::temp_dir();
    let path = temp.join(format!(
        "ember-independence-auth-{}.txt",
        std::process::id()
    ));
    let tokens = [
        ("cell-a", "tok-a"),
        ("cell-b", "tok-b"),
        ("cell-c", "tok-c"),
        ("cell-d", "tok-d"),
    ];
    let mut text = String::new();
    for (name, token) in tokens {
        let digest = hex::encode(sha2::Sha256::digest(token.as_bytes()));
        text.push_str(&format!("{name} {digest}\n"));
    }
    std::fs::write(&path, text).expect("write the token-hashes file");
    let keys =
        crate::serve::api_keys::ApiKeys::from_token_hashes_file(&path).expect("the digests parse");
    let _ = std::fs::remove_file(&path);

    for (name, token) in tokens {
        let expected = Some(std::sync::Arc::<str>::from(name));
        let bearer = format!("Bearer {token}");
        assert_eq!(
            authorize(WireProtocol::Chat, Some(&keys), Some(bearer.as_str()), None),
            Ok(expected.clone()),
            "{name}: Bearer"
        );
        assert_eq!(
            authorize(WireProtocol::Messages, Some(&keys), None, Some(token)),
            Ok(expected.clone()),
            "{name}: x-api-key"
        );
        assert_eq!(
            authorize(
                WireProtocol::Messages,
                Some(&keys),
                Some(bearer.as_str()),
                Some(token)
            ),
            Ok(expected),
            "{name}: both spellings name the same token"
        );
    }

    // Two different configured tokens still authenticate, and the Bearer's
    // public name is the stable attribution.
    assert_eq!(
        authorize(
            WireProtocol::Messages,
            Some(&keys),
            Some("Bearer tok-a"),
            Some("tok-b")
        ),
        Ok(Some(std::sync::Arc::<str>::from("cell-a")))
    );
    assert!(authorize(WireProtocol::Chat, Some(&keys), Some("Bearer nope"), None).is_err());
    assert!(authorize(WireProtocol::Messages, Some(&keys), None, Some("nope")).is_err());
}

// ---------------------------------------------------------------------------
// SSE framing
// ---------------------------------------------------------------------------

enum ParsedFrame {
    Done,
    Event { event: Option<String>, data: Value },
}

/// Parse one rendered frame back into its event name and payload. The parser
/// asserts the framing properties this layer owns: exactly one blank line at
/// the end, and no raw newline inside the data line.
fn parse_rendered_frame(rendered: &str) -> ParsedFrame {
    let Some(body) = rendered.strip_suffix("\n\n") else {
        panic!("a frame ends with one blank line: {rendered:?}");
    };
    let (event, data) = match body.strip_prefix("event: ") {
        Some(rest) => {
            let Some((name, rest)) = rest.split_once('\n') else {
                panic!("an event line ends before the data line: {rendered:?}");
            };
            let Some(data) = rest.strip_prefix("data: ") else {
                panic!("a named frame has one data line: {rendered:?}");
            };
            (Some(name.to_string()), data)
        }
        None => {
            let Some(data) = body.strip_prefix("data: ") else {
                panic!("a frame starts with `event: ` or `data: `: {rendered:?}");
            };
            (None, data)
        }
    };
    if data == "[DONE]" {
        return ParsedFrame::Done;
    }
    assert!(
        !data.contains('\n'),
        "the data line carries no raw newline: {rendered:?}"
    );
    ParsedFrame::Event {
        event,
        data: serde_json::from_str(data).expect("the data line is JSON"),
    }
}

/// A deterministic JSON value covering nulls, booleans, integers, floats,
/// strings with quotes/backslashes/newlines/tabs/unicode/control characters,
/// nested arrays and objects.
fn generated_value(seed: u64, depth: u8) -> Value {
    let leaf = match seed % 8 {
        0 => Value::Null,
        1 => Value::Bool(seed.is_multiple_of(3)),
        2 => json!(seed as i64 * 1_000_003 - 7),
        // An exact binary fraction: JSON text round-trips to the same f64.
        // (A repeating decimal need not survive parse->serialize->parse; the
        // framing rule is tested, not float formatting.)
        3 => json!(-(seed as f64) / 8.0),
        4 => json!(format!(
            "seed {seed}: quote \" backslash \\ slash / newline \n tab \t unicode é 世界"
        )),
        5 => json!(""),
        6 => json!("\u{0000}\u{001f}\u{007f}"),
        _ => json!(u64::MAX),
    };
    if depth == 0 {
        return leaf;
    }
    match seed % 3 {
        0 => Value::Array(
            (0..=(seed % 4))
                .map(|index| generated_value(seed * 17 + index + 1, depth - 1))
                .collect(),
        ),
        1 => {
            let mut object = Map::new();
            object.insert("nested".into(), generated_value(seed * 31 + 1, depth - 1));
            object.insert(
                format!("key {seed}"),
                generated_value(seed * 31 + 2, depth - 1),
            );
            Value::Object(object)
        }
        _ => leaf,
    }
}

#[test]
fn sse_frames_round_trip_and_render_into_equals_render() {
    let mut frames = Vec::new();
    for seed in 0..24u64 {
        frames.push(SseFrame::data(generated_value(seed, 2)));
        frames.push(SseFrame::named(
            "content_block_delta",
            generated_value(seed + 100, 2),
        ));
    }
    frames.push(SseFrame::done());
    for frame in &frames {
        let rendered = frame.render();
        let mut bytes = b"prefix".to_vec();
        frame.render_into(&mut bytes);
        assert_eq!(&bytes[..6], b"prefix", "render_into appends");
        assert_eq!(
            &bytes[6..],
            rendered.as_bytes(),
            "render_into equals render"
        );
        if frame.done {
            assert_eq!(rendered, "data: [DONE]\n\n");
            assert_eq!(rendered.matches("[DONE]").count(), 1);
            assert!(matches!(parse_rendered_frame(&rendered), ParsedFrame::Done));
            continue;
        }
        match parse_rendered_frame(&rendered) {
            ParsedFrame::Event { event, data } => {
                assert_eq!(event, frame.event);
                assert_eq!(data, frame.data);
            }
            ParsedFrame::Done => panic!("only the done frame is a sentinel: {rendered:?}"),
        }
        let newlines = rendered.matches('\n').count();
        let expected: usize = if frame.event.is_some() { 3 } else { 2 };
        assert_eq!(newlines, expected, "{rendered:?}");
    }

    // The sentinel wins over any other field a caller leaves set.
    let mut done = SseFrame::done();
    done.event = Some("ignored".into());
    done.data = json!({"ignored": true});
    assert_eq!(done.render(), "data: [DONE]\n\n");
}

// ---------------------------------------------------------------------------
// /v1/completions parsing
// ---------------------------------------------------------------------------

/// `{"prompt": <value>}` with a deliberately chosen prompt shape.
fn prompt_body(prompt: Value) -> Value {
    json!({"prompt": prompt})
}

/// `{"prompt": "x"}` plus the given object fields.
fn with_prompt(extra: Value) -> Value {
    let mut object = Map::new();
    object.insert("prompt".into(), json!("x"));
    if let Value::Object(extra) = extra {
        object.extend(extra);
    }
    Value::Object(object)
}

fn assert_refused(body: Value, message: &str) {
    let error = parse_completions(&body).expect_err("the request must be refused");
    assert_eq!(error.status, 400, "{body}: {error}");
    assert_eq!(error.message, message, "{body}");
}

fn fixture_ids(items: &[Value]) -> Vec<u32> {
    items
        .iter()
        .map(|item| item.as_u64().expect("a fixture token is an integer") as u32)
        .collect()
}

/// The prompt value a fixture carries, as the parsed representation. Deriving
/// it from the fixture (rather than restating it) is what proves the parse is
/// lossless for every shape the corpus contains.
fn expected_prompts(prompt: &Value) -> Vec<CompletionPrompt> {
    match prompt {
        Value::String(text) => vec![CompletionPrompt::Text(text.clone())],
        Value::Array(items) if items.first().is_some_and(Value::is_number) => {
            vec![CompletionPrompt::Tokens(fixture_ids(items))]
        }
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::String(text) => CompletionPrompt::Text(text.clone()),
                Value::Array(ids) => CompletionPrompt::Tokens(fixture_ids(ids)),
                other => panic!("unexpected prompt item {other}"),
            })
            .collect(),
        other => panic!("unexpected prompt {other}"),
    }
}

fn completion_request_fixtures() -> Vec<std::path::PathBuf> {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/api-compat/requests");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&directory)
        .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("completions") && name.ends_with(".json"))
        })
        .collect();
    files.sort();
    for expected in [
        "completions.echo-zero-n2.json",
        "completions.multi.json",
        "completions.multi.stream.json",
        "completions.stream.json",
        "completions.text.json",
    ] {
        assert!(
            files.iter().any(|path| path.ends_with(expected)),
            "{expected} is missing from {files:?}"
        );
    }
    files
}

#[test]
fn completions_fixtures_parse_without_losing_the_prompt() {
    for path in completion_request_fixtures() {
        let name = path.display().to_string();
        let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        let body: Value =
            serde_json::from_str(&text).unwrap_or_else(|error| panic!("{name}: {error}"));
        let request = parse_completions(&body).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            request.prompts,
            expected_prompts(&body["prompt"]),
            "{name}: the prompt is represented without loss"
        );
        assert_eq!(
            request.n,
            body.get("n").and_then(Value::as_u64).unwrap_or(1) as usize,
            "{name}: n"
        );
        assert_eq!(
            request.max_tokens,
            body.get("max_tokens").and_then(Value::as_u64),
            "{name}: max_tokens"
        );
        assert_eq!(
            request.stream,
            body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            "{name}: stream"
        );
        assert_eq!(
            request.echo,
            body.get("echo").and_then(Value::as_bool).unwrap_or(false),
            "{name}: echo"
        );
        let include_usage = body
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        assert_eq!(
            request.include_usage, include_usage,
            "{name}: include_usage"
        );
        assert!(!request.continuous_usage_stats, "{name}");
        assert!(!request.return_tokens_as_token_ids, "{name}");
        assert!(!request.ignore_eos, "{name}");
        assert_eq!(request.min_tokens, 0, "{name}");
        assert!(request.stop.is_empty(), "{name}");
        assert_eq!(request.logprobs, None, "{name}");
        assert_eq!(request.prompt_logprobs, None, "{name}");
        assert!(!request.prompt_logprobs_present, "{name}");
        assert!(request.logprob_token_ids.is_empty(), "{name}");
        assert!(request.forced_tokens.is_empty(), "{name}");
    }
}

#[test]
fn completions_accepts_the_retained_and_neutral_controls() {
    let request = parse_completions(&json!({"prompt": "x"})).expect("a text prompt");
    assert_eq!(request.prompts, vec![CompletionPrompt::Text("x".into())]);
    let request = parse_completions(&json!({"prompt": ""})).expect("an empty text prompt");
    assert_eq!(request.prompts, vec![CompletionPrompt::Text(String::new())]);
    let request = parse_completions(&json!({"prompt": ["a", "b"]})).expect("a text batch");
    assert_eq!(
        request.prompts,
        vec![
            CompletionPrompt::Text("a".into()),
            CompletionPrompt::Text("b".into())
        ]
    );
    let request = parse_completions(&json!({"prompt": [1, 2]})).expect("token ids");
    assert_eq!(request.prompts, vec![CompletionPrompt::Tokens(vec![1, 2])]);
    let request = parse_completions(&json!({"prompt": [[1, 2], [3]]})).expect("a token batch");
    assert_eq!(
        request.prompts,
        vec![
            CompletionPrompt::Tokens(vec![1, 2]),
            CompletionPrompt::Tokens(vec![3])
        ]
    );

    // `false` is the neutral integer-control spelling; zero and 20 are the
    // inclusive bounds of the legacy integer form.
    assert_eq!(
        parse_completions(&json!({"prompt": "x", "logprobs": false}))
            .unwrap()
            .logprobs,
        None
    );
    assert_eq!(
        parse_completions(&json!({"prompt": "x", "logprobs": 0}))
            .unwrap()
            .logprobs,
        Some(0)
    );
    assert_eq!(
        parse_completions(&json!({"prompt": "x", "logprobs": 20}))
            .unwrap()
            .logprobs,
        Some(20)
    );

    // Echo derives prompt logprobs from the generation count; an explicit
    // value wins, and an explicit `false` stays present for validation.
    let derived = parse_completions(&json!({"prompt": "x", "echo": true, "logprobs": 3}))
        .expect("echo derives prompt logprobs");
    assert_eq!(derived.prompt_logprobs, Some(3));
    assert!(!derived.prompt_logprobs_present);
    let explicit = parse_completions(&json!({
        "prompt": "x",
        "echo": true,
        "logprobs": 3,
        "prompt_logprobs": 2,
    }))
    .expect("an explicit prompt_logprobs wins");
    assert_eq!(explicit.prompt_logprobs, Some(2));
    assert!(explicit.prompt_logprobs_present);
    let neutral = parse_completions(&json!({
        "prompt": "x",
        "echo": true,
        "prompt_logprobs": false,
    }))
    .expect("an explicit false is neutral");
    assert_eq!(neutral.prompt_logprobs, None);
    assert!(neutral.prompt_logprobs_present);
    let streamed_echo = parse_completions(&json!({
        "prompt": "x",
        "stream": true,
        "echo": true,
        "logprobs": 3,
        "prompt_logprobs": 2,
    }))
    .expect("an echo request with generation logprobs may stream");
    assert_eq!(streamed_echo.prompt_logprobs, Some(2));

    let retained = parse_completions(&json!({
        "prompt": "x",
        "n": 2,
        "best_of": 2,
        "stream": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true,
        },
        "echo": true,
        "stop": ["\n", "END"],
        "ignore_eos": true,
        "min_tokens": 3,
        "logprobs": 0,
        "logprob_token_ids": [5, 5, 7],
        "return_tokens_as_token_ids": true,
        "forced_tokens": [7, 7, 8],
    }))
    .expect("retained controls parse");
    assert_eq!(retained.n, 2);
    assert!(retained.stream);
    assert!(retained.include_usage);
    assert!(retained.continuous_usage_stats);
    assert!(retained.echo);
    assert_eq!(retained.stop, vec!["\n".to_string(), "END".to_string()]);
    assert!(retained.ignore_eos);
    assert_eq!(retained.min_tokens, 3);
    assert_eq!(retained.logprobs, Some(0));
    assert_eq!(retained.logprob_token_ids, vec![5, 7]);
    assert!(retained.return_tokens_as_token_ids);
    assert_eq!(retained.forced_tokens, vec![7, 7, 8]);

    // `continuous_usage_stats` is inert without `include_usage`.
    let inert = parse_completions(&json!({
        "prompt": "x",
        "stream_options": {"continuous_usage_stats": true},
    }))
    .expect("a lone continuous flag is neutral");
    assert!(!inert.include_usage);
    assert!(!inert.continuous_usage_stats);

    // Every bound's inclusive edge is accepted.
    let ids: Vec<u64> = (0..128).collect();
    let at_cap = parse_completions(&json!({
        "prompt": "x",
        "logprobs": 0,
        "logprob_token_ids": ids,
    }))
    .expect("128 requested ids");
    assert_eq!(at_cap.logprob_token_ids.len(), 128);
    let forced: Vec<u64> = (0..256).collect();
    let forced_cap = parse_completions(&json!({"prompt": "x", "forced_tokens": forced}))
        .expect("256 forced ids");
    assert_eq!(forced_cap.forced_tokens.len(), 256);
    assert_eq!(
        parse_completions(&json!({"prompt": "x", "max_tokens": 0}))
            .unwrap()
            .max_tokens,
        Some(0)
    );
    assert_eq!(
        parse_completions(&json!({"prompt": "x", "max_tokens": 2_147_483_647u64}))
            .unwrap()
            .max_tokens,
        Some(2_147_483_647)
    );

    // Null and the neutral `false` spellings do not become refusals.
    let neutral = parse_completions(&json!({
        "prompt": "x",
        "n": null,
        "best_of": null,
        "max_tokens": null,
        "stop": null,
        "logprobs": null,
        "prompt_logprobs": null,
        "logprob_token_ids": null,
        "forced_tokens": null,
        "stream_options": null,
        "suffix": false,
        "tools": null,
        "logit_bias": null,
        "context_management": null,
    }))
    .expect("null and false are neutral");
    assert_eq!(neutral.n, 1);
    assert_eq!(neutral.max_tokens, None);
    assert_eq!(neutral.logprobs, None);
    assert_eq!(neutral.prompt_logprobs, None);
    assert!(!neutral.prompt_logprobs_present);
    assert!(neutral.logprob_token_ids.is_empty());
    assert!(neutral.forced_tokens.is_empty());
    assert!(neutral.stop.is_empty());
}

#[test]
fn completions_malformed_bodies_name_the_exact_refusal() {
    assert_refused(json!("x"), "request must be a JSON object");

    assert_refused(
        prompt_body(json!(null)),
        "prompt must be text or a nonempty prompt/token array",
    );
    assert_refused(
        prompt_body(json!([])),
        "prompt must be text or a nonempty prompt/token array",
    );
    assert_refused(prompt_body(json!([[]])), "token prompts cannot be empty");
    assert_refused(prompt_body(json!([-1])), "prompt token IDs must be uint32");
    assert_refused(
        prompt_body(json!([1, -1])),
        "prompt token IDs must be uint32",
    );
    assert_refused(prompt_body(json!([1.5])), "prompt token IDs must be uint32");
    assert_refused(
        prompt_body(json!([4_294_967_296u64])),
        "prompt token IDs must be uint32",
    );
    assert_refused(
        prompt_body(json!([true])),
        "prompt batch must contain either only strings or only token arrays",
    );
    assert_refused(
        prompt_body(json!(["x", [1]])),
        "prompt batch must contain either only strings or only token arrays",
    );
    assert_refused(
        prompt_body(json!([[1], ["x"]])),
        "prompt batch must contain only text or token arrays",
    );
    assert_refused(
        prompt_body(json!([[1], []])),
        "token prompts cannot be empty",
    );
    assert_refused(
        prompt_body(json!([[1], [1.5]])),
        "prompt batch must contain only text or token arrays",
    );

    assert_refused(with_prompt(json!({"n": 0})), "n must be positive");
    assert_refused(with_prompt(json!({"n": -1})), "n must be positive");
    assert_refused(with_prompt(json!({"n": 1.5})), "n must be positive");
    assert_refused(with_prompt(json!({"n": true})), "n must be positive");
    assert_refused(
        with_prompt(json!({"best_of": 2})),
        "best_of must equal n; ranked sampling is not supported",
    );
    assert_refused(
        with_prompt(json!({"best_of": 1.5})),
        "best_of must equal n; ranked sampling is not supported",
    );
    assert_refused(
        with_prompt(json!({"n": 2, "best_of": 3})),
        "best_of must equal n; ranked sampling is not supported",
    );

    assert_refused(
        with_prompt(json!({"max_tokens": "8"})),
        "output limit must be a nonnegative integer",
    );
    assert_refused(
        with_prompt(json!({"max_tokens": -1})),
        "output limit must be a nonnegative integer",
    );
    assert_refused(
        with_prompt(json!({"max_tokens": 1.5})),
        "output limit must be a nonnegative integer",
    );
    assert_refused(
        with_prompt(json!({"max_tokens": 2_147_483_648u64})),
        "output limit must be between 1 and 2147483647 tokens",
    );

    assert_refused(
        with_prompt(json!({"stream": "yes"})),
        "stream must be boolean",
    );
    assert_refused(with_prompt(json!({"echo": 1})), "echo must be boolean");
    assert_refused(
        with_prompt(json!({"ignore_eos": "true"})),
        "ignore_eos must be boolean",
    );
    assert_refused(
        with_prompt(json!({"min_tokens": -1})),
        "min_tokens must be a non-negative integer",
    );
    assert_refused(
        with_prompt(json!({"min_tokens": 1.5})),
        "min_tokens must be a non-negative integer",
    );
    assert_refused(
        with_prompt(json!({"stop": 3})),
        "stops must be a string or an array of strings",
    );
    assert_refused(
        with_prompt(json!({"stop": ["a", 1]})),
        "stop strings must be strings",
    );

    assert_refused(
        with_prompt(json!({"stream_options": false})),
        "stream_options must be an object or null",
    );
    assert_refused(
        with_prompt(json!({"stream_options": {"include_usage": "true"}})),
        "stream_options.include_usage must be boolean",
    );
    assert_refused(
        with_prompt(json!({"stream_options": {"continuous_usage_stats": 1}})),
        "stream_options.continuous_usage_stats must be boolean",
    );
    assert_refused(
        with_prompt(json!({"stream_options": {"aaa": true}})),
        "stream_options.aaa is not supported: only include_usage and continuous_usage_stats are read",
    );

    assert_refused(
        with_prompt(json!({"logprobs": 21})),
        "logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"logprobs": true})),
        "logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"logprobs": -1})),
        "logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"logprobs": 1.5})),
        "logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"top_logprobs": 2})),
        "completions use integer logprobs",
    );

    assert_refused(
        with_prompt(json!({"logprob_token_ids": "1"})),
        "logprob_token_ids must be an array of integers",
    );
    assert_refused(
        with_prompt(json!({"logprobs": 0, "logprob_token_ids": [1, "2"]})),
        "logprob_token_ids must contain nonnegative int32 integers",
    );
    assert_refused(
        with_prompt(json!({"logprobs": 0, "logprob_token_ids": [-1]})),
        "logprob_token_ids must contain nonnegative int32 integers",
    );
    assert_refused(
        with_prompt(json!({"logprobs": 0, "logprob_token_ids": [2_147_483_648u64]})),
        "logprob_token_ids must contain nonnegative int32 integers",
    );
    let too_many: Vec<u64> = (0..129).collect();
    assert_refused(
        with_prompt(json!({"logprobs": 0, "logprob_token_ids": too_many})),
        "logprob_token_ids accepts at most 128 elements",
    );
    assert_refused(
        with_prompt(json!({"logprob_token_ids": [1]})),
        "logprob_token_ids requires generation logprobs to be enabled",
    );

    assert_refused(
        with_prompt(json!({"forced_tokens": "1"})),
        "forced_tokens must be an array of integers",
    );
    assert_refused(
        with_prompt(json!({"forced_tokens": []})),
        "forced_tokens accepts 1 through 256 elements",
    );
    let too_many_forced: Vec<u64> = (0..257).collect();
    assert_refused(
        with_prompt(json!({"forced_tokens": too_many_forced})),
        "forced_tokens accepts 1 through 256 elements",
    );
    assert_refused(
        with_prompt(json!({"forced_tokens": [-1]})),
        "forced_tokens must contain nonnegative int32 integers",
    );
    assert_refused(
        with_prompt(json!({"forced_tokens": [2_147_483_648u64]})),
        "forced_tokens must contain nonnegative int32 integers",
    );
    assert_refused(
        with_prompt(json!({"forced_tokens": [1.5]})),
        "forced_tokens must contain nonnegative int32 integers",
    );

    assert_refused(
        with_prompt(json!({"stream": true, "prompt_logprobs": 2})),
        "prompt_logprobs are not available when stream=true; use echo with logprobs",
    );
    assert_refused(
        with_prompt(json!({
            "stream": true,
            "logprobs": 3,
            "prompt_logprobs": 2,
        })),
        "prompt_logprobs are not available when stream=true; use echo with logprobs",
    );
    assert_refused(
        with_prompt(json!({"prompt_logprobs": 21})),
        "prompt_logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"prompt_logprobs": true})),
        "prompt_logprobs must be an integer from 0 through 20",
    );
    assert_refused(
        with_prompt(json!({"prompt_logprobs": "2"})),
        "prompt_logprobs must be an integer from 0 through 20",
    );

    assert_refused(
        with_prompt(json!({"logit_bias": {}})),
        "logit_bias is not supported",
    );
    assert_refused(
        with_prompt(json!({"guided_json": {}})),
        "guided_json is not supported",
    );
    assert_refused(
        with_prompt(json!({"suffix": "tail"})),
        "suffix is not supported",
    );
    assert_refused(with_prompt(json!({"tools": []})), "tools is not supported");
    assert_refused(
        with_prompt(json!({"tool_choice": "auto"})),
        "tool_choice is not supported",
    );
    assert_refused(with_prompt(json!({"audio": {}})), "audio is not supported");
    assert_refused(
        with_prompt(json!({"mcp_servers": []})),
        "mcp_servers is not supported",
    );
    assert_refused(
        with_prompt(json!({"container": {}})),
        "container is not supported",
    );
    assert_refused(
        with_prompt(json!({"prediction": {}})),
        "prediction is not supported",
    );
    assert_refused(
        with_prompt(json!({"max_tool_calls": 1})),
        "max_tool_calls is not supported",
    );
    for context_management in [json!({"edits": []}), json!(false)] {
        assert_refused(
            with_prompt(json!({"context_management": context_management})),
            "context_management supports only preserving all thinking; server-side context edits are not supported",
        );
    }
}
