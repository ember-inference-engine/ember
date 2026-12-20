//! The `publication` routes tests; split out of `publication.rs` unchanged.
use super::*;

#[test]
fn production_handle_request_empty_stop_is_a_named_400() {
    // `helios/src/server/stops.rs:63-72`: an empty stop string is not a
    // stop; the official request is 400, not an immediate cut at byte 0.
    let (tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    for stop in [
        serde_json::json!(""),
        serde_json::json!(["", "STOP"]),
        serde_json::json!(["STOP", ""]),
    ] {
        let mut serving = replay_serving(false, &tokens, true);
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": stop.clone(),
                "max_tokens": 8
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{stop:?}: {reply}");
        assert!(
            reply.contains("stop allows at most four nonempty strings"),
            "{stop:?}: {reply}"
        );
    }
    let _ = tokenizer;
}

#[test]
fn production_handle_request_more_than_four_or_oversized_stops_is_a_400() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    for stop in [
        serde_json::json!(["a", "b", "c", "d", "e"]),
        serde_json::json!(["a".repeat(4097)]),
    ] {
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": stop,
                "max_tokens": 8
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
        assert!(
            reply.contains("stop allows at most four nonempty strings"),
            "{reply}"
        );
    }
}

pub(crate) fn response_headers(reply: &str) -> &str {
    reply.split_once("\r\n\r\n").expect("headers").0
}

/// Whether a response carries any CORS grant at all. The tests assert the
/// header's absence, not only a status, because a browser refuses on the
/// missing header even when the server answered.
pub(crate) fn has_cors_grant(reply: &str) -> bool {
    response_headers(reply).lines().any(|line| {
        line.to_ascii_lowercase()
            .starts_with("access-control-allow-")
    })
}

#[test]
fn gzip_and_other_official_request_encodings_reach_the_route() {
    // Expected statuses and messages: `helios/src/server/http.rs:70-107`.
    // The body is decoded before JSON parsing, so a valid gzip chat body is
    // the same request as its identity spelling.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let encoded = serde_json::to_vec(&body).expect("json");
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    use std::io::Write;
    gzip.write_all(&encoded).expect("gzip");
    let gzip = gzip.finish().expect("gzip finish");
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        gzip,
        "Content-Encoding: gzip\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("chat.completion"), "{reply}");

    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        encoded.clone(),
        "Content-Encoding: snappy\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 415"), "{reply}");
    assert!(reply.contains("unsupported Content-Encoding"), "{reply}");

    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        b"not gzip".to_vec(),
        "Content-Encoding: gzip\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    assert!(reply.contains("invalid compressed request"), "{reply}");
}

#[test]
fn chunked_gzip_request_is_decoded_by_the_front_and_the_route() {
    // The two layers compose: the front hands dispatch the decoded chunk
    // bytes and the header block; the handler then applies
    // `Content-Encoding: gzip`. Both sides cite the official transport
    // (`helios/src/server/http.rs:70-107,155-163`).
    use super::front::{Progress, RequestReader};
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let encoded = serde_json::to_vec(&body).expect("json");
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    use std::io::Write;
    gzip.write_all(&encoded).expect("gzip");
    let gzip = gzip.finish().expect("gzip finish");
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                        Transfer-Encoding: chunked\r\nContent-Encoding: gzip\r\n\r\n"
        .to_vec();
    raw.extend_from_slice(format!("{:x}\r\n", gzip.len()).as_bytes());
    raw.extend_from_slice(&gzip);
    raw.extend_from_slice(b"\r\n0\r\n\r\n");
    let mut reader = RequestReader::new();
    let Progress::Complete(Some((method, path, body, headers))) =
        reader.feed(&raw).expect("chunked gzip request")
    else {
        panic!("the request must complete in one read");
    };
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_raw(&mut serving, &method, &path, body, &headers);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("chat.completion"), "{reply}");
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{reply}"
    );
}

#[test]
fn the_removed_chat_page_is_a_404() {
    // Ember is the API server: the page that used to answer `/index.html`
    // and `/favicon.ico` under `--webui` is gone with the flag, so these
    // paths are not routes at all (no invented 405 `Allow`).
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for path in ["/", "/index.html", "/favicon.ico"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 404"), "{path}: {reply}");
    }
    // With a bearer configured the bearer check answers first: the page's
    // exemption went with the page, so these are unauthorised like any
    // other path, and a browser without the key gets the typed body rather
    // than a route it could read.
    serving.api_keys = Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("s3cr3t")));
    for path in ["/", "/index.html", "/favicon.ico"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 401"), "{path}: {reply}");
    }
}

#[test]
fn cors_is_opt_in_and_preflights_only_listed_origins() {
    // Default off: an agent client sends no `Origin`, and an OPTIONS
    // request is not a route. Configuring an origin answers the browser
    // preflight for the headers chat-demo sends; an unlisted origin is
    // refused without a grant.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    let preflight = "Origin: http://ui.example\r\n\
                         Access-Control-Request-Method: POST\r\n\
                         Access-Control-Request-Headers: x-api-key,content-type,anthropic-beta\r\n";
    let off = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        preflight,
    );
    assert!(off.starts_with("HTTP/1.1 405"), "{off}");
    assert!(!has_cors_grant(&off), "{off}");

    serving.cors_origins = vec!["http://ui.example".to_string()];
    let allowed = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        preflight,
    );
    assert!(allowed.starts_with("HTTP/1.1 204"), "{allowed}");
    assert!(
            response_headers(&allowed)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{allowed}"
        );
    let allow_headers = response_headers(&allowed).to_ascii_lowercase();
    for header in [
        "x-api-key",
        "content-type",
        "accept",
        "anthropic-version",
        "anthropic-beta",
        "authorization",
    ] {
        assert!(allow_headers.contains(header), "{header}: {allowed}");
    }
    assert!(
        response_headers(&allowed)
            .to_ascii_lowercase()
            .contains("access-control-allow-methods: get, head, post, delete, options"),
        "{allowed}"
    );

    let refused = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        "Origin: http://other.example\r\n",
    );
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    assert!(!has_cors_grant(&refused), "{refused}");
    // docs/35: the refusal is the shared error envelope, not a bare status.
    let body = json_body(&refused);
    assert_eq!(body["error"]["code"], "cors_origin_refused", "{refused}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{refused}");
    assert_eq!(body["error"]["param"], serde_json::Value::Null, "{refused}");
}

#[test]
fn a_messages_stream_carries_cors_only_when_configured() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let body = serde_json::json!({
        "model": "m",
        "max_tokens": 4,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let headers = "Origin: http://ui.example\r\nanthropic-version: 2023-06-01\r\n";
    let off = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        headers,
    );
    assert!(off.starts_with("HTTP/1.1 200"), "{off}");
    assert!(
        off.to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{off}"
    );
    assert!(!has_cors_grant(&off), "{off}");

    serving.cors_origins = vec!["http://ui.example".to_string()];
    let on = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        headers,
    );
    assert!(on.starts_with("HTTP/1.1 200"), "{on}");
    assert!(
            response_headers(&on)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{on}"
        );
    assert!(
        response_headers(&on)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{on}"
    );
}

/// Drive one `/v1/chat/completions` lane through the real batch seam.
///
/// `handle_batch_inner` builds the lane's `NetConn` from the row, so this
/// is the shape a `--world` boot always takes and a contract boot takes for
/// any wave of two or more jobs. Returns the client's whole response.
pub(crate) fn batch_chat_reply(
    tokens: &[u32],
    body: serde_json::Value,
    headers: &str,
    configure: impl FnOnce(&mut Serving),
) -> String {
    use std::sync::mpsc;

    let (server, client) = pair();
    let mut serving = replay_serving(false, tokens, false);
    serving.scripted_decode = true;
    configure(&mut serving);
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body: serde_json::to_vec(&body).expect("a chat body"),
                headers: headers.to_string(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    read_reply(client)
}

/// The grant is a property of the request, and the batch seam answers on a
/// connection of its own: a listed `Origin` must reach the lane's JSON reply
/// and its typed refusal, not only the single path's. Before this, every
/// batched `/v1/chat/completions` answer — the only batchable route — was
/// written with no `Access-Control-Allow-Origin`, which a browser reports
/// as a network error.
#[test]
fn a_batch_lane_reply_carries_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().expect("a char")])
        .collect();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    });
    let listed = "Origin: http://ui.example\r\n";
    let reply = batch_chat_reply(&tokens, body.clone(), listed, |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        response_headers(&reply).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{reply}"
    );
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{reply}"
    );

    // An unlisted origin and an absent one write no grant at all.
    for headers in ["Origin: http://other.example\r\n", ""] {
        let reply = batch_chat_reply(&tokens, body.clone(), headers, |serving| {
            serving.cors_origins = vec!["http://ui.example".to_string()];
        });
        assert!(reply.starts_with("HTTP/1.1 200"), "{headers}: {reply}");
        assert!(!has_cors_grant(&reply), "{headers}: {reply}");
    }

    // Batch admission refuses before the wave; that typed `401` is written
    // on the same connection and must be readable by the browser.
    let refused = batch_chat_reply(&tokens, body, "Origin: http://ui.example\r\n", |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
        serving.api_keys = Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("s3cr3t")));
    });
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
    assert!(
        response_headers(&refused).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{refused}"
    );
}

/// A streamed batch lane writes its SSE header through the lane sink, one
/// step after the connection the seam built: the grant must be on that
/// connection too, or a browser's `fetch` of the only batchable route fails
/// before the first event.
#[test]
fn a_batch_lane_stream_carries_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().expect("a char")])
        .collect();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": true,
    });
    let reply = batch_chat_reply(&tokens, body, "Origin: http://ui.example\r\n", |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{reply}"
    );
    assert!(
        response_headers(&reply).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{reply}"
    );
}

#[test]
fn a_wrong_method_on_a_post_route_is_405_with_allow() {
    // Axum's router answers 405 before the handler
    // (`helios/src/server.rs:417-423`); its body is empty and `Allow` names
    // the one method the route defines.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for (method, path, allow) in [
        ("GET", "/v1/chat/completions", "POST"),
        ("PUT", "/v1/messages", "POST"),
        ("DELETE", "/v1/completions", "POST"),
    ] {
        let reply = run_handle_request_raw(&mut serving, method, path, Vec::new(), "");
        assert!(
            reply.starts_with("HTTP/1.1 405"),
            "{method} {path}: {reply}"
        );
        assert!(
            response_headers(&reply)
                .lines()
                .any(|line| line.eq_ignore_ascii_case(&format!("Allow: {allow}"))),
            "{method} {path}: {reply}"
        );
        let (_, body) = reply.split_once("\r\n\r\n").expect("headers");
        assert!(body.is_empty(), "{method} {path}: {reply}");
    }
}

#[test]
fn get_on_an_ollama_generation_route_is_405_with_post_allow() {
    // `/api/chat` and `/api/generate` are POST handlers in this dispatch;
    // a known path with the wrong method is the router's empty 405 before
    // any handler (`helios/src/server.rs:417-425`), never the structured
    // 404 a missing route gets.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for path in ["/api/chat", "/api/generate"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 405"), "{path}: {reply}");
        assert!(
            response_headers(&reply)
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Allow: POST")),
            "{path}: {reply}"
        );
        let (_, body) = reply.split_once("\r\n\r\n").expect("headers");
        assert!(body.is_empty(), "{path}: {reply}");
    }
}

#[test]
fn head_borrows_the_get_headers_and_writes_no_body() {
    if !super::run_isolated_test() {
        return;
    }
    // `write_http_with_id` already suppressed a JSON body on `HEAD`; the
    // Prometheus text arm wrote status+body straight to the socket. It must
    // keep the GET header block (including `Content-Length`) and write no
    // body bytes.
    //
    // `/metrics` renders the live process-wide counters, so a sibling test
    // moving one between this GET and HEAD would legitimately change the
    // document. This test runs alone in its own child process: with no other
    // test between the two requests, the routed pair must agree exactly on
    // the headers and on the declared document length.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    let content_length = |reply: &str| -> usize {
        response_headers(reply)
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .expect("a Content-Length header")
    };
    let without_content_length = |reply: &str| -> Vec<String> {
        response_headers(reply)
            .lines()
            .filter(|line| !line.to_ascii_lowercase().starts_with("content-length:"))
            .map(str::to_string)
            .collect()
    };
    let path = "/metrics";
    // A non-JSON `Accept` keeps `/metrics` on the Prometheus text arm; the
    // same header is sent to `HEAD` so both requests select it.
    let accept = "Accept: text/plain\r\n";
    let get = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), accept);
    let head = run_handle_request_raw(&mut serving, "HEAD", path, Vec::new(), accept);
    assert!(get.starts_with("HTTP/1.1 200"), "{path}: {get}");
    assert!(head.starts_with("HTTP/1.1 200"), "{path}: {head}");
    assert!(
        response_headers(&get).contains("Content-Type: text/plain; version=0.0.4"),
        "{path}: not the Prometheus text document: {get}"
    );
    assert_eq!(
        without_content_length(&get),
        without_content_length(&head),
        "{path}: HEAD must keep the GET headers"
    );
    let (_, get_body) = get.split_once("\r\n\r\n").expect("headers");
    assert!(!get_body.is_empty(), "{path}: the GET document is empty");
    assert_eq!(
        content_length(&get),
        get_body.len(),
        "{path}: GET's Content-Length is the exact body byte length"
    );
    assert_eq!(
        content_length(&head),
        content_length(&get),
        "{path}: HEAD must declare the GET document's length"
    );
    assert_eq!(
        content_length(&head),
        get_body.len(),
        "{path}: HEAD must declare the GET body's length"
    );
    let (_, head_body) = head.split_once("\r\n\r\n").expect("headers");
    assert!(
        head_body.is_empty(),
        "{path}: HEAD must not write a body: {head}"
    );
}

#[test]
fn a_negative_seed_is_a_400_naming_the_nonnegative_integer_rule() {
    // `helios/src/server/request.rs:483,553-565` requires a nonnegative
    // integer; `chat_input` reads the seed with `as_u64()`, so without
    // this gate a negative seed would answer 200 as if it were unseeded.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for seed in [serde_json::json!(-1), serde_json::json!(i64::MIN)] {
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "seed": seed,
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "seed {seed}: {reply}");
        let message = response_body(&reply);
        let message = message["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("seed") && message.contains("non-negative integer"),
            "seed {seed}: {message}"
        );
    }
    // Zero is a valid seed and stays accepted.
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "seed": 0,
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
}

#[test]
fn mis_typed_new_controls_are_a_400_on_chat() {
    // #402 accepts `return_token_ids`, `functions` and `function_call`, but
    // the acceptance is typed: a wrong JSON type must not look like an
    // honored control.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for (name, bad) in [
        ("return_token_ids", serde_json::json!("yes")),
        ("functions", serde_json::json!({})),
        ("function_call", serde_json::json!(3)),
    ] {
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        });
        body[name] = bad.clone();
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 400"), "{name}: {reply}");
        let body = response_body(&reply);
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(name) && message.contains("must be"),
            "{name}: {message}"
        );
    }
}

#[test]
fn a_seed_difference_does_not_split_a_cohort_or_refuse_a_wave() {
    // The official runtime seeds per slot
    // (`helios/src/server/request.rs:314-315`); Ember stages each lane's
    // resolved seed through its own `SamplingSeed` input rather than the
    // shared six-float block, so two lanes whose only difference is the
    // seed are one cohort. A difference in the shared block still refuses
    // the wave.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h']];
    let serving = replay_serving(false, &tokens, true);
    let temperature = ember_core::stage::Sampling::default().temperature;
    let (conn_a, _client_a) = pair();
    let mut first = test_live(conn_a);
    first.sampling = ember_core::stage::Sampling {
        seed: 7,
        ..ember_core::stage::Sampling::default()
    };
    let (conn_b, _client_b) = pair();
    let mut other_seed = test_live(conn_b);
    other_seed.sampling = ember_core::stage::Sampling {
        seed: 402,
        ..ember_core::stage::Sampling::default()
    };
    assert!(
        first.sampling.same_distribution(&other_seed.sampling),
        "the two lanes differ only on the per-lane seed input"
    );
    assert!(
        !matches!(
            serving.cohort_plan(&[first, other_seed]),
            Err(Refusal::SettingsDiffer)
        ),
        "a seed difference must not refuse the cohort"
    );
    let (conn_c, _client_c) = pair();
    let mut first = test_live(conn_c);
    first.sampling = ember_core::stage::Sampling {
        seed: 7,
        ..ember_core::stage::Sampling::default()
    };
    let (conn_d, _client_d) = pair();
    let mut other_temperature = test_live(conn_d);
    other_temperature.sampling = ember_core::stage::Sampling {
        seed: 7,
        temperature: temperature + 0.1,
        ..ember_core::stage::Sampling::default()
    };
    assert!(
        matches!(
            serving.cohort_plan(&[first, other_temperature]),
            Err(Refusal::SettingsDiffer)
        ),
        "a staged temperature difference must still refuse the cohort"
    );
}

#[test]
fn generation_responses_echo_or_generate_x_request_id() {
    // Official header: `helios/src/server/http.rs:39-43`; it is attached to
    // a buffered response and to the committed SSE response.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body.clone());
    let headers = response_headers(&reply);
    assert!(
        headers
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{reply}"
    );
    let echoed = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        serde_json::to_vec(&body).expect("json"),
        "X-Request-Id: corr-402\r\n",
    );
    assert!(
        response_headers(&echoed)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("x-request-id: corr-402")),
        "{echoed}"
    );
    let mut streamed = body;
    streamed["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(&mut serving, "/v1/chat/completions", streamed);
    assert!(
        response_headers(&streamed)
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{streamed}"
    );
}

#[test]
fn row_32_controls_are_accepted_and_seed_reaches_sampling() {
    let (tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "seed": 402,
        "store": true,
        "return_token_ids": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true
        }
    });
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the official controls admit");
    assert_eq!(input.sampling.seed, 402, "seed is carried");
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let reply_body = response_body(&reply);
    assert!(reply_body["prompt_token_ids"].is_array(), "{reply_body}");
    assert!(
        reply_body["choices"][0]["token_ids"].is_array(),
        "{reply_body}"
    );
    assert!(
        reply_body["reused_prompt_tokens"].is_number(),
        "{reply_body}"
    );
}

#[test]
fn token_stops_are_validated_and_cut_the_answer() {
    // `helios/src/server/stops.rs:14-33,63-77`: sixteen nonempty sequences
    // of at most 64 in-vocabulary ids; a string stop and a token stop are
    // mutually exclusive. The generated script is "hi STOP".
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    for (stops, expected_content) in [
        (serde_json::json!({"stop_token_ids": [ids[&'S']]}), "hi "),
        (
            serde_json::json!({"stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]}),
            "hi ",
        ),
    ] {
        let mut serving = replay_serving(false, &tokens, true);
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        });
        for (key, value) in stops.as_object().expect("stops object") {
            body[key.as_str()] = value.clone();
        }
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 200"), "{stops}: {reply}");
        let body = response_body(&reply);
        assert_eq!(
            body["choices"][0]["message"]["content"], expected_content,
            "{stops}: {body}"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop", "{stops}");
    }

    let too_many = serde_json::json!({
        "stop_token_sequences": vec![vec![ids[&'h']]; 17]
    });
    let empty = serde_json::json!({"stop_token_sequences": [[]]});
    let long = serde_json::json!({"stop_token_sequences": [vec![ids[&'h']; 65]]});
    let outside = serde_json::json!({"stop_token_ids": [u32::MAX]});
    let mixed = serde_json::json!({
        "stop": ["STOP"],
        "stop_token_ids": [ids[&'S']]
    });
    for stops in [too_many, empty, long, outside, mixed] {
        let mut serving = replay_serving(false, &tokens, true);
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        });
        for (key, value) in stops.as_object().expect("stops object") {
            body[key.as_str()] = value.clone();
        }
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 400"), "{stops}: {reply}");
        assert!(
            reply.contains("stop") || reply.contains("token stops"),
            "{stops}: {reply}"
        );
    }
}

#[test]
fn prompt_logprobs_without_a_scored_prefill_graph_is_the_official_400() {
    // `helios/src/server/protocol/decode.rs:692-704` admits the control on
    // chat/completions and `helios/src/server/request.rs:100-105` refuses it
    // when the package has no `ScoredPrefill` graph. That is the same
    // package-surface decision Ember reports; producing the table needs a
    // graph that writes `prompt_logprobs` (docs/87, row 13).
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "prompt_logprobs": 5
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("logprobs")),
        "{body}"
    );
}

#[test]
fn output_limits_above_i32_max_are_a_400_on_every_route() {
    // `helios/src/server/request.rs:438-452`: u32 narrowing then the
    // 1..=i32::MAX rule. Both 2^31 and 2^32 are outside it.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for limit in [i32::MAX as u64 + 1, u32::MAX as u64, u32::MAX as u64 + 1] {
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages"] {
            let body = match path {
                "/v1/chat/completions" => serde_json::json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": limit
                }),
                "/v1/completions" => serde_json::json!({
                    "prompt": "hi",
                    "max_tokens": limit
                }),
                _ => serde_json::json!({
                    "model": "replay",
                    "max_tokens": limit,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            };
            let reply = if path == "/v1/messages" {
                run_handle_request_raw(
                    &mut serving,
                    "POST",
                    path,
                    serde_json::to_vec(&body).expect("json"),
                    "anthropic-version: 2023-06-01\r\n",
                )
            } else {
                run_handle_request(&mut serving, path, body)
            };
            assert!(
                reply.starts_with("HTTP/1.1 400"),
                "{path} limit {limit}: {reply}"
            );
            assert!(
                reply.contains("output limit") || reply.contains("max_tokens"),
                "{path} limit {limit}: {reply}"
            );
        }
    }
}

#[test]
fn production_handle_request_cross_token_stop_matches_buffered_reply() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ", "no partial stop byte may reach the wire");
    assert!(!content.contains('S'), "{content}");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(frames
        .iter()
        .any(|frame| { frame["choices"][0]["finish_reason"].as_str() == Some("stop") }));
}

#[test]
fn streamed_token_stop_sequence_never_publishes_the_stop() {
    // The reviewer's reproducer: a four-token `stop_token_sequences` over a
    // scripted "hi STOP" ladder with `stream: true`. Before the hold-back
    // the cut shrank the buffer the SSE sink had already consumed and the
    // rank panicked at `IncrementalVisibleText::update`; even clamped, the
    // four stop tokens had already reached the socket.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ", "the stop prefix is never published");
    assert!(
        !content.contains('S') && !content.contains('T'),
        "{content}"
    );
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(frames
        .iter()
        .any(|frame| { frame["choices"][0]["finish_reason"].as_str() == Some("stop") }));
}

#[test]
fn streamed_token_stop_sequence_split_across_steps_is_held() {
    // The sequence starts at a token that is also ordinary content (`hi` +
    // space). Only the suffix that can still become the stop is withheld:
    // the space waits for `S`, `T`, the match at `T` drops the whole
    // sequence, and `O`/`P` are never sampled as content.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&' '], ids[&'S'], ids[&'T']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi");
    assert_eq!(finish.as_deref(), Some("stop"));
}

#[test]
fn streamed_token_stop_almost_match_releases_the_held_prefix() {
    // `S T` is a prefix of the stop, `X` proves it is not the stop: the
    // held tokens are released, so the stream and the buffered body carry
    // ordinary content and the lane ends on the budget.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "X"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, false);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi STX");
    assert_eq!(buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(content, "hi STX", "the unmatched hold is released");
    assert_eq!(finish.as_deref(), Some("length"));
}

#[test]
fn streamed_completions_token_stop_sequence_holds_back() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let stops = serde_json::json!({
        "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
    });
    let mut body = serde_json::json!({"prompt": "a", "max_tokens": 8});
    for (key, value) in stops.as_object().expect("stops") {
        body[key.as_str()] = value.clone();
    }
    let mut serving = replay_serving(false, &tokens, true);
    let buffered = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        body.clone(),
    ));
    assert_eq!(buffered["choices"][0]["text"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    body["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(&mut serving, "/v1/completions", body);
    let frames = sse_frames(&streamed);
    assert_eq!(sse_completion_text(&frames), "hi ");
    assert_eq!(sse_finish(&frames), Some("stop"));
}

#[test]
fn production_handle_request_releases_unmatched_stop_prefix_at_finalization() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, false);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi S");
    assert_eq!(buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(
        content, "hi S",
        "the final flush releases the unmatched prefix"
    );
    assert_eq!(finish.as_deref(), Some("length"));
}

/// Review B2: `/v1/completions` reclaims idle cached prefixes before its
/// full-window pool lease. The request needs three pages; an idle entry
/// holds two of the three pool pages, so without the eviction this is the
/// documented `503 kv_pool_exhausted` even though the entry is evictable.
#[test]
fn completions_admission_evicts_an_idle_prefix_before_kv_pool_503() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(4, &[], 1).pop().expect("one completion");
    let prompt = "a".repeat(30);
    let pool = PagePool::new(3);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    // An idle prefix owns two of the three pages.
    let hold = pool.lease(2).expect("the idle prefix's pages");
    let mut entry = cached(&[1, 2, 3], 0, 0, 3);
    entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
    entry.stored_pages = hold.len();
    entry.lease = Some(hold);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 1);

    // The request's BOS + 30-token prompt + 4 answer tokens is 3 pages at
    // 16 tokens/page, so the full-window lease cannot fit one free page.
    let reply = run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": prompt, "max_tokens": 4}),
    );
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    assert!(
        serving.cached.is_empty(),
        "the idle prefix was the admission victim"
    );
    assert_eq!(
        pool.free_pages(),
        3,
        "the finished request returns its lease"
    );

    // The control: a pinned entry is a live restore's source, never an idle
    // victim, so the same lease is the typed 503 even though the pages are
    // resident.
    let pinned_pool = PagePool::new(3);
    let mut control = replay_serving(false, &completion.tokens, completion.stopped);
    control.page_tokens = 16;
    control.kv_pool = Some(pinned_pool.clone());
    let hold = pinned_pool.lease(2).expect("the pinned prefix's pages");
    let mut pinned = cached(&[1, 2, 3], 0, 0, 3);
    pinned.pages = hold.pages().iter().map(|page| *page as i32).collect();
    pinned.stored_pages = hold.len();
    pinned.lease = Some(hold);
    pinned.in_use = true;
    control.cached.push_back(pinned);
    let reply = run_handle_request(
        &mut control,
        "/v1/completions",
        serde_json::json!({"prompt": "a".repeat(30), "max_tokens": 4}),
    );
    assert!(
        status_line(&reply).starts_with("HTTP/1.1 503"),
        "a pinned entry cannot be evicted: {reply:?}"
    );
    assert!(
        reply.contains("kv_pool_exhausted"),
        "the refusal is typed: {reply:?}"
    );
    assert_eq!(control.cached.len(), 1, "the pinned entry survived");
}

#[test]
fn production_handle_request_publishes_a_pending_page_completion() {
    use crate::contract_stage::pending_page_cpu::{completions, FIRST_TOKEN};
    // Nine tokens and a stop id on the tenth: the shape the DSV41 decode
    // produces once the pending page is no longer overwritten.
    let completion = completions(10, &[FIRST_TOKEN + 9], 1)
        .pop()
        .expect("one completion");
    assert!(completion.stopped);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": "a", "max_tokens": 10}),
    ));
    assert_eq!(body["choices"][0]["text"], "abcdefghi");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[test]
fn production_handle_request_reports_length_for_a_pending_page_budget() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(9, &[], 1).pop().expect("one completion");
    assert!(!completion.stopped);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": "a", "max_tokens": 9}),
    ));
    assert_eq!(body["choices"][0]["text"], "abcdefghi");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 9);
}

#[test]
fn dispatch_health_reports_the_self_test_starting_and_failed_refusals() {
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    let state = crate::serve::self_test::SelfTest::test_running();
    serving.self_test = Some(std::sync::Arc::clone(&state));

    let starting = run_handle_request_raw(&mut serving, "GET", "/health", Vec::new(), "");
    assert!(
        starting.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
        "{starting}"
    );
    assert!(
        starting.to_ascii_lowercase().contains("retry-after: 1\r\n"),
        "{starting}"
    );
    let body = response_body(&starting);
    assert_eq!(body["status"], "starting", "{body}");
    assert_eq!(body["self_test"]["state"], "running", "{body}");
    assert_eq!(body["error"]["code"], "self_test_running", "{body}");

    state.test_fail("short", "injected failure");
    let failed = run_handle_request_raw(&mut serving, "GET", "/health", Vec::new(), "");
    assert!(
        failed.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
        "{failed}"
    );
    assert!(
        !failed.to_ascii_lowercase().contains("retry-after:"),
        "{failed}"
    );
    let body = response_body(&failed);
    assert_eq!(body["status"], "failed", "{body}");
    assert_eq!(body["self_test"]["state"], "failed", "{body}");
    assert_eq!(body["error"]["code"], "self_test_failed", "{body}");
}
