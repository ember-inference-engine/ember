//! The `publication` front_stamp tests; split out of `publication.rs` unchanged.
use super::*;

#[test]
fn model_discovery_identifies_an_experimental_overlay() {
    let mut serving = replay_serving(false, &[], false);
    let models = |serving: &mut Serving| {
        let reply = run_handle_request_raw(serving, "GET", "/v1/models", Vec::new(), "");
        response_body(&reply)
    };
    assert!(models(&mut serving)["data"][0]["flare"]
        .get("overlay")
        .is_none());
    serving.overlay = Some(ServedOverlay {
        package: "ab".repeat(32),
        deployment: "gb202-tp4".into(),
        nodes_replaced: 3,
    });
    assert_eq!(
        models(&mut serving)["data"][0]["flare"]["overlay"],
        serde_json::json!({
            "active": true, "experimental": true, "package": "ab".repeat(32),
            "deployment": "gb202-tp4", "nodes_replaced": 3
        })
    );
}

/// Collect every `id`/`item_id`/`call_id`/`created`/`created_at` value the
/// renderers put in a buffered body, an NDJSON stream, or SSE frames.
pub(crate) fn minted_values(body: &str) -> Vec<String> {
    fn walk(value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, value) in map {
                    if matches!(
                        key.as_str(),
                        "id" | "item_id" | "call_id" | "created" | "created_at"
                    ) {
                        out.push(format!("{key}={value}"));
                    }
                    walk(value, out);
                }
            }
            serde_json::Value::Array(items) => {
                for value in items {
                    walk(value, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body.trim()) {
        walk(&value, &mut out);
        return out;
    }
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if !lines.is_empty()
        && lines
            .iter()
            .all(|line| serde_json::from_str::<serde_json::Value>(line).is_ok())
    {
        for line in lines {
            walk(
                &serde_json::from_str::<serde_json::Value>(line).expect("a JSON line"),
                &mut out,
            );
        }
        return out;
    }
    for block in body.split("\n\n") {
        for line in block.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(data) {
                walk(&value, &mut out);
            }
        }
    }
    out
}

/// A front-assigned stamp is the sole source of every minted id and
/// wall-clock: independent rank runs render the same values, including the
/// nested Responses item id and the Ollama `created_at`.
#[test]
fn a_shared_front_stamp_makes_every_route_render_the_same_ids() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let headers = "X-Ember-Request-Stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let cases = [
        (
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8
            }),
            vec!["id=\"chatcmpl-ember-abcdef\"", "created=1"],
        ),
        (
            "/v1/completions",
            serde_json::json!({"prompt": "hi", "max_tokens": 8}),
            vec!["id=\"cmpl-ember-abcdef\"", "created=1"],
        ),
        (
            "/v1/responses",
            serde_json::json!({"input": "hi", "max_output_tokens": 8}),
            vec![
                "id=\"resp-ember-abcdef\"",
                "created_at=1",
                "id=\"item_resp-ember-abcdef_0\"",
            ],
        ),
        (
            "/v1/messages",
            serde_json::json!({
                "model": "replay-model", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}]
            }),
            vec!["id=\"msg-ember-abcdef\""],
        ),
        (
            "/api/chat",
            serde_json::json!({
                "model": "replay-model",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            vec!["created_at=\"1970-01-01T00:00:01.000000000Z\""],
        ),
        (
            "/api/generate",
            serde_json::json!({"model": "replay-model", "prompt": "hi"}),
            vec!["created_at=\"1970-01-01T00:00:01.000000000Z\""],
        ),
    ];
    for (path, mut body, expected) in cases {
        for stream in [false, true] {
            body["stream"] = serde_json::json!(stream);
            let mut first = replay_serving(false, &tokens, true);
            let mut second = replay_serving(false, &tokens, true);
            let first_reply =
                run_handle_request_with_headers(&mut first, path, body.clone(), headers);
            let second_reply =
                run_handle_request_with_headers(&mut second, path, body.clone(), headers);
            let (status, first_body) = first_reply
                .split_once("\r\n\r\n")
                .expect("headers and body");
            assert!(
                status.starts_with("HTTP/1.1 200"),
                "{path} stream={stream}: {first_reply}"
            );
            let (_, second_body) = second_reply.split_once("\r\n\r\n").expect("headers");
            let first_minted = minted_values(first_body);
            let second_minted = minted_values(second_body);
            assert!(
                !first_minted.is_empty(),
                "{path} stream={stream}: no minted fields in {first_body}"
            );
            assert_eq!(
                first_minted, second_minted,
                "{path} stream={stream}: the shared stamp must render deterministic ids"
            );
            for value in &expected {
                assert!(
                    first_minted.iter().any(|entry| entry == value),
                    "{path} stream={stream}: {value} missing from {first_minted:?}"
                );
            }
        }
    }

    // Without the header a direct client keeps the arrival-time mint, not
    // the front's token.
    let mut direct = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut direct,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8
        }),
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        !minted_values(body)
            .iter()
            .any(|entry| entry == "id=\"chatcmpl-ember-abcdef\""),
        "a direct client must not adopt the world front's stamp: {body}"
    );
}

/// The direct-client mint reads this process's clock at each mint site and
/// never adopts a fixed front token. That is the pre-stamp contract, so a
/// single-rank boot's ids and `created` stay byte-identical to the base.
#[test]
fn a_direct_stamp_mints_at_each_call_site_like_the_base_helper() {
    let stamp = RequestStamp::from_headers("");
    assert_eq!(stamp.fixed, None, "no header must be the direct mint");
    for (nanos, created) in [(1_234_567_890u64, 1), (9_876_543_210, 9)] {
        DIRECT_MINT_TIME.set(Some(std::time::Duration::from_nanos(nanos)));
        let minted = stamp.request_id("chatcmpl");
        DIRECT_MINT_TIME.set(None);
        assert_eq!(minted, (format!("chatcmpl-ember-{nanos:x}"), created));
    }

    let fixed =
        RequestStamp::parse("X-Ember-Request-Stamp: 1.abcdef\n").expect("a valid front stamp");
    assert_eq!(
        fixed.request_id("chatcmpl"),
        ("chatcmpl-ember-abcdef".to_string(), 1)
    );
    assert_eq!(fixed.id("chatcmpl"), "chatcmpl-ember-abcdef");
    assert_eq!(fixed.created(), 1);
}

/// Review 2838 blocker 1: a client-chosen stamp with a `created` that
/// cannot be a `SystemTime` must not panic the production request path.
/// `parse` rejects it and the route falls back to the direct mint.
#[test]
fn a_client_stamp_with_an_overflowing_created_falls_back_to_the_direct_mint() {
    assert_eq!(
        RequestStamp::parse("X-Ember-Request-Stamp: ffffffffffffffff.abcdef\n"),
        None,
        "a seconds value that overflows UNIX_EPOCH is not a front identity"
    );
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_with_headers(
        &mut serving,
        "/api/chat",
        serde_json::json!({
            "model": "replay-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        }),
        "X-Ember-Request-Stamp: ffffffffffffffff.abcdef\n",
    );
    let (status, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(status.starts_with("HTTP/1.1 200"), "{reply}");
    let created_at = serde_json::from_str::<serde_json::Value>(body).expect("an Ollama JSON body")
        ["created_at"]
        .as_str()
        .expect("created_at")
        .to_string();
    assert_ne!(
        created_at, "1970-01-01T00:00:01.000000000Z",
        "the rejected header must not reach the renderer: {body}"
    );
}
