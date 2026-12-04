use super::*;

/// Exercise `handle_batch` on the wire: a buffered lane must not send a
/// content-free usage chunk ahead of its HTTP response.
#[test]
fn buffered_batch_chat_continuous_usage_keeps_the_http_json_body() {
    let (_tokenizer, ids) = replay_tokenizer();
    let token = ids[&'h'];
    let reply = super::super::publication::batch_chat_reply(
        &[token],
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": false,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
        "",
        |serving| {
            // The lane publishes its one budgeted token on the real prefill
            // ladder, then finishes before a decode launch needs a device.
            serving.scripted_decode = false;
            let script = serving.scripted.as_mut().expect("a replay serving");
            for launch in 0..8 {
                script
                    .prefill_publications
                    .push((launch, 0, vec![token], i64::from(token)));
            }
        },
    );
    let (headers, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"), "{headers:?}");
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("content-type: application/json"),
        "a buffered chat lane answers JSON, not SSE: {headers}"
    );
    let parsed: serde_json::Value = serde_json::from_str(body).expect("one exact JSON body");
    assert_eq!(parsed["object"], "chat.completion", "{parsed}");
    assert_eq!(parsed["choices"][0]["message"]["content"], "h", "{parsed}");
    assert_eq!(parsed["choices"][0]["finish_reason"], "length", "{parsed}");
    assert_eq!(parsed["usage"]["completion_tokens"], 1, "{parsed}");
}

/// `continuous_usage_stats` makes the stream itself countable before it ends:
/// every content frame carries the cumulative `completion_tokens`, so a client
/// that closes its window while the request is still in flight (C32) measures
/// tokens rather than text chunks. Drives the production `handle_request` over
/// a loopback pair with the scripted engine.
#[test]
fn production_chat_stream_continuous_usage_advances_with_every_content_chunk() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = "hi there".chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frames = data_frames(body);
    let mut completion = 0u64;
    let mut content_chunks = 0usize;
    let mut usage_frames = 0usize;
    for frame in &frames {
        let usage = frame["usage"]["completion_tokens"].as_u64();
        if let Some(count) = usage {
            assert!(
                count >= completion,
                "usage must be cumulative, never regress: {frame}"
            );
            if count > completion {
                completion = count;
                usage_frames += 1;
            }
        }
        let has_content = frame["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|content| !content.is_empty());
        if has_content {
            content_chunks += 1;
            assert!(
                usage.is_some(),
                "every content chunk must carry the running count: {frame}"
            );
        }
    }
    assert_eq!(content_chunks, tokens.len(), "{frames:?}");
    assert!(
        usage_frames > 0,
        "the stream reported no usage advance: {frames:?}"
    );
    assert_eq!(completion, tokens.len() as u64, "{frames:?}");
    let terminal = frames
        .iter()
        .rev()
        .find(|frame| frame["choices"].as_array().is_some_and(Vec::is_empty))
        .and_then(|frame| frame["usage"]["completion_tokens"].as_u64())
        .expect("the include_usage terminal chunk");
    assert_eq!(terminal, tokens.len() as u64, "{frames:?}");
}

/// A publication that advanced tokens but withheld every byte of a split
/// scalar still reports the advance: the two held tokens arrive as
/// content-free usage chunks before the content frame, so a window that closes
/// during the hold-back still counts them.
#[test]
fn production_chat_stream_reports_usage_for_held_text() {
    let (_tokenizer, _ids) = replay_tokenizer();
    let euro: Vec<u32> = [0xE2u32, 0x82, 0xAC]
        .iter()
        .map(|byte| 1000 + byte)
        .collect();
    let mut serving = replay_serving(false, &euro, true);
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frames = data_frames(body);
    let first_content = frames
        .iter()
        .position(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|content| content == "€")
        })
        .expect("the completed scalar");
    let held: Vec<u64> = frames[..first_content]
        .iter()
        .filter(|frame| frame["choices"].as_array().is_some_and(Vec::is_empty))
        .filter_map(|frame| frame["usage"]["completion_tokens"].as_u64())
        .collect();
    assert_eq!(
        held,
        vec![1, 2],
        "held bytes must still advance usage: {frames:?}"
    );
    assert_eq!(frames[first_content]["usage"]["completion_tokens"], 3);
}

/// An incomplete scalar forces the final logprob flush to publish content;
/// the package EOS that triggered the flush is not part of that content.
#[test]
fn production_chat_logprob_finish_flush_counts_the_published_answer_at_eos() {
    let (_tokenizer, ids) = replay_tokenizer();
    // "hi" plus the first two bytes of "€": the visible projection holds the
    // incomplete scalar until the final flush. The package stop id ends the
    // answer without entering it.
    let eos = ids[&'!'];
    let tokens = [ids[&'h'], ids[&'i'], 1000 + 0xE2, 1000 + 0x82, eos];
    let mut serving = replay_serving(false, &tokens, true);
    serving.eos = vec![eos];
    serving.logprob_geometry = Some(LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    });
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": true,
            "logprobs": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frames = data_frames(body);
    let [flush, finish, trailer] = frames
        .last_chunk()
        .expect("flush, finish and usage trailer");
    assert_eq!(flush["choices"][0]["delta"]["content"], "\u{fffd}");
    let rows = flush["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 2, "both held IDs publish on the flush");
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    assert_eq!(trailer["choices"], serde_json::json!([]));
    for frame in [flush, finish, trailer] {
        assert_eq!(
            frame["usage"]["completion_tokens"],
            tokens.len() - 1,
            "{frame}"
        );
    }
}

/// Declaring logprob buffers does not enable generation logprobs on a
/// template boot. Admission must refuse before sending any SSE frames.
#[test]
fn template_chat_refuses_logprobs_before_sse_even_with_geometry() {
    let mut serving = replay_serving(false, &[], false);
    serving.contract = false;
    serving.logprob_geometry = Some(LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    });
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": true,
            "logprobs": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 400 Bad Request"), "{reply}");
    let (headers, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        !headers.to_ascii_lowercase().contains("text/event-stream"),
        "the refusal precedes the SSE header: {headers:?}"
    );
    assert!(
        !body.contains("data:") && !body.contains("[DONE]"),
        "a refused request publishes no stream frames: {body:?}"
    );
    let parsed: serde_json::Value = serde_json::from_str(body).expect("one JSON error body");
    assert_eq!(parsed["error"]["type"], "invalid_request_error", "{parsed}");
    assert_eq!(parsed["error"]["code"], "invalid_request", "{parsed}");
    let message = parsed["error"]["message"].as_str().expect("a message");
    assert!(message.contains("--contract"), "{parsed}");
}

/// Without logprobs, a template stream reports each held token before it
/// releases the incomplete scalar in the final flush.
#[test]
fn production_template_chat_held_text_finishes_at_the_published_count() {
    let (_tokenizer, ids) = replay_tokenizer();
    // "hi" plus the first two bytes of "€": the incomplete scalar is released
    // as one replacement only by the plain final flush.
    let tokens = [ids[&'h'], ids[&'i'], 1000 + 0xE2, 1000 + 0x82];
    let mut serving = replay_serving(false, &tokens, false);
    serving.contract = false;
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let (headers, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        headers.to_ascii_lowercase().contains("text/event-stream"),
        "the supported template stream answers SSE: {headers:?}"
    );
    let frames = data_frames(body);
    let [flush, finish, trailer] = frames
        .last_chunk()
        .expect("final flush, finish and usage trailer");
    assert_eq!(flush["choices"][0]["delta"]["content"], "\u{fffd}");
    assert_eq!(finish["choices"][0]["finish_reason"], "length");
    assert_eq!(trailer["choices"], serde_json::json!([]));
    let held: Vec<u64> = frames[..frames.len() - 3]
        .iter()
        .filter(|frame| frame["choices"].as_array().is_some_and(Vec::is_empty))
        .filter_map(|frame| frame["usage"]["completion_tokens"].as_u64())
        .collect();
    assert_eq!(
        held,
        vec![3, 4],
        "the incomplete scalar's bytes advance usage before the flush: {frames:?}"
    );
    for frame in [finish, trailer] {
        assert_eq!(
            frame["usage"]["completion_tokens"], 4,
            "the stream ends at the published answer count: {frame}"
        );
    }
}
