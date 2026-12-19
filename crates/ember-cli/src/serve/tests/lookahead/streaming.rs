//! The `lookahead` streaming tests; split out of `lookahead.rs` unchanged.
use super::*;

/// The production Chat route reports the reference `completion_tokens_details`
/// object in the buffered body and in the terminal SSE usage chunk. The
/// close delimiter belongs to the reasoning region; an ordinary answer
/// reports zero rather than omitting the field.
#[test]
fn production_chat_reasoning_usage_matches_buffered_and_sse() {
    let (_tokenizer, ids) = replay_tokenizer();
    for (text, enable_thinking, reasoning, expected_reasoning, answer) in [
        (
            "reason</think>answer",
            true,
            14u64,
            Some("reason"),
            "answer",
        ),
        ("thought", true, 7u64, Some("thought"), ""),
        ("answer", false, 0u64, None, "answer"),
    ] {
        let tokens = text.chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
        let mut serving = replay_serving(false, &tokens, true);
        let (buffered, content, finish, frames) = handle_buffered_and_stream(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": enable_thinking,
                "max_tokens": 32,
                "stream_options": {"include_usage": true}
            }),
        );
        let usage = &buffered["usage"];
        assert_eq!(usage["completion_tokens"], tokens.len() as u64, "{text}");
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"], reasoning,
            "{text}"
        );
        assert!(
            usage["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                <= usage["completion_tokens"].as_u64().unwrap(),
            "reasoning is a subset of output: {text}"
        );
        assert_eq!(
            buffered["choices"][0]["message"]["content"], answer,
            "{text}"
        );
        // The stream and the buffered body publish the same two regions in
        // every case: closed thinking, unclosed prompt-opened thinking, and
        // non-thinking answers (#2008).
        let streamed_reasoning: String = frames
            .iter()
            .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        let buffered_reasoning = buffered["choices"][0]["message"]
            .get("reasoning_content")
            .and_then(|value| value.as_str());
        assert_eq!(buffered_reasoning, expected_reasoning, "{text}: {buffered}");
        assert_eq!(content, answer, "{text}: {frames:?}");
        assert_eq!(
            streamed_reasoning,
            expected_reasoning.unwrap_or(""),
            "{text}: {frames:?}"
        );
        assert!(!content.contains("</think>"), "{text}: {content:?}");
        // The first delta carries the assistant role, whichever region it
        // opens.
        assert_eq!(
            frames[0]["choices"][0]["delta"]["role"], "assistant",
            "{text}: {frames:?}"
        );
        assert_eq!(finish.as_deref(), Some("stop"), "{text}");
        let streamed_usage = frames
            .iter()
            .rev()
            .find(|frame| frame["usage"]["completion_tokens"].is_u64())
            .and_then(|frame| frame["usage"].as_object())
            .unwrap_or_else(|| panic!("terminal usage chunk for {text}: {frames:?}"));
        assert_eq!(
            Some(streamed_usage),
            usage.as_object(),
            "buffered and streamed usage agree for {text}"
        );
    }
}

/// A turn that never closes keeps its bytes and its region assignment: at
/// finalisation the marker holdback and `trim_end` release the suffix they
/// withheld, and both buffered and streamed replies report the unclosed
/// thinking bytes in `reasoning_content` with empty `content` (#2008). The
/// stop-string case is pinned separately by
/// `production_chat_stream_stop_string_cuts_an_unclosed_thinking_turn`.
#[test]
fn production_chat_stream_releases_the_withheld_thinking_suffix() {
    let (_tokenizer, ids) = replay_tokenizer();
    for (text, streamed_reasoning, streamed_content, buffered_reasoning, buffered_content) in [
        (
            "reason</think>answer",
            "reason",
            "answer",
            "reason",
            "answer",
        ),
        ("a</think>b", "a", "b", "a", "b"),
        ("ans</thi", "ans</thi", "", "ans</thi", ""),
        ("ans ", "ans ", "", "ans ", ""),
    ] {
        let tokens = text.chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
        let mut serving = replay_serving(false, &tokens, true);
        let (buffered, content, finish, frames) = handle_buffered_and_stream(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": true,
                "max_tokens": 32
            }),
        );
        let message = &buffered["choices"][0]["message"];
        let buffered_reasoning_text = message["reasoning_content"].as_str().unwrap_or("");
        let buffered_content_text = message["content"].as_str().unwrap_or("");
        assert_eq!(
            buffered_reasoning_text, buffered_reasoning,
            "buffered reasoning for {text}: {message}"
        );
        assert_eq!(
            buffered_content_text, buffered_content,
            "buffered content for {text}: {message}"
        );
        let reasoning: String = frames
            .iter()
            .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        assert_eq!(reasoning, streamed_reasoning, "{text}: {frames:?}");
        assert_eq!(content, streamed_content, "{text}: {frames:?}");
        // Every delta in frame order: `reasoning_content` and `content`
        // exactly as a client concatenating the two regions receives them.
        let streamed: String = frames
            .iter()
            .flat_map(|frame| {
                let delta = &frame["choices"][0]["delta"];
                [
                    delta["reasoning_content"].as_str().unwrap_or(""),
                    delta["content"].as_str().unwrap_or(""),
                ]
            })
            .collect();
        assert_eq!(
            streamed,
            format!("{buffered_reasoning_text}{buffered_content_text}"),
            "{text}: the stream must end at the buffered bytes"
        );
        assert!(!streamed.contains("</think>"), "{text}: {frames:?}");
        assert_eq!(finish.as_deref(), Some("stop"), "{text}");
    }
}

/// A client stop string that cuts an unclosed-thinking turn breaks the
/// byte equality: the optimistic publication had already sent the stop as
/// `reasoning_content` before finalisation applied the cut. Both transports
/// assign the unclosed text to `reasoning_content` with empty `content`:
/// the stream sent `ansSTOP` while the buffered body cuts at the stop to
/// `reasoning_content: "ans"`. A byte once sent cannot be retracted, so
/// equality holds only when no stop string cuts the turn.
#[test]
fn production_chat_stream_stop_string_cuts_an_unclosed_thinking_turn() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = "ansSTOP".chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "stop": ["STOP"],
            "max_tokens": 32
        }),
    );
    let message = &buffered["choices"][0]["message"];
    assert_eq!(message["content"], "", "{message}");
    assert_eq!(
        message["reasoning_content"], "ans",
        "the buffered body cuts unclosed reasoning at the stop string: {message}"
    );
    assert_eq!(
        buffered["usage"]["completion_tokens_details"]["reasoning_tokens"],
        3
    );
    let reasoning: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(reasoning, "ansSTOP", "{frames:?}");
    assert_eq!(content, "", "no answer region was published: {frames:?}");
    let streamed: String = frames
        .iter()
        .flat_map(|frame| {
            let delta = &frame["choices"][0]["delta"];
            [
                delta["reasoning_content"].as_str().unwrap_or(""),
                delta["content"].as_str().unwrap_or(""),
            ]
        })
        .collect();
    assert_eq!(streamed, "ansSTOP", "{frames:?}");
    assert_ne!(
        streamed,
        format!(
            "{}{}",
            message["reasoning_content"].as_str().unwrap_or(""),
            message["content"].as_str().unwrap_or("")
        ),
        "the stop string was already streamed and cannot be retracted"
    );
    assert_eq!(finish.as_deref(), Some("stop"), "{frames:?}");
}

/// The ticket's wire contract for a streamed chat answer: SSE headers, a
/// role-carrying first delta, one chunk per delta, the terminal finish
/// chunk, the usage chunk under `include_usage`, and `[DONE]` last. Drives
/// the production `handle_request` over a loopback pair with the scripted
/// engine (no GPU).
#[test]
fn production_chat_stream_is_sse_with_role_finish_usage_and_done() {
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
            "stream_options": {"include_usage": true}
        }),
    );
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply}"
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        body.ends_with("data: [DONE]\n\n"),
        "the sentinel is the last frame: {body:?}"
    );
    let frames = data_frames(body);
    assert!(frames.len() >= 4, "chunks, finish and usage: {frames:?}");
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(frame["object"], "chat.completion.chunk", "{index}");
        assert_eq!(frame["id"], frames[0]["id"], "{index}");
        if let Some(choice) = frame["choices"].get(0) {
            assert_eq!(choice["index"], 0, "{index}");
        }
    }
    let content: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "hi there");
    let finish = frames
        .iter()
        .find_map(|frame| frame["choices"][0]["finish_reason"].as_str())
        .expect("a finish chunk");
    assert_eq!(finish, "stop");
    let usage = frames
        .iter()
        .rev()
        .find_map(|frame| frame.get("usage"))
        .expect("the include_usage chunk");
    assert_eq!(usage["completion_tokens"], 8);
    // The finish chunk precedes the usage chunk, which precedes `[DONE]`.
    let finish_at = frames
        .iter()
        .position(|frame| !frame["choices"][0]["finish_reason"].is_null())
        .expect("finish frame position");
    let usage_at = frames
        .iter()
        .position(|frame| frame.get("usage").is_some())
        .expect("usage frame position");
    assert!(finish_at < usage_at, "{frames:?}");
}

/// A multi-byte scalar split across two token ids is held until the last
/// byte arrives: no frame carries U+FFFD and the reassembled stream is the
/// buffered answer. The replay tokenizer's byte-fallback tokens make the
/// split explicit (`<0xE2>`+`<0x82>`+`<0xAC>` = "€").
#[test]
fn production_chat_stream_keeps_a_split_utf8_scalar_whole() {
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
            "stream": true
        }),
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        !body.contains('\u{FFFD}'),
        "a split scalar leaked: {body:?}"
    );
    let content: String = data_frames(body)
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "€");
}

/// `stream: false` keeps the pre-existing single JSON body and no SSE
/// framing: the default must not change with the streaming work.
#[test]
fn production_chat_stream_false_is_unchanged() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = "hi".chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        }),
    );
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: application/json"),
        "{reply}"
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(!body.contains("data: "), "{body}");
    let value: serde_json::Value = serde_json::from_str(body).expect("one JSON body");
    assert_eq!(value["object"], "chat.completion");
    assert_eq!(value["choices"][0]["message"]["content"], "hi");
}

/// The batch sink's bounded queue: a writer that cannot drain fills the
/// queue, and the producer's write fails immediately with a `ClientGone`
/// cancellation instead of stalling the decode step.
#[test]
fn a_full_stream_queue_cancels_the_lane_without_blocking() {
    use std::io::Write;
    let gate = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let writer_gate = std::sync::Arc::clone(&gate);
    let mut out = StreamOut::spawn_with(1, move |_frame| {
        let (lock, cv) = &*writer_gate;
        let mut open = lock.lock().expect("gate");
        while !*open {
            open = cv.wait(open).expect("gate wait");
        }
        Ok(())
    });
    let mut failure = None;
    for _ in 0..3 {
        if let Err(e) = out.write_all(b"data: {}\n\n") {
            failure = Some(e);
            break;
        }
    }
    let error = failure.expect("a full bounded queue refuses the frame");
    assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
    {
        let (lock, cv) = &*gate;
        *lock.lock().expect("gate") = true;
        cv.notify_all();
    }
    drop(out);
}

/// The writer task drains frames in the order the step enqueued them; the
/// `Drop` join is what makes every queued frame reach the socket before the
/// lane's own handle closes.
#[test]
fn stream_writer_drains_frames_in_order() {
    use std::io::Write;
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let writer_seen = std::sync::Arc::clone(&seen);
    let mut out = StreamOut::spawn_with(8, move |frame| {
        writer_seen.lock().expect("frames").extend_from_slice(frame);
        Ok(())
    });
    for frame in [b"a".as_slice(), b"b", b"c"] {
        out.write_all(frame).expect("queue has room");
    }
    drop(out);
    assert_eq!(&*seen.lock().expect("frames"), b"abc");
}

/// The latency series a throughput harness reads: monotone counters with
/// cumulative `le` buckets and `+Inf` equal to the observation count.
#[test]
fn latency_histograms_are_cumulative_prometheus_series() {
    let mut metrics = Metrics::default();
    let started = std::time::Instant::now();
    let mut timing = LaneTiming::default();
    timing.note(1, started + std::time::Duration::from_millis(100));
    timing.note(2, started + std::time::Duration::from_millis(150));
    timing.note(4, started + std::time::Duration::from_millis(200));
    record_timing(&mut metrics, &timing, started);
    let body = metrics_body(&metrics);
    assert!(
        body.contains("ember_time_to_first_token_seconds_bucket{le=\"0.1\"} 1"),
        "{body}"
    );
    assert!(
        body.contains("ember_time_to_first_token_seconds_count 1"),
        "{body}"
    );
    assert!(
        body.contains("ember_inter_token_seconds_bucket{le=\"+Inf\"} 2"),
        "{body}"
    );
    assert!(body.contains("ember_inter_token_seconds_count 2"), "{body}");
    // A second request accumulates one more TTFT observation; the counter
    // is monotone and the buckets are cumulative.
    record_timing(&mut metrics, &timing, started);
    let body = metrics_body(&metrics);
    assert!(
        body.contains("ember_time_to_first_token_seconds_bucket{le=\"+Inf\"} 2"),
        "{body}"
    );
    assert!(
        body.contains("ember_inter_token_seconds_bucket{le=\"+Inf\"} 4"),
        "{body}"
    );
    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_time_to_first_token_seconds_count"], 2);
    assert_eq!(json["ember_inter_token_seconds_count"], 4);
}

/// A full queue on a batch lane is the same cancellation as a socket
/// failure: the lane stops, its leases are released by the finish path and
/// the offline counter moves, while no sibling waits.
#[test]
fn a_full_stream_queue_cancels_the_batch_lane() {
    let tokenizer = wire_tokenizer();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.out = vec![1];
    let gate = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let writer_gate = std::sync::Arc::clone(&gate);
    live.sink
        .set_writer(StreamOut::spawn_with(1, move |_frame| {
            let (lock, cv) = &*writer_gate;
            let mut open = lock.lock().expect("gate");
            while !*open {
                open = cv.wait(open).expect("gate wait");
            }
            Ok(())
        }));
    let mut failure = None;
    let words = [1u32, 2, 4, 5, 6, 3, 1, 2];
    for end in 1..=words.len() {
        live.out = words[..end].to_vec();
        match stream_delta(&mut live, &tokenizer, false) {
            Ok(()) => {}
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
    }
    let error = failure.expect("the bounded queue refuses a frame");
    assert!(error.downcast_ref::<ClientGone>().is_some(), "{error:#}");
    let mut metrics = Metrics::default();
    assert!(cancel_gone_lane(&mut live, &error, &mut metrics));
    assert_eq!(metrics.offline_completions, 1);
    {
        let (lock, cv) = &*gate;
        *lock.lock().expect("gate") = true;
        cv.notify_all();
    }
}

/// A fake-engine HTTP server for the acceptance transcript (docs/321). It
/// serves two requests through the production `handle_request` with the
/// scripted engine and no GPU, prints `READY <port>`, and returns. Run it
/// with
/// `cargo test -p ember-cli --bin ember -- --ignored --nocapture fake_engine_stream_probe_server`,
/// then `curl` the port; it accepts exactly two connections.
#[test]
#[ignore]
fn fake_engine_stream_probe_server() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind probe");
    let port = listener.local_addr().expect("probe addr").port();
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "the sea.".chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    // The ticket's benchmark request carries `ignore_eos`; the probe boot
    // accepts it exactly as a `--allow-ignore-eos` GPU boot would.
    serving.allow_ignore_eos = true;
    println!("READY {port}");
    std::io::stdout().flush().expect("flush");
    for served in 0..2 {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        let header_end = loop {
            if let Some(end) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                break end;
            }
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + 4 + length {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let path = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("/v1/chat/completions")
            .to_string();
        let body = buf[header_end + 4..].to_vec();
        let mut conn = NetConn::new(stream);
        serving
            .handle_request(&mut conn, "POST".to_string(), path, body, head, None)
            .expect("probe request");
        drop(conn);
        println!("SERVED {}", served + 1);
        std::io::stdout().flush().expect("flush");
    }
}

/// The per-lane reply boundary, not the request aggregate, owns Chat usage.
/// Two lanes with different output publish different reasoning counts and
/// neither borrows the other's region.
#[test]
fn chat_reply_reasoning_usage_is_per_lane() {
    let (tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &[], true);
    serving.render.enable_thinking = Some(true);
    let reasoning_request = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": true,
        "max_tokens": 32
    });
    let plain_request = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": false,
        "max_tokens": 32
    });
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let prompt = [1u32, 2];
    let reasoning_ids = "reason</think>answer"
        .chars()
        .map(|ch| ids[&ch])
        .collect::<Vec<_>>();
    let plain_ids = "answer".chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
    let media = crate::modality::MediaSpans::default();
    let reasoning = chat_reply(
        &serving,
        &tokenizer,
        &reasoning_request,
        "chatcmpl-a",
        &RequestStamp::now(),
        &prompt,
        &reasoning_ids,
        &resume,
        true,
        EosPolicy::default(),
        reasoning_ids.len(),
        None,
        &[],
        0.0,
        &media,
    )
    .unwrap()
    .body;
    let plain = chat_reply(
        &serving,
        &tokenizer,
        &plain_request,
        "chatcmpl-b",
        &RequestStamp::now(),
        &prompt,
        &plain_ids,
        &resume,
        true,
        EosPolicy::default(),
        plain_ids.len(),
        None,
        &[],
        0.0,
        &media,
    )
    .unwrap()
    .body;
    let unclosed = chat_reply(
        &serving,
        &tokenizer,
        &reasoning_request,
        "chatcmpl-c",
        &RequestStamp::now(),
        &prompt,
        &plain_ids,
        &resume,
        false,
        EosPolicy::default(),
        plain_ids.len(),
        None,
        &[],
        0.0,
        &media,
    )
    .unwrap()
    .body;
    assert_eq!(
        reasoning["usage"]["completion_tokens_details"]["reasoning_tokens"],
        14
    );
    assert_eq!(
        plain["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );
    assert_eq!(
        unclosed["usage"]["completion_tokens_details"]["reasoning_tokens"],
        6
    );
    assert_eq!(unclosed["choices"][0]["message"]["content"], "");
    assert_eq!(
        unclosed["choices"][0]["message"]["reasoning_content"],
        "answer"
    );
    assert_eq!(unclosed["choices"][0]["finish_reason"], "length");
    assert_eq!(
        reasoning["choices"][0]["message"]["content"], "answer",
        "the reasoning lane's answer is its own"
    );
    assert_eq!(plain["choices"][0]["message"]["content"], "answer");
    assert!(
        plain["choices"][0]["message"]
            .get("reasoning_content")
            .is_none(),
        "the plain lane publishes no reasoning"
    );
}

/// Chat usage counts a suppressed terminal under the benchmark gate; a
/// default request keeps its historical published-content count.
#[test]
fn chat_usage_counts_a_suppressed_terminal_under_the_gate() {
    let (tokenizer, ids) = replay_tokenizer();
    let serving = replay_serving(false, &[], true);
    let request = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32
    });
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let prompt = [1u32, 2];
    let out: Vec<u32> = "answer".chars().map(|ch| ids[&ch]).collect();
    let generated = out.len() + 1; // the suppressed terminal is not in `out`
    let media = crate::modality::MediaSpans::default();
    let reply = |eos| {
        chat_reply(
            &serving,
            &tokenizer,
            &request,
            "chatcmpl-gate",
            &RequestStamp::now(),
            &prompt,
            &out,
            &resume,
            false,
            eos,
            generated,
            None,
            &[],
            0.0,
            &media,
        )
        .unwrap()
        .body
    };

    let gated = reply(EosPolicy::new(true, 0));
    assert_eq!(gated["usage"]["completion_tokens"], generated as u64);
    assert_eq!(
        gated["usage"]["total_tokens"],
        prompt.len() as u64 + generated as u64
    );
    let default = reply(EosPolicy::default());
    assert_eq!(default["usage"]["completion_tokens"], out.len() as u64);
}

/// The production Responses route always includes the schema-required
/// `output_tokens_details`, with the same reasoning attribution in the
/// buffered body and the terminal `response.completed` usage.
#[test]
fn production_responses_reasoning_usage_matches_buffered_and_sse() {
    let (_tokenizer, ids) = replay_tokenizer();
    for (text, reasoning, answer) in [
        ("reason</think>answer", 14u64, "answer"),
        ("answer", 0, "answer"),
    ] {
        let tokens = text.chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
        let mut serving = replay_serving(false, &tokens, true);
        serving.render.enable_thinking = Some(true);
        let body = serde_json::json!({"input": "hi", "max_output_tokens": 32});
        let buffered = response_body(&run_handle_request(
            &mut serving,
            "/v1/responses",
            body.clone(),
        ));
        let mut streamed_body = body;
        streamed_body["stream"] = serde_json::json!(true);
        let streamed = run_handle_request(&mut serving, "/v1/responses", streamed_body);
        let frames = data_frames(&streamed);
        let usage = &buffered["usage"];
        assert_eq!(usage["output_tokens"], tokens.len() as u64, "{text}");
        assert_eq!(
            usage["output_tokens_details"]["reasoning_tokens"], reasoning,
            "{text}"
        );
        assert_eq!(
            buffered["output"][0]["content"][0]["text"], answer,
            "{text}"
        );
        let streamed_answer: String = frames
            .iter()
            .filter(|frame| frame["type"] == "response.output_text.delta")
            .filter_map(|frame| frame["delta"].as_str())
            .collect();
        assert_eq!(streamed_answer, answer, "{text}");
        let completed = frames
            .iter()
            .find(|frame| frame["type"] == "response.completed")
            .unwrap_or_else(|| panic!("response.completed for {text}: {frames:?}"));
        assert_eq!(
            completed["response"]["usage"], *usage,
            "buffered and streamed usage agree for {text}"
        );
    }
}

#[test]
fn production_completions_single_choice_empty_stop_is_a_named_400() {
    // The chat admission callback owns the stop policy for completions too
    // (`serve.rs::completion_plan_with_eos_gate`); the official empty-string
    // refusal therefore covers this route.
    let (_tokenizer, ids) = replay_tokenizer();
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
            "/v1/completions",
            serde_json::json!({
                "prompt": "hi",
                "stop": stop.clone(),
                "max_tokens": 8,
                "stream_options": {"include_usage": true}
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{stop:?}: {reply}");
        assert!(
            reply.contains("stop allows at most four nonempty strings"),
            "{stop:?}: {reply}"
        );
    }
}

#[test]
fn production_completions_single_choice_cross_token_stop_matches_buffered() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, _content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/completions",
        serde_json::json!({
            "prompt": "hi",
            "stop": ["STOP"],
            "max_tokens": 8,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(buffered["choices"][0]["text"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(buffered["usage"]["completion_tokens"], 7);
    let streamed = sse_completion_text(&frames);
    assert_eq!(streamed, "hi ", "no partial stop byte may reach the wire");
    assert!(!streamed.contains('S'), "{streamed}");
    assert_eq!(finish.as_deref(), Some("stop"));
    let streamed_usage = frames
        .iter()
        .find_map(|frame| frame["usage"]["completion_tokens"].as_u64());
    assert_eq!(
        streamed_usage,
        Some(7),
        "the terminal usage chunk counts the stop token: {frames:?}"
    );
}

/// A suffix that never becomes a stop is ordinary completion text: the
/// final flush releases it, the finish is `length`, and usage counts the
/// four sampled tokens.
#[test]
fn production_completions_single_choice_releases_unmatched_stop_prefix() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, false);
    let (buffered, _content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/completions",
        serde_json::json!({
            "prompt": "hi",
            "stop": ["STOP"],
            "max_tokens": 8,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(buffered["choices"][0]["text"], "hi S");
    assert_eq!(buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(buffered["usage"]["completion_tokens"], 4);
    assert_eq!(
        sse_completion_text(&frames),
        "hi S",
        "the final flush releases the unmatched prefix"
    );
    assert_eq!(finish.as_deref(), Some("length"));
    let streamed_usage = frames
        .iter()
        .find_map(|frame| frame["usage"]["completion_tokens"].as_u64());
    assert_eq!(streamed_usage, Some(4), "{frames:?}");
}
