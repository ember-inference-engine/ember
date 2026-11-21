//! World-front tests: keepalives, tool calls, minted ids, holds and the
//! remaining record witnesses.

use super::*;
/// A rank that records the JSON body of every generation request and
/// answers it with one fixed JSON body. `/internal/record` still answers
/// the digest so the completion witness has a table to compare.
pub(super) fn recording_rank(
    body: &'static str,
    digest: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&seen);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind recording rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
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
                .unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else if path.starts_with("/internal/lane") {
                // This fake rank keeps no lane witness, so a continuous
                // cohort falls back to body agreement; the read is not a
                // generation and is not recorded.
                (
                    "404 Not Found",
                    "{\"error\":\"no cohort record\"}".to_string(),
                )
            } else {
                let start = (header_end + 4).min(buf.len());
                let end = (start + length).min(buf.len());
                recorded
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[start..end]).to_string());
                ("200 OK", body.to_string())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, seen)
}

#[test]
pub(super) fn minted_ids_are_recognised_by_convention() {
    for id in [
        "call_chatcmpl-ember-aa_0",
        "call_cmpl-ember-b2_12",
        "call-ember-aa",
        "chatcmpl-ember-aa",
        "item_resp-ember-aa_0",
        "item_resp-ember-b2_17",
        "resp-ember-aa",
        "cmpl-ember-aa",
        "msg-ember-aa",
        "modelperm-1700000000-0",
    ] {
        assert!(is_minted_id(id), "{id} must normalise");
    }
    for id in [
        "gpt-4o",
        "replay-model",
        "foo_0",
        "call_foo_0",
        "call_chatcmpl-ember-aa_x",
        "item_replay-model_0",
        "chatcmpl-ember-",
    ] {
        assert!(!is_minted_id(id), "{id} must not normalise");
    }

    let rank0 = r#"{"id":"chatcmpl-ember-aa","object":"chat.completion","created":1700000000,"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_chatcmpl-ember-aa_0","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}"#;
    let rank1 = r#"{"id":"chatcmpl-ember-bb","object":"chat.completion","created":1700000001,"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_chatcmpl-ember-bb_0","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}"#;
    assert!(
        bodies_agree(rank0.as_bytes(), rank1.as_bytes()),
        "the minted top-level and tool ids are the only difference"
    );
    let different = rank1.replace("Paris", "Rome");
    assert!(!bodies_agree(rank0.as_bytes(), different.as_bytes()));
}

/// Rank 0's tool-call frames, with a native fragment id minted per rank.
pub(super) const TOOL_SSE_FRAMES: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\
         \"id\":\"call_chatcmpl-ember-aa_0\",\"type\":\"function\",\"function\":{\"name\":\
         \"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{},\
         \"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// Rank 1's identical tool call; only the ids differ.
pub(super) const TOOL_SSE_FRAMES_RANK1: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\
         \"id\":\"call_chatcmpl-ember-bb_0\",\"type\":\"function\",\"function\":{\"name\":\
         \"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{},\
         \"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// The same tool call with different arguments: no publication.
pub(super) const TOOL_SSE_FRAMES_DISAGREE: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\
         \"id\":\"call_chatcmpl-ember-bb_0\",\"type\":\"function\",\"function\":{\"name\":\
         \"lookup\",\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"}}]}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"choices\":[{\"index\":0,\"delta\":{},\
         \"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// A streamed native tool call whose per-rank ids differ still publishes
/// once; differing arguments withhold `[DONE]` and abort the world.
#[test]
pub(super) fn a_streaming_native_tool_call_publishes_one_done() {
    let (port0, _) = streaming_rank(TOOL_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(TOOL_SSE_FRAMES_RANK1, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_eq!(response.matches("data: [DONE]").count(), 1, "{response}");
    assert!(
        response.contains("\"id\":\"call_chatcmpl-ember-aa_0\""),
        "rank 0's tool id is published: {response}"
    );
    assert!(
        response.ends_with(TOOL_SSE_FRAMES),
        "rank 0's frames are published last: {response}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());

    let (port0, _) = streaming_rank(TOOL_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(TOOL_SSE_FRAMES_DISAGREE, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        !response.contains("[DONE]"),
        "differing tool arguments must withhold the commit: {response}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
}

#[test]
pub(super) fn non_chat_streaming_routes_stay_on_the_buffered_path() {
    const FIXED: &str = "{\"object\":\"buffered\",\"choices\":[{\"text\":\" OK\"}]}";
    const STREAMING: &str = r#"{"stream":true,"stream_options":{"include_usage":true}}"#;
    // `/v1/messages` is no longer here: its named lifecycle relays
    // (`a_streamed_messages_lane_relays_the_named_lifecycle`).
    for route in ["/v1/responses", "/api/chat", "/api/generate"] {
        let (port0, seen0) = recording_rank(FIXED, "aa");
        let (port1, seen1) = recording_rank(FIXED, "aa");
        let (response, world) = drive_request(&[port0, port1], route, STREAMING);
        let text = String::from_utf8_lossy(&response);
        assert!(text.starts_with("HTTP/1.1 200"), "{route}: {text}");
        assert!(
            text.contains("application/json"),
            "{route}: buffered JSON is published: {text}"
        );
        assert!(text.ends_with(FIXED), "{route}: {text}");
        assert!(!text.contains("data: "), "{route}: no SSE frames: {text}");
        for seen in [&seen0, &seen1] {
            let bodies = seen.lock().unwrap();
            assert_eq!(bodies.len(), 1, "{route}: one request per rank");
            let value: serde_json::Value = serde_json::from_str(&bodies[0]).unwrap();
            assert_eq!(
                value["stream"],
                serde_json::Value::Bool(false),
                "{route}: the rank sees the buffered rewrite"
            );
            assert!(
                value.get("stream_options").is_none(),
                "{route}: stream_options must be removed"
            );
        }
        assert!(
            world.abort_reason().is_none(),
            "{route}: {:?}",
            world.abort_reason()
        );
    }

    // The wave path must rewrite the same way before dispatching.
    let (port0, seen0) = recording_rank(FIXED, "aa");
    let (port1, seen1) = recording_rank(FIXED, "aa");
    let mut wave = Vec::new();
    let mut clients = Vec::new();
    for _ in 0..2 {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::Tcp(server),
            request: Request {
                method: "POST".into(),
                path: "/v1/responses".into(),
                headers: Vec::new(),
                body: STREAMING.as_bytes().to_vec(),
                stream: true,
            },
            head_at: Instant::now(),
        });
        clients.push(client);
    }
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &[port0, port1], &world).expect("wave dispatch");
    for client in clients {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(!response.contains("data: "), "{response}");
        assert!(response.ends_with(FIXED), "{response}");
    }
    for seen in [&seen0, &seen1] {
        let bodies = seen.lock().unwrap();
        assert_eq!(bodies.len(), 2, "both lanes reached each rank");
        for body in bodies.iter() {
            let value: serde_json::Value = serde_json::from_str(body).unwrap();
            assert_eq!(value["stream"], serde_json::Value::Bool(false));
            assert!(value.get("stream_options").is_none());
        }
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

#[test]
pub(super) fn the_chat_and_anthropic_message_shapes_relay_stream() {
    let routes = [
        ("/v1/chat/completions", true),
        ("/v1/completions", true),
        ("/v1/responses", false),
        ("/v1/messages", true),
        // The DeepSeek spelling is the same generation route and the same
        // relayed Anthropic lifecycle.
        ("/anthropic/v1/messages", true),
        ("/api/chat", false),
        ("/api/generate", false),
    ];
    for (route, relays) in routes {
        let bare = parse_request(route, r#"{"stream":true}"#);
        assert!(bare.is_generation(), "{route} is a generation route");
        assert_eq!(bare.relays_stream(), relays, "{route}");
        let traced = parse_request(&format!("{route}?trace=1"), r#"{"stream":true}"#);
        assert!(traced.is_generation(), "{route}?trace=1 is still a route");
        assert_eq!(traced.relays_stream(), relays, "{route}?trace=1");
    }
    let not_streaming = parse_request("/v1/chat/completions", r#"{"stream":false}"#);
    assert!(!not_streaming.relays_stream());
    let not_json = parse_request("/v1/chat/completions", "not json");
    assert!(!not_json.relays_stream());
    // The withheld commit is the route's own: `[DONE]` for the chat
    // sentinel shapes, `message_stop` for the Anthropic lifecycle. That
    // surface never writes `[DONE]`, so a chat commit there would withhold
    // nothing and publish the terminal event before the world agreed.
    assert_eq!(StreamCommit::of("/v1/messages"), StreamCommit::MessageStop);
    assert_eq!(
        StreamCommit::of("/anthropic/v1/messages"),
        StreamCommit::MessageStop
    );
    assert_eq!(StreamCommit::of("/v1/chat/completions"), StreamCommit::Done);
    assert_eq!(StreamCommit::of("/v1/completions"), StreamCommit::Done);
    // The alias is not rewritten: the rank receives `stream: true` and
    // answers with the named lifecycle the front relays.
    let alias = parse_request("/anthropic/v1/messages", r#"{"stream":true}"#);
    let kept = buffer_unrelayed_stream(&alias).expect("no rewrite");
    assert!(kept.stream, "the alias keeps its stream flag");
    assert_eq!(kept.body, alias.body, "the alias body is untouched");
}

/// The commit rule for a named stream: only `message_stop` commits, and a
/// partial tail that could still become it is withheld rather than
/// published early.
#[test]
pub(super) fn the_anthropic_commit_is_message_stop_and_its_prefix_is_held() {
    let stop = b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    assert!(StreamCommit::MessageStop.closes(stop));
    assert!(!StreamCommit::MessageStop.closes(b"event: message_delta\ndata: {}\n\n"));
    assert!(!StreamCommit::Done.closes(stop));
    assert!(!StreamCommit::MessageStop.closes(SSE_DONE));
    // Every prefix of the terminal block is held; anything else is
    // published (a truncated non-terminal frame is not a success claim).
    for end in 0..stop.len() {
        assert!(
            StreamCommit::MessageStop.could_close(&stop[..end]),
            "a {end}-byte prefix of the terminal block must be held"
        );
    }
    assert!(!StreamCommit::MessageStop
        .could_close(b"event: message_start\ndata: {\"type\":\"message_start\"}".as_slice()));
    assert!(!StreamCommit::MessageStop.could_close(b"data: {}\n\n"));
    assert!(StreamCommit::Done.could_close(b"data: [DO"));
    assert!(!StreamCommit::Done.could_close(b"event: message_stop"));
}

/// A rank whose front stops reading must not park the world front forever
/// in a lane-body `write_all`. The lane socket carries a write-progress
/// bound, and a write that makes none is the typed error the dispatcher
/// turns into a world abort. Before this bound the world front's per-rank
/// thread and `dispatch_wave`'s join had no way out.
#[test]
pub(super) fn a_rank_that_stops_reading_turns_a_lane_write_into_a_typed_error() {
    use std::os::fd::AsRawFd;
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let port = listener.local_addr().unwrap().port();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        // Shrink the receive window so a multi-megabyte body cannot be
        // absorbed by the kernel before the writer makes progress.
        let rcvbuf: libc::c_int = 4096;
        // SAFETY: `stream` owns a live socket descriptor; `rcvbuf` is a
        // live `c_int` and the option value length passed is exactly its
        // size. `setsockopt` copies the value and retains no pointer.
        unsafe {
            libc::setsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                (&rcvbuf as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
        let _ = release_rx.recv_timeout(std::time::Duration::from_secs(10));
        drop(stream);
    });
    let request = Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: vec![b'x'; 32 << 20],
        stream: false,
    };
    let started = Instant::now();
    let result = send_wave_requests_with_timeout(
        port,
        &[request],
        1,
        std::time::Duration::from_millis(200),
    );
    let elapsed = started.elapsed();
    let _ = release_tx.send(());
    holder.join().expect("holder");
    let error = result.expect_err("a write that makes no progress must fail typed");
    assert!(error.contains("write to rank port"), "{error}");
    assert!(
        elapsed < std::time::Duration::from_secs(3),
        "the write bound must fire: {elapsed:?}"
    );
}

/// Every front cohort is tagged, including a one-lane one. Without the tag
/// the rank's single-request path forces `allow_hit = false` under a world,
/// so a lane every rank could restore ran a full prefill (the acceptance
/// replay's 26 `plan` misses: 22 warm-up + 4 measured one-lane cohorts).
/// A tagged lane reaches `take_queued_wave` and gets the per-lane
/// admission plan.
#[test]
pub(super) fn a_one_lane_wave_is_tagged_for_the_admission_plan() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rank");
    let port = listener.local_addr().unwrap().port();
    let (head_tx, head_rx) = std::sync::mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept one lane");
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        while find_header_end(&buf).is_none() {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let _ = head_tx.send(String::from_utf8_lossy(&buf).into_owned());
        // Answer nothing: the writer only needs the request on the wire.
        let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    });
    let request = || Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: b"{}".to_vec(),
        stream: false,
    };
    let streams =
        send_wave_requests_with_timeout(port, &[request()], 42, Duration::from_secs(2))
            .expect("a one-lane wave is written");
    assert_eq!(streams.len(), 1);
    let head = head_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the rank received the lane");
    reader.join().expect("reader");
    let lower = head.to_ascii_lowercase();
    assert!(lower.contains("x-ember-wave-id: 42"), "{head}");
    assert!(lower.contains("x-ember-wave-lane: 0"), "{head}");
    assert!(lower.contains("x-ember-wave-lanes: 1"), "{head}");
}

/// A chat-completions SSE body whose per-rank framing fields differ from a
/// sibling's by construction: keep-alive comments, the chunk `id`, the
/// `created` wall clock and the `ember` timing. The content token is the
/// only thing that should decide agreement.
pub(super) fn keepalive_body(comments: usize, id: &str, created: u64, ttft_ms: u64) -> String {
    let mut body = String::new();
    for _ in 0..comments {
        body.push_str(": keep-alive\n\n");
    }
    let chunk = |delta: serde_json::Value| {
        serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "ember": {
                "ttft_ms": ttft_ms,
                "itl_ms": ttft_ms / 2,
                "replay_seconds": 0.25,
            },
            "choices": [{"index": 0, "delta": delta}],
        })
        .to_string()
    };
    for delta in [
        serde_json::json!({"role": "assistant"}),
        serde_json::json!({"content": "hello"}),
        serde_json::json!({"content": "world"}),
    ] {
        body.push_str(&format!("data: {}\n\n", chunk(delta)));
    }
    body.push_str("data: [DONE]\n\n");
    body
}

/// Rank 0's stream: two keep-alive comments and rank 0's minted fields.
pub(super) const KEEPALIVE_STREAM_RANK0: &str = concat!(
    ": keep-alive\n\n",
    ": keep-alive\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"ember\":{\"ttft_ms\":11,\"itl_ms\":2,\"replay_seconds\":0.25},\
         \"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"ember\":{\"ttft_ms\":11,\"itl_ms\":2,\"replay_seconds\":0.25},\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000001,\"ember\":{\"ttft_ms\":11,\"itl_ms\":2,\"replay_seconds\":0.25},\
         \"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// Rank 1's stream: no keep-alive comment at all.
pub(super) const KEEPALIVE_STREAM_RANK1: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000002,\"ember\":{\"ttft_ms\":22,\"itl_ms\":3,\"replay_seconds\":0.5},\
         \"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000002,\"ember\":{\"ttft_ms\":22,\"itl_ms\":3,\"replay_seconds\":0.5},\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000002,\"ember\":{\"ttft_ms\":22,\"itl_ms\":3,\"replay_seconds\":0.5},\
         \"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// Rank 2's stream: three keep-alive comments.
pub(super) const KEEPALIVE_STREAM_RANK2: &str = concat!(
    ": keep-alive\n\n",
    ": keep-alive\n\n",
    ": keep-alive\n\n",
    "data: {\"id\":\"chatcmpl-ember-cc\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000003,\"ember\":{\"ttft_ms\":33,\"itl_ms\":4,\"replay_seconds\":0.75},\
         \"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-cc\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000003,\"ember\":{\"ttft_ms\":33,\"itl_ms\":4,\"replay_seconds\":0.75},\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-cc\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000003,\"ember\":{\"ttft_ms\":33,\"itl_ms\":4,\"replay_seconds\":0.75},\
         \"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// Rank 3's stream: one keep-alive comment.
pub(super) const KEEPALIVE_STREAM_RANK3: &str = concat!(
    ": keep-alive\n\n",
    "data: {\"id\":\"chatcmpl-ember-dd\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000004,\"ember\":{\"ttft_ms\":44,\"itl_ms\":5,\"replay_seconds\":1.0},\
         \"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-dd\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000004,\"ember\":{\"ttft_ms\":44,\"itl_ms\":5,\"replay_seconds\":1.0},\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-dd\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000004,\"ember\":{\"ttft_ms\":44,\"itl_ms\":5,\"replay_seconds\":1.0},\
         \"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// An SSE comment is not framing: the `: keep-alive` frames make every
/// ranked body undecodable today, so the comparator must drop them before
/// comparing and must still refuse `id:`/`retry:`/event-only blocks.
#[test]
pub(super) fn sse_comments_are_dropped_before_comparison() {
    let a = keepalive_body(2, "chatcmpl-ember-aa", 1_700_000_001, 12);
    let b = keepalive_body(0, "chatcmpl-ember-bb", 1_700_000_002, 34);
    assert_ne!(a.as_bytes(), b.as_bytes(), "raw framing must differ");
    assert_eq!(
        compare_bodies(a.as_bytes(), b.as_bytes()),
        BodyAgreement::Agree
    );
    assert!(bodies_agree(a.as_bytes(), b.as_bytes()));
    assert_eq!(first_divergence(a.as_bytes(), b.as_bytes()), "$");

    // A comment between a block's `data:` line and its blank line is also
    // dropped.
    let framed = ": keep-alive\ndata: {\"a\":1}\n\n";
    let plain = "data: {\"a\":1}\n\n";
    assert_eq!(
        compare_bodies(framed.as_bytes(), plain.as_bytes()),
        BodyAgreement::Agree
    );

    assert_eq!(
        decode_body(b": keep-alive\n\n"),
        Some(DecodedBody::Sse(Vec::new()))
    );
    assert_eq!(decode_body(b"id: 7\ndata: {}\n\n"), None);
    assert_eq!(decode_body(b"retry: 100\ndata: {}\n\n"), None);
    assert_eq!(decode_body(b"event: ping\n\n"), None);

    // The Ollama keep-alive is a blank line (`NDJSON_KEEPALIVE_FRAME`):
    // NDJSON skips blank lines, so extra keep-alives are not a difference.
    assert_eq!(
        compare_bodies(
            b"{\"response\":\"hi\"}\n\n\n{\"done\":true}\n",
            b"{\"response\":\"hi\"}\n{\"done\":true}\n"
        ),
        BodyAgreement::Agree
    );
    // A blank body against a body with content is a content difference,
    // not an unverifiable pair.
    assert_eq!(
        compare_bodies(b"\n", b"{\"done\":true}"),
        BodyAgreement::Disagree
    );

    let other = keepalive_body(2, "chatcmpl-ember-aa", 1_700_000_001, 12)
        .replace("\"hello\"", "\"bye\"");
    assert_eq!(
        compare_bodies(a.as_bytes(), other.as_bytes()),
        BodyAgreement::Disagree
    );
}

/// The Engram warm is process-wide progress, and each rank front samples
/// it on its own thread. Four `/health` bodies whose `engram_warm` objects
/// differ (including a state that moved between polls) must agree; a
/// different `status` is still a real difference.
#[test]
pub(super) fn engram_warm_progress_is_rank_local() {
    let health = |status: &str, state: &str, resident: u64, total: u64| {
        format!(
            "{{\"status\":\"{status}\",\"engram_warm\":{{\"state\":\"{state}\",\
                 \"resident_bytes\":{resident},\"total_bytes\":{total}}}}}"
        )
    };
    let rank0 = health("ok", "warming", 1 << 30, 183 << 30);
    let rank1 = health("ok", "warming", (1 << 30) + 4096, 183 << 30);
    let rank2 = health("ok", "done", 183 << 30, 183 << 30);
    let rank3 = health("ok", "off", 0, 183 << 30);
    for (rank, body) in [(1, &rank1), (2, &rank2), (3, &rank3)] {
        assert!(
            bodies_agree(rank0.as_bytes(), body.as_bytes()),
            "rank {rank}'s warm progress must not abort the world"
        );
    }
    let unhealthy = health("unavailable", "off", 0, 183 << 30);
    assert!(!bodies_agree(rank0.as_bytes(), unhealthy.as_bytes()));
    let wrong_total = health("ok", "warming", 1 << 30, 182 << 30);
    assert!(
        !bodies_agree(rank0.as_bytes(), wrong_total.as_bytes()),
        "a different planned total is a real divergence"
    );
}

/// Four ranks win their initial wave while every rank's stream carries a
/// different number of keep-alive comments and different minted fields.
/// Rank 0's body, comments included, is relayed and committed.
#[test]
pub(super) fn a_four_rank_wave_with_keepalives_publishes_and_keeps_the_world_up() {
    let ports = [
        streaming_rank(KEEPALIVE_STREAM_RANK0, "aa").0,
        streaming_rank(KEEPALIVE_STREAM_RANK1, "aa").0,
        streaming_rank(KEEPALIVE_STREAM_RANK2, "aa").0,
        streaming_rank(KEEPALIVE_STREAM_RANK3, "aa").0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let (wave, mut clients) = streaming_wave_clients(1);
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let response = read_client(clients.pop().expect("one client"));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains("\"content\":\"hello\""), "{response}");
    assert!(response.contains(": keep-alive"), "{response}");
    assert_eq!(response.matches("data: [DONE]").count(), 1, "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A continuous join whose ranks differ only in keep-alive comments and
/// minted fields publishes and keeps serving.
#[test]
pub(super) fn a_continuous_join_with_keepalives_keeps_serving() {
    let (port0, _) = streaming_rank(KEEPALIVE_STREAM_RANK0, "aa");
    let (port1, _) = streaming_rank(KEEPALIVE_STREAM_RANK3, "aa");
    let ports = [port0, port1];
    let world = continuous_running_world(1);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(2, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, mut clients) = streaming_wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.pop().expect("one client"));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains("\"content\":\"hello\""), "{response}");
    assert_eq!(response.matches("data: [DONE]").count(), 1, "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A body with no decoded form is not a content difference: the record
/// witness still runs, agrees, and the lane gets one typed 502 without
/// publishing either body. The world stays up.
#[test]
pub(super) fn an_undecodable_body_keeps_the_world_up_when_the_record_agrees() {
    let ports = [
        fake_rank("opaque answer aa", "aa"),
        fake_rank("opaque answer bb", "aa"),
    ];
    let (response, world) = drive_request(&ports, "/v1/completions", "{\"prompt\":\"hi\"}");
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(text.contains("rank_world_unverified"), "{text}");
    assert!(!text.contains("opaque answer"), "{text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The completion record is a real difference: an opaque body whose ranks
/// still abort on a mixed digest aborts the world.
#[test]
pub(super) fn an_undecodable_body_with_a_different_record_still_aborts() {
    let ports = [
        fake_rank("opaque answer aa", "aa"),
        fake_rank("opaque answer bb", "bb"),
    ];
    let (response, world) = drive_request(&ports, "/v1/completions", "{\"prompt\":\"hi\"}");
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(world.abort_reason().is_some());
}

/// A per-rank response header (`x-request-id`) is not part of the body
/// comparison: event streams compare the status line, the content type and
/// the decoded body only.
#[test]
pub(super) fn a_rank_header_is_not_a_body_difference() {
    let raw = |request_id: &str, content: &str| {
        let chunk = serde_json::json!({
            "id": "chatcmpl-ember-aa",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000u64,
            "choices": [{"index": 0, "delta": {"content": content}}],
        });
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                 x-request-id: {request_id}\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body.as_bytes());
        raw
    };
    let first = parse_response(raw("chatcmpl-ember-aa", "hello")).expect("rank 0");
    let other = parse_response(raw("chatcmpl-ember-bb", "hello")).expect("rank 1");
    assert!(
        stream_responses_agree(&first, &other),
        "a per-rank header must not make the bodies disagree"
    );
    let differs = parse_response(raw("chatcmpl-ember-aa", "bye")).expect("rank 1");
    assert!(!stream_responses_agree(&first, &differs));
}

/// A terminal error frame is compared by its decoded content: measurement
/// fields are normalised, free text is compared exactly.
#[test]
pub(super) fn a_terminal_error_frame_is_compared_by_its_decoded_content() {
    let frame = |message: &str, retry_ms: u64| {
        let value = serde_json::json!({
            "error": {
                "message": message,
                "code": "internal_error",
                "retry_ms": retry_ms,
            }
        });
        format!("data: {value}\n\n")
    };
    let base = frame("internal server error", 120);
    let retried = frame("internal server error", 180);
    assert_eq!(
        compare_bodies(base.as_bytes(), retried.as_bytes()),
        BodyAgreement::Agree,
        "a measurement suffix inside the terminal frame is normalised"
    );
    let other_message = frame("upstream timeout", 120);
    assert_eq!(
        compare_bodies(base.as_bytes(), other_message.as_bytes()),
        BodyAgreement::Disagree
    );
    let stamped = |id: &str| frame(&format!("failed for {id}"), 120);
    assert_eq!(
        compare_bodies(
            stamped("chatcmpl-ember-aa").as_bytes(),
            stamped("chatcmpl-ember-bb").as_bytes()
        ),
        BodyAgreement::Disagree,
        "free text is compared exactly; the front stamp makes the frames equal"
    );
}

/// A stream the comparator cannot decode: a different content token plus a
/// `data:` payload that is not JSON. `decode_sse` refuses the block, so the
/// lane is `Undecodable` rather than a proven difference.
pub(super) const UNVERIFIABLE_SSE_FRAMES: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-bb\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"bye\"}}]}\n\n",
    "data: {this is not json}\n\n",
    "data: [DONE]\n\n",
);

/// A mixed wave (`stream:false` + `stream:true`) shares one wave, and a
/// per-lane 500 on the buffered sibling skips the wave-wide record
/// witness. The streamed lane's body is then unprovable: it must end in
/// the typed terminal frame, never `[DONE]`, and the world must stay up.
#[test]
pub(super) fn a_mixed_wave_with_an_unverified_stream_does_not_commit_done() {
    let ports = [
        mixed_wave_rank(SSE_FRAMES, "aa", true),
        mixed_wave_rank(UNVERIFIABLE_SSE_FRAMES, "aa", true),
    ];
    let (mut wave, mut clients) = wave_clients(1);
    let (stream_wave, stream_clients) = streaming_wave_clients(1);
    wave.extend(stream_wave);
    clients.extend(stream_clients);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("mixed wave");

    let buffered = read_client(clients.remove(0));
    assert!(buffered.starts_with("HTTP/1.1 500"), "{buffered}");
    assert!(buffered.contains("sampler_refused"), "{buffered}");
    let streamed = read_client(clients.remove(0));
    assert!(
        streamed.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{streamed}"
    );
    assert!(streamed.contains("\"content\":\"hello\""), "{streamed}");
    assert_one_terminal_error_frame(&streamed);
    assert!(streamed.contains("rank_world_unverified"), "{streamed}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The same mixed wave with every lane 200 runs the wave-wide witness. When
/// it runs and agrees, the unprovable started lane may commit `[DONE]`:
/// the record proves the committed token rows, which is the whole point of
/// tracking whether the witness ran.
#[test]
pub(super) fn a_mixed_wave_commits_an_unverified_stream_when_the_record_agrees() {
    let ports = [
        mixed_wave_rank(SSE_FRAMES, "aa", false),
        mixed_wave_rank(UNVERIFIABLE_SSE_FRAMES, "aa", false),
    ];
    let (mut wave, mut clients) = wave_clients(1);
    let (stream_wave, stream_clients) = streaming_wave_clients(1);
    wave.extend(stream_wave);
    clients.extend(stream_clients);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("mixed wave");

    let buffered = read_client(clients.remove(0));
    assert!(buffered.starts_with("HTTP/1.1 200 OK"), "{buffered}");
    assert!(buffered.ends_with("{\"lane\":0}"), "{buffered}");
    let streamed = read_client(clients.remove(0));
    assert!(
        streamed.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{streamed}"
    );
    assert_eq!(streamed.matches("data: [DONE]").count(), 1, "{streamed}");
    assert!(
        !streamed.contains("data: {\"error\""),
        "the witness agreed, so no terminal frame: {streamed}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A continuous join cohort has no pre-publish witness (its per-lane record
/// is read only when a decoded difference needs classifying). A started
/// lane whose body cannot be decoded must fail typed, not commit `[DONE]`;
/// the world stays up.
#[test]
pub(super) fn a_continuous_join_with_an_unverified_stream_does_not_commit_done() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(UNVERIFIABLE_SSE_FRAMES, "aa");
    let world = continuous_running_world(1);
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(1);
    assert_eq!(
        admission.announce_cohort(2, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join");
    let streamed = read_client(clients.into_iter().next().unwrap());
    assert!(
        streamed.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{streamed}"
    );
    assert!(streamed.contains("\"content\":\"hello\""), "{streamed}");
    assert_one_terminal_error_frame(&streamed);
    assert!(streamed.contains("rank_world_unverified"), "{streamed}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// An initial cohort's witness is its own lane records. When every rank
/// reports the same record, an undecodable started lane may commit
/// `[DONE]`: the committed rows are proven even though the body is not
/// decodable.
#[test]
pub(super) fn a_continuous_initial_stream_commits_on_the_cohort_witness() {
    let (port0, counts0) = rows_streaming_rank(SSE_FRAMES, &[1, 2, 3], "aa");
    let (port1, counts1) = rows_streaming_rank(UNVERIFIABLE_SSE_FRAMES, &[1, 2, 3], "aa");
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(1);
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    dispatch_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous initial");
    let streamed = read_client(clients.into_iter().next().unwrap());
    assert!(
        streamed.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{streamed}"
    );
    assert_eq!(streamed.matches("data: [DONE]").count(), 1, "{streamed}");
    assert!(
        !streamed.contains("data: {\"error\""),
        "the initial cohort witness agreed, so no terminal frame: {streamed}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    for (rank, counts) in [counts0, counts1].iter().enumerate() {
        assert_eq!(
            counts.cohort_reads.load(Ordering::SeqCst),
            1,
            "rank {rank} must answer exactly one cohort witness read"
        );
        assert_eq!(
            counts.records.load(Ordering::SeqCst),
            0,
            "rank {rank} must not read the moving whole-table digest"
        );
    }
}

/// A join that advances the whole table between the initial cohort and the
/// read cannot rescue it: the ranks answer the same `/internal/record`
/// digest, but rank 1's own lane record differs, so the stream gets one
/// terminal error frame, no `[DONE]`, and the world aborts.
#[test]
pub(super) fn a_continuous_initial_stream_aborts_on_a_divergent_cohort_record() {
    let (port0, _) = rows_streaming_rank(SSE_FRAMES, &[1, 2, 3], "aa");
    let (port1, _) = rows_streaming_rank(SSE_FRAMES, &[1, 2, 4], "aa");
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(1);
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    dispatch_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous initial");
    let streamed = read_client(clients.into_iter().next().unwrap());
    assert!(
        streamed.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{streamed}"
    );
    assert_one_terminal_error_frame(&streamed);
    assert!(streamed.contains("rank_world_disagrees"), "{streamed}");
    assert!(
        !streamed.contains("data: [DONE]"),
        "a cohort whose records differ must not commit: {streamed}"
    );
    let reason = world
        .abort_reason()
        .expect("a divergent cohort record must abort the world");
    assert!(reason.contains("rank 1"), "{reason}");
    assert!(reason.contains("cohort lane record"), "{reason}");
}

/// A proven difference wins over a remembered undecodable body in the same
/// lane, whatever the rank order: an undecodable rank never masks a
/// decodable divergence behind it.
#[test]
pub(super) fn a_proven_difference_wins_over_an_undecodable_sibling() {
    let raw = |content: &str, malformed: bool| {
        let chunk = serde_json::json!({
            "id": "chatcmpl-ember-aa",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000u64,
            "choices": [{"index": 0, "delta": {"content": content}}],
        });
        let malformed = if malformed {
            "data: {this is not json}\n\n"
        } else {
            ""
        };
        let body = format!("data: {chunk}\n\n{malformed}data: [DONE]\n\n");
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body.as_bytes());
        raw
    };
    let first = parse_response(raw("hello", false)).expect("rank 0");
    let differs = parse_response(raw("bye", false)).expect("rank 1");
    let undecodable = parse_response(raw("bye", true)).expect("rank 1");
    assert!(
        matches!(
            compare_lane(&first, [(1, &undecodable), (2, &differs)], true),
            LaneComparison::Differs { ref ranks }
                if ranks.len() == 1 && ranks[0].0 == 2
        ),
        "a decodable difference after an undecodable rank still wins"
    );
    assert!(
        matches!(
            compare_lane(&first, [(1, &differs), (2, &undecodable)], true),
            LaneComparison::Differs { ref ranks }
                if ranks.len() == 1 && ranks[0].0 == 1
        ),
        "a decodable difference before an undecodable rank wins"
    );
    assert!(
        matches!(
            compare_lane(&first, [(1, &undecodable)], true),
            LaneComparison::Undecodable { rank: 1, .. }
        ),
        "only an undecodable sibling leaves the lane unverified"
    );
}

/// The front's own share of the pre-stamp leg, from the same arithmetic the
/// `[ front ]` line reports: the longest and the shortest lane wait, both
/// measured to the cohort's dispatch instant.
#[test]
pub(super) fn front_hold_reports_the_longest_and_shortest_lane_wait() {
    let dispatch_at = Instant::now();
    let first = dispatch_at - std::time::Duration::from_millis(40);
    let second = dispatch_at - std::time::Duration::from_millis(7);
    let hold = front_hold([first, second], dispatch_at).expect("two lanes");
    assert_eq!(hold.oldest_us, 40_000);
    assert_eq!(hold.newest_us, 7_000);
    assert_eq!(
        front_hold(std::iter::empty(), dispatch_at),
        None,
        "an empty cohort has no head to wait on"
    );
}

/// Holds every mock rank's answer until the test releases it, so a second
/// cohort can be sent while the first cohort's answers are still withheld.
#[derive(Default)]
pub(super) struct AnswerGate {
    pub(super) open: std::sync::Mutex<bool>,
    pub(super) opened: std::sync::Condvar,
}

impl AnswerGate {
    /// Block until [`Self::release`] or the test's own timeout. The timeout
    /// only keeps a failed assertion from leaking a writer thread forever.
    pub(super) fn wait(&self) {
        let deadline = Instant::now() + std::time::Duration::from_secs(20);
        let mut open = self.open.lock().unwrap();
        while !*open {
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            open = self.opened.wait_timeout(open, deadline - now).unwrap().0;
        }
    }

    pub(super) fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

/// Releases the gate even when an assertion below panics, so the client
/// threads finish instead of waiting out [`AnswerGate::wait`].
pub(super) struct ReleaseOnDrop(Arc<AnswerGate>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// A mock rank for the front-leg test: every connection is served on its
/// own thread (the production front accepts concurrently), each request's
/// body completion is recorded, and `/internal/*` answers 404 so a
/// continuous cohort keeps body/status agreement instead of aborting on a
/// witness this mock cannot produce. A generation request's answer is
/// withheld behind `gate`; the arrival is recorded before that wait.
pub(super) fn holding_rank(arrivals: Arc<std::sync::Mutex<Vec<Instant>>>, gate: Arc<AnswerGate>) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind holding rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let arrivals = Arc::clone(&arrivals);
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                let header_end = loop {
                    if let Some(pos) = find_header_end(&buf) {
                        break pos;
                    }
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break buf.len(),
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                };
                let head =
                    String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
                let length: usize = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                let mut have = buf.len().saturating_sub(header_end + 4);
                while have < length {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => have += n,
                    }
                }
                let path = head
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("");
                if path.starts_with("/internal/") {
                    let body = "{\"error\":\"none\"}";
                    let response = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    return;
                }
                arrivals.lock().unwrap().push(Instant::now());
                gate.wait();
                let body = "{\"ok\":true}";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            });
        }
    });
    port
}

/// The production continuous front's pre-stamp leg is bounded under
/// concurrency: four 128 KiB bodies sent together reach the ranks within
/// the bound, and a second cohort sent while the first cohort's answers are
/// still withheld reaches every rank without waiting for those answers.
///
/// The leg measured here starts when the front has the request's head block
/// ([`Incoming::head_at`]; accept and the header read are before it):
/// whole-body read → cohort gather → `announce_cohort` → fan-out write. The
/// bounds are hang detectors — a front that waited for one cohort's rank
/// answers before dispatching the next fails the second cohort's wait — not
/// a microsecond regression check.
#[test]
pub(super) fn a_concurrent_cohorts_pre_stamp_leg_is_bounded() {
    const BOUND: std::time::Duration = std::time::Duration::from_millis(250);
    let arrivals: Arc<std::sync::Mutex<Vec<Instant>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let gate = Arc::new(AnswerGate::default());
    let _release = ReleaseOnDrop(Arc::clone(&gate));
    let ports: Vec<u16> = (0..4)
        .map(|_| holding_rank(Arc::clone(&arrivals), Arc::clone(&gate)))
        .collect();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let front_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_continuous(
            listener,
            ports,
            front_world,
            32,
            32,
            std::time::Duration::from_millis(2),
            64,
        )
    });
    // The mock ranks cannot drive the admission board, so this thread is
    // the world side of the protocol: it enters every announced initial
    // wave on all ranks and keeps a live lane advertised. That is the state
    // a served world is in while a cohort's answers are outstanding.
    let driver_world = Arc::clone(&world);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let driver_stop = Arc::clone(&stop);
    let driver = std::thread::spawn(move || {
        while !driver_stop.load(Ordering::SeqCst) {
            let admission = driver_world.admission();
            if let Some(wave) = admission.outstanding_initial() {
                std::thread::scope(|scope| {
                    for rank in 0..4 {
                        let world = Arc::clone(&driver_world);
                        scope.spawn(move || {
                            let _ = world.admission().enter_wave(rank, wave);
                        });
                    }
                });
                for rank in 0..4 {
                    admission.set_live(rank, 1);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    let post = |body_bytes: usize| {
        let raw = {
            let body = format!("{{\"prompt\":\"{}\"}}", "x".repeat(body_bytes));
            format!(
                "POST /v1/completions HTTP/1.1\r\nHost: test\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        };
        std::thread::spawn(move || {
            let mut client = TcpStream::connect(address).expect("client connects");
            client
                .set_read_timeout(Some(std::time::Duration::from_secs(20)))
                .expect("read timeout");
            let sent = Instant::now();
            client.write_all(raw.as_bytes()).expect("client sends");
            let mut response = Vec::new();
            let _ = client.read_to_end(&mut response);
            (sent, Instant::now(), response)
        })
    };
    let wait_for = |want: usize| {
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let have = arrivals.lock().unwrap().len();
            if have >= want {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "only {have} lane(s) reached a rank in 10 s; the front held a cohort \
                     behind the outstanding one"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let first: Vec<_> = (0..4).map(|_| post(128 * 1024)).collect();
    wait_for(16);
    let second: Vec<_> = (0..4).map(|_| post(128 * 1024)).collect();
    wait_for(32);
    let mut got = arrivals.lock().unwrap().clone();
    got.sort();
    assert_eq!(got.len(), 32, "two cohorts of four lanes over four ranks");
    // Every second-cohort lane reached its rank before any first-cohort
    // answer was released, i.e. while those answers were still outstanding.
    let release_at = Instant::now();
    gate.release();
    let first_done: Vec<_> = first
        .into_iter()
        .map(|handle| handle.join().expect("client thread"))
        .collect();
    let second_done: Vec<_> = second
        .into_iter()
        .map(|handle| handle.join().expect("client thread"))
        .collect();
    let first_sent = first_done
        .iter()
        .map(|(sent, _, _)| *sent)
        .min()
        .expect("four clients");
    let second_sent = second_done
        .iter()
        .map(|(sent, _, _)| *sent)
        .min()
        .expect("four clients");
    let first_finished = first_done
        .iter()
        .map(|(_, finished, _)| *finished)
        .min()
        .expect("four clients");
    assert!(
        got[16..].iter().all(|at| *at < release_at),
        "the second cohort's arrivals were not all before the first cohort's answers \
             were released"
    );
    assert!(
        first_finished > release_at,
        "a first-cohort answer was read before the gate opened"
    );
    for at in &got[16..] {
        assert!(
            *at < first_finished,
            "a second-cohort lane reached a rank after the first cohort's answer was read"
        );
    }
    for (sent, cohort_arrivals) in [(first_sent, &got[..16]), (second_sent, &got[16..])] {
        for at in cohort_arrivals {
            assert!(
                at.duration_since(sent) < BOUND,
                "a lane reached a rank {} us after its cohort's send (bound {} us); \
                     the front's pre-stamp leg serialised",
                at.duration_since(sent).as_micros(),
                BOUND.as_micros()
            );
        }
    }
    // The untraced front publishes rank 0's response bytes unchanged.
    for (_, _, response) in first_done.iter().chain(second_done.iter()) {
        assert!(
            response.starts_with(b"HTTP/1.1 200") && response.ends_with(b"{\"ok\":true}"),
            "the default path changed the response bytes: {}",
            String::from_utf8_lossy(response)
        );
    }
    stop.store(true, Ordering::SeqCst);
    driver.join().expect("driver thread");
    world.abort(0, "front-leg test complete");
    let _ = front.join();
}

/// The release gate for [`held_streaming_rank`]'s slow lane.
#[derive(Default)]
pub(super) struct HeldRelease {
    pub(super) released: std::sync::Mutex<bool>,
    pub(super) signal: std::sync::Condvar,
}

impl HeldRelease {
    pub(super) fn release(&self) {
        *self.released.lock().expect("release") = true;
        self.signal.notify_all();
    }

    pub(super) fn wait(&self) {
        let mut released = self.released.lock().expect("release");
        while !*released {
            released = self.signal.wait(released).expect("release wait");
        }
    }
}

/// A fake rank for the completion-gate regression: each lane's SSE stream is
/// served on its own thread, so lane 0 can close while lane 1 is still held.
/// `/internal/lane` answers one constant record for any stamp and
/// `/internal/record` one constant table digest, so the front has a witness
/// to read; the timing under test is the front's publish, not the record.
pub(super) fn held_streaming_rank(digest: &'static str, release: Arc<HeldRelease>) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind held rank");
    let port = listener.local_addr().unwrap().port();
    let shared = Arc::clone(&release);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let release = Arc::clone(&shared);
            std::thread::spawn(move || {
                let head = read_fake_head(&mut stream);
                let mut line = head.lines().next().unwrap_or("").split_whitespace();
                let _method = line.next().unwrap_or("");
                let path = line.next().unwrap_or("");
                if path == "/internal/record" {
                    let payload = format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}");
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    return;
                }
                if path.starts_with("/internal/lane") {
                    let payload = if path.contains("stamps=") {
                        serde_json::json!({
                            "lanes": 1,
                            "exact": true,
                            "digest": digest,
                        })
                        .to_string()
                    } else {
                        serde_json::json!({
                            "digest": digest,
                            "tokens": 1,
                            "usage": 1,
                            "exact": true,
                        })
                        .to_string()
                    };
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    return;
                }
                let lane = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                let mark = SSE_FRAMES
                    .find("data: [DONE]")
                    .expect("the frames end in the sentinel");
                let hold = if lane == 0 { 0 } else { mark };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Cache-Control: no-cache\r\nConnection: close\r\n\r\n{}",
                    &SSE_FRAMES[..hold]
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                if lane != 0 {
                    release.wait();
                }
                let _ = stream.write_all(&SSE_FRAMES.as_bytes()[hold..]);
                let _ = stream.shutdown(std::net::Shutdown::Write);
            });
        }
    });
    port
}

/// A lane that finishes must commit its own `[DONE]`, not wait for a slower
/// sibling's stream: the C4 median turn's client−server decode gap is the
/// front joining every lane before it publishes any commit block
/// .
///
/// Lane 0's stream ends at once; lane 1's `[DONE]` is held by the fake rank
/// until this test releases it. The assertion is taken while lane 1 is
/// still open: lane 0's sink must already carry its sentinel.
#[test]
pub(super) fn a_finished_lane_commits_before_a_slower_sibling_closes() {
    let release = Arc::new(HeldRelease::default());
    let port0 = held_streaming_rank("aa", Arc::clone(&release));
    let port1 = held_streaming_rank("aa", Arc::clone(&release));
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, sinks) = {
        let mut wave = Vec::new();
        let mut sinks = Vec::new();
        for _ in 0..2 {
            let (incoming, sink) = streaming_incoming();
            wave.push(incoming);
            sinks.push(sink);
        }
        (wave, sinks)
    };
    let slow = Arc::clone(&release);
    let dispatch_world = Arc::clone(&world);
    let dispatch_admission = Arc::clone(&admission);
    let dispatch = std::thread::spawn(move || {
        dispatch_wave_continuous(
            wave,
            &[port0, port1],
            &dispatch_world,
            &dispatch_admission,
            1,
            crate::continuous::CohortKind::Initial,
        )
    });
    // Wait until lane 0's content has been forwarded, then give the front
    // longer than any plausible local write takes. Before the fix the front
    // is still waiting on lane 1 here.
    let deadline = Instant::now() + Duration::from_secs(3);
    while !sinks[0].bytes().windows(9).any(|w| w == b"\"content\"") {
        assert!(Instant::now() < deadline, "lane 0 forwarded no content");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(150));
    let early = sinks[0].bytes();
    assert!(
        early
            .windows(b"data: [DONE]".len())
            .any(|w| w == b"data: [DONE]"),
        "lane 0's commit waited for its slower sibling: {}",
        String::from_utf8_lossy(&early)
    );
    slow.release();
    assert!(dispatch.join().expect("dispatch thread").is_ok());
    let late = sinks[1].bytes();
    assert!(
        late.windows(b"data: [DONE]".len())
            .any(|w| w == b"data: [DONE]"),
        "lane 1 never committed: {}",
        String::from_utf8_lossy(&late)
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A rank for the cohort-witness concurrency test: generation requests answer
/// `frames`, and every `/internal/lane` answer waits until two distinct lane
/// stamps have been asked for. Two lanes must be deciding at once to release
/// the gate; a front that decides one lane at a time parks the first lane until
/// the gate gives up.
pub(super) fn gated_cohort_rank(
    frames: &'static str,
    digest: &'static str,
    gate: Arc<(Mutex<std::collections::HashSet<String>>, std::sync::Condvar)>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind gated cohort rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let head = read_fake_head(&mut stream);
                let mut line = head.lines().next().unwrap_or("").split_whitespace();
                let _ = line.next();
                let path = line.next().unwrap_or("");
                let (status, payload) = if path == "/internal/record" {
                    (
                        "200 OK",
                        format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                    )
                } else if path.starts_with("/internal/lane") {
                    let stamps = path
                        .split_once("stamps=")
                        .map(|(_, rest)| rest)
                        .unwrap_or("");
                    let lanes = if stamps.is_empty() {
                        0
                    } else {
                        stamps.split(',').count()
                    };
                    let stamp = stamps.split(',').next().unwrap_or("");
                    let (lock, cvar) = &*gate;
                    let mut seen = lock.lock().unwrap();
                    seen.insert(stamp.to_string());
                    cvar.notify_all();
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while seen.len() < 2 {
                        let left = deadline.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            break;
                        }
                        let (next, _) = cvar.wait_timeout(seen, left).unwrap();
                        seen = next;
                    }
                    let together = seen.len() >= 2;
                    drop(seen);
                    if together {
                        (
                            "200 OK",
                            serde_json::json!({
                                "lanes": lanes,
                                "exact": true,
                                "digest": digest,
                            })
                            .to_string(),
                        )
                    } else {
                        (
                            "503 Service Unavailable",
                            "{\"error\":\"the front decided the lanes one at a time\"}".to_string(),
                        )
                    }
                } else {
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                             Cache-Control: no-cache\r\nConnection: close\r\n\r\n{frames}"
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                    return;
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
            });
        }
    });
    port
}

/// Each lane reads its own cohort witness on its own thread. The gate holds
/// every `/internal/lane` answer for two distinct lane stamps, so the test
/// passes only when the two finished lanes are deciding at the same time; the
/// old dispatcher decided them one after another and parked the first lane
/// until the gate's 503.
#[test]
pub(super) fn a_finished_lane_reads_its_cohort_witness_before_its_slower_sibling_commits() {
    let gate = Arc::new((
        Mutex::new(std::collections::HashSet::<String>::new()),
        std::sync::Condvar::new(),
    ));
    let ports = [
        gated_cohort_rank(SSE_FRAMES, "aa", Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", Arc::clone(&gate)),
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = streaming_wave_clients(2);
    let start = Instant::now();
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous initial");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    for response in &responses {
        assert!(
            response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
            "{response}"
        );
        assert_eq!(
            response.matches("data: [DONE]").count(),
            1,
            "each lane commits once: {response}"
        );
    }
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "the front decided the lanes one at a time: {:?}",
        start.elapsed()
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}
