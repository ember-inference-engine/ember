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
pub(super) fn ollama_streaming_routes_stay_on_the_buffered_path() {
    const FIXED: &str = "{\"object\":\"buffered\",\"choices\":[{\"text\":\" OK\"}]}";
    const STREAMING: &str = r#"{"stream":true,"stream_options":{"include_usage":true}}"#;
    for route in ["/api/chat", "/api/generate"] {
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
            stream: ClientStream::tcp(server, false),
            request: Request {
                method: "POST".into(),
                path: "/api/chat".into(),
                headers: Vec::new(),
                body: STREAMING.as_bytes().to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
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
pub(super) fn the_openai_and_anthropic_sse_routes_relay_stream() {
    let routes = [
        ("/v1/chat/completions", true),
        ("/v1/completions", true),
        ("/v1/responses", true),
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
    assert_eq!(StreamCommit::of("/v1/responses"), StreamCommit::Responses);
    // The alias is not rewritten: the rank receives `stream: true` and
    // answers with the named lifecycle the front relays.
    let alias = parse_request("/anthropic/v1/messages", r#"{"stream":true}"#);
    assert!(
        buffer_unrelayed_stream(&alias)
            .expect("no rewrite")
            .is_none(),
        "the alias keeps its original request and body"
    );
    assert!(alias.stream, "the alias keeps its stream flag");
}

#[test]
fn responses_holds_dispatchable_suffix_and_partial_terminals() {
    let commit = StreamCommit::Responses;
    for (name, terminal) in [
        ("response.completed", true),
        ("response.incomplete", true),
        ("response.failed", true),
        ("response.function_call_arguments.done", false),
        ("response.output_item.done", false),
    ] {
        let block = format!("event: {name}\ndata: {{}}\n\n");
        assert_eq!(commit.closes(block.as_bytes()), terminal);
        assert!(commit.begins_hold(block.as_bytes()));
        for end in 0..block.len() {
            assert!(
                commit.could_close(&block.as_bytes()[..end]),
                "{name}: {end}"
            );
        }
    }
    let delta = b"event: response.function_call_arguments.delta\ndata: {}\n\n";
    assert!(!commit.begins_hold(delta));
    assert!(!commit.could_close(delta));
}

fn responses_tool_sse(arguments: &str) -> String {
    use crate::protocols::{ResponsesStatus, ResponsesStream, ResponsesToolChoice};
    let mut state = ResponsesStream::new(
        "resp-ember-123",
        7,
        "m",
        serde_json::json!({}),
        true,
        ResponsesToolChoice::Auto,
    );
    let mut frames = state.begin_function("call_first", "lookup");
    frames.extend(state.function_delta(0, r#"{"city":"#));
    frames.extend(state.function_delta(0, arguments));
    frames.extend(state.end_function(0));
    // The second call follows an already dispatchable item. Holding just the
    // done frames and relaying these later deltas would reorder the sequence.
    frames.extend(state.begin_function("call_second", "next"));
    frames.extend(state.function_delta(1, "{}"));
    frames.extend(state.end_function(1));
    frames.extend(state.finish(ResponsesStatus::Completed, None, None));
    String::from_utf8(render_frames(&frames)).unwrap()
}

#[test]
fn four_rank_responses_streams_arguments_before_world_verdict() {
    use std::io::BufRead;

    let rank0_frames: Arc<str> = responses_tool_sse(r#""Paris"}"#).into();
    let early_end = rank0_frames
        .find("event: response.function_call_arguments.done")
        .unwrap();
    for mismatch in [false, true] {
        let ready = Arc::new(AnswerGate::default());
        ready.release();
        let held = Arc::new(AnswerGate::default());
        let (started, signals) = std::sync::mpsc::channel();
        let ports: [u16; 4] = std::array::from_fn(|rank| {
            let frames = if mismatch && rank == 3 {
                Arc::from(responses_tool_sse(r#""Rome"}"#))
            } else {
                Arc::clone(&rank0_frames)
            };
            let gate = if rank == 3 { &held } else { &ready };
            gated_streaming_rank(frames, "aa", None, Arc::clone(gate), started.clone())
        });
        let world = RankWorld::new(world_gpus(4)).unwrap();
        let (mut wave, mut clients) = streaming_wave_clients_for(1, "/v1/responses");
        wave[0].request.body = br#"{"input":"weather","stream":true,"tools":[{"type":"function","name":"lookup"},{"type":"function","name":"next"}]}"#.to_vec();
        let client = clients.pop().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = std::io::BufReader::new(client);
        std::thread::scope(|scope| {
            let dispatch = scope.spawn(|| dispatch_wave(wave, &ports, &world));
            let _release = ReleaseOnDrop(Arc::clone(&held));
            for _ in &ports {
                signals
                    .recv_timeout(Duration::from_secs(5))
                    .expect("all ranks started");
            }
            let mut header = String::new();
            while !header.ends_with("\r\n\r\n") {
                assert_ne!(
                    reader.read_line(&mut header).unwrap(),
                    0,
                    "missing SSE header"
                );
            }
            assert!(header.starts_with("HTTP/1.1 200"));
            assert!(header.to_ascii_lowercase().contains("text/event-stream"));
            let mut early = vec![0; early_end];
            reader
                .read_exact(&mut early)
                .expect("live argument deltas while rank 3 is held");
            assert_eq!(&early, &rank0_frames.as_bytes()[..early_end]);
            held.release();
            let mut tail = String::new();
            reader.read_to_string(&mut tail).unwrap();
            dispatch.join().unwrap().unwrap();
            if mismatch {
                assert!(
                    !tail.contains("response.function_call_arguments.done"),
                    "{tail}"
                );
                assert!(!tail.contains("response.output_item.done"), "{tail}");
                assert!(!tail.contains("response.completed"), "{tail}");
                assert!(tail.starts_with("event: error\n"), "{tail}");
                assert_eq!(tail.matches("event: ").count(), 1, "{tail}");
                let data = tail.lines().nth(1).unwrap().strip_prefix("data: ").unwrap();
                let error: serde_json::Value = serde_json::from_str(data).unwrap();
                assert_eq!(error["type"], "error");
                assert_eq!(error["code"], "rank_world_disagrees");
                assert_eq!(error["sequence_number"], 5);
            } else {
                assert_eq!(tail, rank0_frames[early_end..]);
                assert!(world.abort_reason().is_none());
            }
        });
    }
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
    // Set the receive window before connect so the accepted socket cannot
    // absorb the whole body. Keep it open and unread until the write fails.
    let rcvbuf: libc::c_int = 4096;
    // SAFETY: the bound listener owns the descriptor and setsockopt copies
    // exactly one live c_int without retaining its address.
    let rc = unsafe {
        libc::setsockopt(
            listener.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            (&rcvbuf as *const libc::c_int).cast(),
            std::mem::size_of_val(&rcvbuf) as libc::socklen_t,
        )
    };
    assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
    let request = Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: vec![b'x'; 32 << 20],
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let (written, result) = std::sync::mpsc::channel();
    let writer = std::thread::spawn(move || {
        let result = send_wave_requests_with_timeout(port, &[request], 1, Duration::from_millis(200));
        written.send(result).unwrap();
    });
    let (held, _) = listener.accept().expect("accept");
    let result = result.recv_timeout(Duration::from_secs(10))
        .expect("the writer must report its timeout while the peer is still open");
    drop(held);
    writer.join().unwrap();
    let error = result.expect_err("a write that makes no progress must fail typed");
    assert!(error.contains("write to rank port"), "{error}");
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
    });
    let request = || Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: b"{}".to_vec(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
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

/// An SSE comment is not framing: #394's `: keep-alive` frames make every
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
                 \"resident_bytes\":{resident},\"total_bytes\":{total},\
                 \"unsettled_bytes\":{}}}}}",
            total - resident.min(total)
        )
    };
    let rank0 = health("ok", "warming", 1 << 30, 183 << 30);
    let rank1 = health("ok", "warming", (1 << 30) + 4096, 183 << 30);
    let rank2 = health("ok", "done", 183 << 30, 183 << 30);
    let rank3 = health("ok", "unsettled", 182 << 30, 183 << 30);
    let rank4 = health("ok", "off", 0, 183 << 30);
    for (rank, body) in [(1, &rank1), (2, &rank2), (3, &rank3), (4, &rank4)] {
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
    assert_retryable_abort(&text);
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
    /// Only a release can let a rank send its answer.
    pub(super) fn wait(&self) {
        let open = self.open.lock().unwrap();
        drop(self.opened.wait_while(open, |open| !*open).unwrap());
    }

    pub(super) fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

/// Opens the gate on unwind, too, so a failed assertion cannot strand a rank.
pub(super) struct ReleaseOnDrop(pub(super) Arc<AnswerGate>);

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
fn holding_rank(gate: Arc<AnswerGate>) -> (u16, std::sync::mpsc::Receiver<usize>) {
    let (arrived, arrivals) = std::sync::mpsc::channel();
    let active = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind holding rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let arrived = arrived.clone();
            let active = Arc::clone(&active);
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                let header_end = loop {
                    if let Some(pos) = find_header_end(&buf) {
                        break pos;
                    }
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => return,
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
                        Ok(0) | Err(_) => return,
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
                let occupancy = active.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = arrived.send(occupancy);
                gate.wait();
                // Stop counting the hold before making the answer visible.
                active.fetch_sub(1, Ordering::SeqCst);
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
    (port, arrivals)
}

/// With the answer gate still closed, every notification counts one
/// additional complete body held at that rank.
fn wait_for_lanes_at_each_rank(ranks: &[std::sync::mpsc::Receiver<usize>], lanes: usize) -> usize {
    let mut peak = 0;
    for (rank, arrivals) in ranks.iter().enumerate() {
        for lane in 0..lanes {
            let occupancy = arrivals.recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|e| panic!("rank {rank} did not receive lane {lane}: {e}"));
            peak = peak.max(occupancy);
        }
    }
    peak
}

/// These HTTP ranks don't run a decoder. Drive the initial-wave handshake
/// explicitly once their requests arrive, leaving a live lane for joins.
fn enter_held_initial(world: &RankWorld, ranks: usize) {
    let admission = world.admission();
    let wave = admission.outstanding_initial().expect("initial wave announced");
    std::thread::scope(|scope| {
        for rank in 0..ranks {
            let admission = &admission;
            scope.spawn(move || admission.enter_wave(rank, wave).unwrap());
        }
    });
    for rank in 0..ranks {
        admission.set_live(rank, 1);
    }
}

fn post_held_lane(
    address: std::net::SocketAddr,
    prompt_bytes: usize,
) -> std::thread::JoinHandle<TcpStream> {
    std::thread::spawn(move || {
        let body = format!("{{\"prompt\":\"{}\"}}", "x".repeat(prompt_bytes));
        let raw = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut client = TcpStream::connect(address).expect("client connects");
        client.write_all(raw.as_bytes()).expect("client sends");
        client
    })
}

/// Four concurrent large bodies and a second batch must reach every rank
/// while all first-batch answers are still withheld. An actual arrival,
/// not a latency target, proves the pre-stamp path can make progress.
#[test]
pub(super) fn a_concurrent_cohorts_pre_stamp_leg_is_bounded() {
    let gate = Arc::new(AnswerGate::default());
    let _release = ReleaseOnDrop(Arc::clone(&gate));
    let (ports, arrivals): (Vec<_>, Vec<_>) = (0..4)
        .map(|_| holding_rank(Arc::clone(&gate)))
        .unzip();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let _initial = hold_initial_cohort(address.port(), 4);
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
    let first: Vec<_> = (0..4).map(|_| post_held_lane(address, 128 * 1024)).collect();
    wait_for_lanes_at_each_rank(&arrivals, 4);
    enter_held_initial(&world, 4);
    let second: Vec<_> = (0..4).map(|_| post_held_lane(address, 128 * 1024)).collect();
    wait_for_lanes_at_each_rank(&arrivals, 4);
    gate.release();
    for client in first.into_iter().chain(second) {
        let response = read_client_bytes(client.join().expect("client thread"));
        assert!(
            response.starts_with(b"HTTP/1.1 200") && response.ends_with(b"{\"ok\":true}"),
            "the default path changed the response bytes: {}",
            String::from_utf8_lossy(&response)
        );
    }
    assert!(arrivals.iter().all(|rank| rank.try_recv().is_err()), "unexpected extra lane");
    world.abort(0, "front-leg test complete");
    let _ = front.join();
}

/// The continuous front's in-flight bound is a lane count, not a cohort
/// count: every rank refuses a lane only when its own `sync_channel` and
/// permit bound fill, so the front must never dispatch more than
/// `--max-queue` lanes at once.
///
/// Ordering: the collector starts with `MAX_QUEUE` completed handoffs and a
/// parked row on each rank. Releasing the hold lets it drain a three-lane
/// initial cohort, independent of gather timing. Withhold `enter_wave` while
/// `WIDTH` more clients queue: the first batch's leftover lane and the three
/// new ones fill the accept queue. When the initial wave starts, the collector
/// forms its next cohort from those already-queued lanes. Previously it tested
/// `inflight >= max_queue` only before collecting a full `width` cohort, so
/// three outstanding lanes still admitted three more: each mock rank held 6
/// lanes with `max_queue = 4` (`max_queue - 1 + width`). A rank's channel
/// then answers the excess with 429 `queue_full` while its peers accept, and
/// one such refusal aborts the whole world. The budget cap keeps each rank at
/// four.
#[test]
pub(super) fn a_continuous_front_holds_at_most_max_queue_lanes_per_rank() {
    const MAX_QUEUE: usize = 4;
    const WIDTH: usize = 3;
    let gate = Arc::new(AnswerGate::default());
    let _release = ReleaseOnDrop(Arc::clone(&gate));
    let (ports, arrivals): (Vec<_>, Vec<_>) = (0..2)
        .map(|_| holding_rank(Arc::clone(&gate)))
        .unzip();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let queued = hold_initial_cohort(address.port(), MAX_QUEUE);
    let (parked, capacity) = std::sync::mpsc::channel();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    {
        let admission = world.admission();
        admission.set_deferred(0, true);
        admission.set_deferred(1, true);
    }
    let front_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        BUDGET_PARKED.set(Some(parked));
        run_continuous(
            listener,
            ports,
            front_world,
            MAX_QUEUE,
            WIDTH,
            std::time::Duration::from_millis(2),
            MAX_QUEUE,
        )
    });
    let mut clients: Vec<_> = (0..MAX_QUEUE).map(|_| post_held_lane(address, 1)).collect();
    queued.wait_for_queued_lanes(MAX_QUEUE);
    {
        let admission = world.admission();
        admission.set_deferred(0, false);
        admission.set_deferred(1, false);
    }
    assert_eq!(wait_for_lanes_at_each_rank(&arrivals, WIDTH), WIDTH);
    clients.extend((0..WIDTH).map(|_| post_held_lane(address, 1)));
    queued.wait_for_queued_lanes(MAX_QUEUE + WIDTH);
    enter_held_initial(&world, 2);
    // No answer can reduce occupancy. At the actual capacity wait the count
    // includes every lane handed to dispatch, even one not yet read by a rank.
    assert_eq!(
        capacity.recv_timeout(Duration::from_secs(10)).expect("collector parked at capacity"),
        MAX_QUEUE
    );
    assert_eq!(wait_for_lanes_at_each_rank(&arrivals, MAX_QUEUE - WIDTH), MAX_QUEUE);
    gate.release();
    for client in clients {
        let response = read_client_bytes(client.join().expect("client thread"));
        assert!(response.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&response));
    }
    assert!(wait_for_lanes_at_each_rank(&arrivals, WIDTH) <= MAX_QUEUE);
    assert!(arrivals.iter().all(|rank| rank.try_recv().is_err()), "unexpected extra lane");
    world.abort(0, "in-flight bound test complete");
    let _ = front.join();
}

/// A fake rank for the completion-gate regression: each lane's SSE stream is
/// served on its own thread, so lane 0 can close while lane 1 is still held.
/// `/internal/lane` answers one constant record for any stamp and
/// `/internal/record` one constant table digest, so the front has a witness
/// to read; the timing under test is the front's publish, not the record.
fn held_streaming_rank(digest: &'static str, release: Arc<AnswerGate>) -> u16 {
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
/// (david/ember#603, AGENT C4 ANATOMY d1).
///
/// Lane 0's stream ends at once; lane 1's `[DONE]` is held by the fake rank
/// until this test releases it. The assertion is taken while lane 1 is
/// still open: lane 0's client must receive its sentinel.
#[test]
pub(super) fn a_finished_lane_commits_before_a_slower_sibling_closes() {
    let release = Arc::new(AnswerGate::default());
    let _release = ReleaseOnDrop(Arc::clone(&release));
    let port0 = held_streaming_rank("aa", Arc::clone(&release));
    let port1 = held_streaming_rank("aa", Arc::clone(&release));
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, mut clients) = streaming_wave_clients(2);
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
    use std::io::BufRead;
    let fast = clients.remove(0);
    fast.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    assert!(
        std::io::BufReader::new(fast).lines().any(|line|
            line.expect("lane 0 must commit while lane 1 is held") == "data: [DONE]"),
        "lane 0 closed without committing"
    );
    release.release();
    assert!(dispatch.join().expect("dispatch thread").is_ok());
    let late = read_client(clients.pop().unwrap());
    assert!(
        late.contains("data: [DONE]"),
        "lane 1 never committed: {late}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Rank reporting each `/internal/lane` stamp to the test before parking
/// its answer. Seeing two distinct stamps proves overlapping witness reads.
fn gated_cohort_rank(
    frames: &'static str,
    digest: &'static str,
    arrived: std::sync::mpsc::Sender<String>,
    gate: Arc<AnswerGate>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind gated cohort rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let gate = Arc::clone(&gate);
            let arrived = arrived.clone();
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
                    arrived.send(stamp.to_string()).unwrap();
                    gate.wait();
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
/// old dispatcher would park on the first lane's witness.
#[test]
pub(super) fn a_finished_lane_reads_its_cohort_witness_before_its_slower_sibling_commits() {
    let (arrived, arrivals) = std::sync::mpsc::channel();
    let gate = Arc::new(AnswerGate::default());
    let _release = ReleaseOnDrop(Arc::clone(&gate));
    let ports = [
        gated_cohort_rank(SSE_FRAMES, "aa", arrived.clone(), Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", arrived.clone(), Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", arrived.clone(), Arc::clone(&gate)),
        gated_cohort_rank(SSE_FRAMES, "aa", arrived, Arc::clone(&gate)),
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = streaming_wave_clients(2);
    let dispatch_world = Arc::clone(&world);
    let dispatch = std::thread::spawn(move || {
        dispatch_wave_continuous(
            wave,
            &ports,
            &dispatch_world,
            &admission,
            1,
            crate::continuous::CohortKind::Initial,
        )
    });
    let mut seen = std::collections::HashSet::new();
    while seen.len() < 2 {
        let stamp = arrivals.recv_timeout(Duration::from_secs(10))
            .expect("two lanes must request their witnesses before either gets an answer");
        assert!(!stamp.is_empty(), "missing lane stamp");
        seen.insert(stamp);
    }
    gate.release();
    dispatch.join().unwrap().expect("continuous initial");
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
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A fake rank that returns one fixed SSE body for the generation and the
/// completion-record digest for `/internal/record`.
fn capture_streaming_rank(body: &'static str, sends_done: bool) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind streaming rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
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
            if path == "/internal/record" {
                let payload = r#"{"rank":0,"frame":0,"digest":"aa"}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                continue;
            }
            let frames = if sends_done {
                body
            } else {
                body.split("data: [DONE]").next().unwrap_or(body)
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                 Cache-Control: no-cache\r\nConnection: close\r\n\r\n{frames}"
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    port
}

fn capture_world(journal: &Arc<crate::serve::journal::Journal>) -> Arc<RankWorld> {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    world.install_request_journal(Arc::clone(journal));
    // The fixture has no credential file: an installed `None` is the open
    // boot, exactly as a production `--gpus` boot installs it.
    world.install_request_auth(None);
    world
}

fn read_captured_events(dir: &std::path::Path) -> Vec<serde_json::Value> {
    let dir = dir.join("ember-request-records");
    std::fs::read_dir(dir)
        .unwrap()
        .flat_map(|entry| std::fs::read_to_string(entry.unwrap().path()))
        .flat_map(|text| {
            text.lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
pub(super) fn the_public_wire_records_prompt_reply_tools_stop_and_no_auth_header() {
    let temp = std::env::temp_dir().join(format!(
        "ember-front-capture-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp).unwrap();
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let body = concat!(
        "data: {\"id\":\"chatcmpl-ember-cc\",\"model\":\"DeepSeek-V4.1-Flash\",",
        "\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",",
        "\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-ember-cc\",\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let port = capture_streaming_rank(body, true);
    let world = capture_world(&journal);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind client pair");
    let address = listener.local_addr().unwrap();
    let client = TcpStream::connect(address).expect("connect client");
    let (server, _) = listener.accept().expect("accept client");
    let request_body = serde_json::json!({
        "model": "cell-alias",
        "messages": [{"role": "user", "content": "list the files"}],
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "stop": ["STOP"],
        "stream": true,
        "temperature": 0.3
    })
    .to_string();
    let wave = vec![Incoming {
        stream: ClientStream::tcp(server, true),
        request: Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![
                ("Authorization".into(), "Bearer top-secret".into()),
                ("X-Agent-Replay-Session".into(), "cell-9/session-4".into()),
            ],
            body: request_body.as_bytes().to_vec(),
            stream: true,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: Some(crate::world_proxy::client_capture::IncomingCapture::new(
            Arc::clone(&journal),
            true,
            "/v1/chat/completions",
        )),
    }];
    let dispatch = {
        let world = Arc::clone(&world);
        std::thread::spawn(move || dispatch_wave(wave, &[port], &world))
    };
    let response = read_client_bytes(client);
    dispatch.join().unwrap().unwrap();
    assert!(String::from_utf8_lossy(&response).contains("data: [DONE]"));
    drop(journal);
    let events = read_captured_events(&temp);
    let body_event = events.iter().find(|e| e["kind"] == "body").unwrap();
    assert!(body_event["data"]["request_id"]
        .as_str()
        .unwrap()
        .starts_with("chatcmpl-ember-"));
    assert_eq!(body_event["data"]["session"], "cell-9/session-4");
    assert!(body_event["data"]["body"]
        .as_str()
        .unwrap()
        .contains("list the files"));
    assert!(body_event["data"]["headers"]
        .as_array()
        .unwrap()
        .iter()
        .all(|header| !header[0]
            .as_str()
            .unwrap()
            .eq_ignore_ascii_case("authorization")));
    assert!(!events
        .iter()
        .any(|event| event.to_string().contains("top-secret")));
    let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
    assert_eq!(reply["data"]["end"], "complete");
    assert_eq!(reply["data"]["complete"], true);
    assert_eq!(
        reply["data"]["request_id"],
        body_event["data"]["request_id"]
    );
    let wire = reply["data"]["wire"].as_str().unwrap();
    assert!(wire.contains("\"name\":\"bash\""), "{wire}");
    assert!(wire.contains("data: [DONE]"));
    assert!(events
        .iter()
        .all(|event| event["data"].get("tool_calls").is_none()));
    std::fs::remove_dir_all(&temp).ok();
}

#[test]
pub(super) fn a_stream_without_its_commit_records_the_partial_prefix_as_incomplete() {
    let temp = std::env::temp_dir().join(format!(
        "ember-front-cut-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp).unwrap();
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let body = concat!(
        "data: {\"id\":\"chatcmpl-ember-dd\",\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n",
        "data: [DONE]\n\n"
    );
    let port = capture_streaming_rank(body, false);
    let world = capture_world(&journal);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind client pair");
    let address = listener.local_addr().unwrap();
    let client = TcpStream::connect(address).expect("connect client");
    let (server, _) = listener.accept().expect("accept client");
    let wave = vec![Incoming {
        stream: ClientStream::tcp(server, true),
        request: Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: Vec::new(),
            body: br#"{"messages":[{"role":"user","content":"go"}],"stream":true}"#.to_vec(),
            stream: true,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: Some(crate::world_proxy::client_capture::IncomingCapture::new(
            Arc::clone(&journal),
            true,
            "/v1/chat/completions",
        )),
    }];
    let dispatch = {
        let world = Arc::clone(&world);
        std::thread::spawn(move || dispatch_wave(wave, &[port], &world))
    };
    let _response = read_client_bytes(client);
    dispatch.join().unwrap().unwrap();
    drop(journal);
    let events = read_captured_events(&temp);
    let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
    assert_eq!(reply["data"]["end"], "incomplete", "{reply:?}");
    assert_eq!(reply["data"]["complete"], false);
    assert!(reply["data"]["wire"]
        .as_str()
        .unwrap()
        .contains("\"content\":\"hel\""));
    assert!(!reply["data"]["wire"].as_str().unwrap().contains("[DONE]"));
    std::fs::remove_dir_all(&temp).ok();
}

/// A buffered chat answer for the continuous capture tests.
const CONTINUOUS_BUFFERED_REPLY: &str = concat!(
    "{\"id\":\"chatcmpl-ember-body\",\"object\":\"chat.completion\",",
    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",",
    "\"content\":\"buffered\"},\"finish_reason\":\"stop\"}]}"
);

/// One streamed content frame with no commit block: the rank's copies end
/// after the served prefix, so the turn is unfinished even though the client
/// socket stayed healthy.
const CONTINUOUS_UNFINISHED_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-body\",\"object\":\"chat.completion.chunk\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-body\",\"object\":\"chat.completion.chunk\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n"
);

/// A fake rank for the continuous public-wire tests: it serves a streamed
/// request from `stream_body`, a buffered one from `buffered_body`, answers
/// the two internal witness routes, and records each generation request's
/// front stamp. The route is selected from the request body, exactly as a
/// real rank's `stream` parse does, not from the reply.
fn capture_continuous_rank(
    stream_body: &'static str,
    buffered_body: &'static str,
    digest: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&seen);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind capture rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let recorded = Arc::clone(&recorded);
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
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
                let body_start = header_end.saturating_add(4).min(buf.len());
                while buf.len() < body_start + length {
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
                let (status, content_type, payload) = if path == "/internal/record" {
                    (
                        "200 OK",
                        "application/json",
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
                    (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "lanes": lanes,
                            "exact": true,
                            "digest": digest,
                        })
                        .to_string(),
                    )
                } else {
                    recorded
                        .lock()
                        .unwrap()
                        .push(header_of(&head, STAMP_HEADER).unwrap_or("").to_string());
                    let body = buf
                        .get(body_start..body_start.saturating_add(length))
                        .unwrap_or_default();
                    let streamed = std::str::from_utf8(body)
                        .unwrap_or("")
                        .contains("\"stream\":true");
                    if streamed {
                        ("200 OK", "text/event-stream", stream_body.to_string())
                    } else {
                        ("200 OK", "application/json", buffered_body.to_string())
                    }
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.shutdown(std::net::Shutdown::Write);
            });
        }
    });
    (port, seen)
}

/// One continuous wave whose lanes are real public sockets journaled at the
/// front, exactly as `run_continuous` builds them.
fn capture_continuous_wave(
    journal: &Arc<crate::serve::journal::Journal>,
    lanes: &[(bool, &'static str)],
) -> (Vec<Incoming>, Vec<TcpStream>) {
    let mut wave = Vec::with_capacity(lanes.len());
    let mut clients = Vec::with_capacity(lanes.len());
    for (stream, path) in lanes {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::tcp(server, true),
            request: Request {
                method: "POST".into(),
                path: (*path).into(),
                headers: Vec::new(),
                body: if *stream {
                    br#"{"stream":true}"#.to_vec()
                } else {
                    br#"{"stream":false}"#.to_vec()
                },
                stream: *stream,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: Some(crate::world_proxy::client_capture::IncomingCapture::new(
                Arc::clone(journal),
                true,
                path,
            )),
        });
        clients.push(client);
    }
    (wave, clients)
}

fn capture_continuous_world(
    journal: &Arc<crate::serve::journal::Journal>,
    ranks: usize,
) -> Arc<RankWorld> {
    let world = RankWorld::new(world_gpus(ranks)).unwrap();
    world.install_request_journal(Arc::clone(journal));
    world.install_request_auth(None);
    world
}

fn capture_temp(tag: &str) -> std::path::PathBuf {
    let temp = std::env::temp_dir().join(format!(
        "ember-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp).unwrap();
    temp
}

/// The engine's request summary is keyed by the stamp token, not by the
/// client's `x-request-id`, and a streamed continuous cohort must record that
/// same identity in both its body and its reply. A delivered commit is the
/// only thing that makes the reply `complete`.
#[test]
pub(super) fn a_continuous_stream_records_the_engine_id_and_its_commit() {
    let temp = capture_temp("ember-continuous-capture");
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let (port0, seen0) = capture_continuous_rank(SSE_FRAMES, CONTINUOUS_BUFFERED_REPLY, "aa");
    let (port1, seen1) = capture_continuous_rank(SSE_FRAMES, CONTINUOUS_BUFFERED_REPLY, "aa");
    let world = capture_continuous_world(&journal, 2);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = capture_continuous_wave(&journal, &[(true, "/v1/chat/completions")]);
    dispatch_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous stream");
    let response: String = clients.into_iter().map(read_client).collect();
    assert!(response.contains("data: [DONE]"), "{response}");

    // Every rank received one canonical stamp; it is the engine identity.
    let stamp0 = seen0.lock().unwrap()[0].clone();
    assert_eq!(seen1.lock().unwrap()[0], stamp0);
    let token = stamp0
        .split_once('.')
        .map(|(_, token)| token)
        .expect("the front stamp carries a token");
    let engine_id = format!("chatcmpl-ember-{token}");
    assert_ne!(engine_id, "chatcmpl-ember-aa", "not the fixture's body id");

    drop(journal);
    let events = read_captured_events(&temp);
    let body = events.iter().find(|e| e["kind"] == "body").unwrap();
    let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
    for event in [body, reply] {
        assert_eq!(event["data"]["stamp"], stamp0);
        assert_eq!(event["data"]["request_id"], engine_id);
        assert_eq!(event["data"]["lane_id"], engine_id);
    }
    assert_eq!(reply["data"]["status"], 200);
    assert_eq!(reply["data"]["end"], "complete", "{reply:?}");
    assert_eq!(reply["data"]["complete"], true);
    assert_eq!(reply["data"]["wire"].as_str().unwrap(), response);
    std::fs::remove_dir_all(&temp).ok();
}

/// A cohort with one streamed and one buffered lane takes the streaming
/// dispatcher, so both lanes need their own stamp and their own terminal
/// record: the buffered lane published rank 0's whole body and is complete,
/// not an unfinished stream.
#[test]
pub(super) fn a_buffered_lane_in_a_streaming_continuous_cohort_records_complete() {
    let temp = capture_temp("ember-continuous-buffered");
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let (port0, _) = capture_continuous_rank(SSE_FRAMES, CONTINUOUS_BUFFERED_REPLY, "aa");
    let (port1, _) = capture_continuous_rank(SSE_FRAMES, CONTINUOUS_BUFFERED_REPLY, "aa");
    let world = capture_continuous_world(&journal, 2);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = capture_continuous_wave(
        &journal,
        &[
            (true, "/v1/chat/completions"),
            (false, "/v1/chat/completions"),
        ],
    );
    dispatch_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("mixed continuous cohort");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(responses[0].contains("data: [DONE]"), "{}", responses[0]);
    assert_eq!(
        responses[1].split_once("\r\n\r\n").map(|(_, body)| body),
        Some(CONTINUOUS_BUFFERED_REPLY)
    );

    drop(journal);
    let events = read_captured_events(&temp);
    let replies: Vec<_> = events.iter().filter(|e| e["kind"] == "reply").collect();
    assert_eq!(replies.len(), 2, "{events:?}");
    let mut stamps = Vec::new();
    for reply in replies {
        assert_eq!(reply["data"]["end"], "complete", "{reply:?}");
        assert_eq!(reply["data"]["complete"], true);
        let stamp = reply["data"]["stamp"].as_str().unwrap().to_string();
        let token = stamp.split_once('.').unwrap().1;
        assert_eq!(
            reply["data"]["request_id"],
            format!("chatcmpl-ember-{token}")
        );
        assert_eq!(reply["data"]["lane_id"], format!("chatcmpl-ember-{token}"));
        stamps.push(stamp);
    }
    stamps.sort();
    stamps.dedup();
    assert_eq!(stamps.len(), 2, "each lane has its own engine identity");
    let bodies: Vec<_> = events.iter().filter(|e| e["kind"] == "body").collect();
    assert_eq!(bodies.len(), 2, "{events:?}");
    std::fs::remove_dir_all(&temp).ok();
}

/// A started stream whose rank copies stop before the commit block served
/// bytes to the client, but the turn never succeeded. That is `incomplete`,
/// not `complete` and not a disconnected client.
#[test]
pub(super) fn a_continuous_stream_without_its_commit_records_incomplete() {
    let temp = capture_temp("ember-continuous-unfinished");
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let (port0, _) = capture_continuous_rank(CONTINUOUS_UNFINISHED_STREAM, "", "aa");
    let world = capture_continuous_world(&journal, 1);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = capture_continuous_wave(&journal, &[(true, "/v1/chat/completions")]);
    dispatch_wave_continuous(
        wave,
        &[port0],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("unfinished continuous stream");
    let response: String = clients.into_iter().map(read_client).collect();
    assert!(response.contains("\"content\":\"partial\""), "{response}");
    assert!(!response.contains("data: [DONE]"), "{response}");

    drop(journal);
    let events = read_captured_events(&temp);
    let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
    assert_eq!(reply["data"]["end"], "incomplete", "{reply:?}");
    assert_eq!(reply["data"]["complete"], false);
    assert!(reply["data"]["stamp"].is_string(), "{reply:?}");
    assert_eq!(reply["data"]["wire"].as_str().unwrap(), response);
    std::fs::remove_dir_all(&temp).ok();
}

/// A rank that accepts the lane and drops it before answering: the front
/// answers the world abort it recorded, and the public reply is `world_abort`,
/// never a complete turn. The stamp was assigned before the write, so the
/// record still joins the engine identity the lane would have used.
#[test]
pub(super) fn a_continuous_abort_records_world_abort() {
    let temp = capture_temp("ember-continuous-abort");
    let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind dropping rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            drop(stream);
        }
    });
    let world = capture_continuous_world(&journal, 1);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = capture_continuous_wave(&journal, &[(true, "/v1/chat/completions")]);
    dispatch_wave_continuous(
        wave,
        &[port],
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("aborting continuous stream");
    let response: String = clients.into_iter().map(read_client).collect();
    assert!(response.starts_with("HTTP/1.1 503"), "{response}");
    assert!(response.contains("rank_world_aborted"), "{response}");

    drop(journal);
    let events = read_captured_events(&temp);
    let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
    assert_eq!(reply["data"]["end"], "world_abort", "{reply:?}");
    assert_eq!(reply["data"]["complete"], false);
    assert_eq!(reply["data"]["status"], 503);
    assert!(reply["data"]["stamp"].is_string(), "{reply:?}");
    std::fs::remove_dir_all(&temp).ok();
}
