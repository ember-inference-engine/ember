//! World-front tests: agreement verdicts, divergence sites and the stamping
//! and record rules they cover.

use super::*;
/// The front mints one stamp per lane, sends the same value to every rank,
/// and replaces a client-supplied stamp.
#[test]
pub(super) fn the_front_stamps_each_lane_identically_for_every_rank() {
    let (port0, seen0) = stamp_recording_rank("aa");
    let (port1, seen1) = stamp_recording_rank("aa");
    let (mut wave, mut clients) = wave_clients(2);
    wave[0]
        .request
        .headers
        .push((STAMP_HEADER.into(), "dead.beef".into()));
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &[port0, port1], &world).expect("wave dispatch");
    let seen0 = seen0.lock().unwrap().clone();
    let seen1 = seen1.lock().unwrap().clone();
    assert_eq!(seen0.len(), 2, "{seen0:?}");
    assert_eq!(
        seen0, seen1,
        "every rank must receive the same stamp per lane"
    );
    assert_ne!(seen0[0], seen0[1], "each lane has its own stamp");
    assert!(
        !seen0[0].ends_with(".beef"),
        "a client stamp is replaced: {seen0:?}"
    );
    for client in clients.drain(..) {
        let _ = read_client(client);
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}
/// A continuous streaming cohort must carry the front's canonical stamp on
/// every lane, exactly like the buffered wave. Without it each rank mints
/// its own `RequestStamp::now()` id, so the lane's chunk id is rank-local;
/// a typed terminal frame that names the lane then disagrees across ranks.
#[test]
pub(super) fn a_continuous_streaming_cohort_sends_one_canonical_stamp_per_lane() {
    let (port0, seen0) = stamping_streaming_rank(SSE_FRAMES, "aa");
    let (port1, seen1) = stamping_streaming_rank(SSE_FRAMES, "aa");
    let world = continuous_running_world(1);
    let (wave, mut clients) = streaming_wave_clients(2);
    let admission = world.admission();
    dispatch_stream_wave_continuous(
        wave,
        &[port0, port1],
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous streaming dispatch");
    let seen0 = seen0.lock().unwrap().clone();
    let seen1 = seen1.lock().unwrap().clone();
    assert_eq!(seen0.len(), 2, "{seen0:?}");
    assert_eq!(
        seen0, seen1,
        "every rank must receive the same stamp per lane"
    );
    assert_ne!(seen0[0], seen0[1], "each lane has its own stamp");
    assert!(
        seen0.iter().all(|stamp| stamp.contains('.')),
        "a lane arrived without the front stamp: {seen0:?}"
    );
    for client in clients.drain(..) {
        let _ = read_client(client);
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The disagreement line names the first differing byte and an excerpt of
/// each side. Two typed frames with different minted ids have the same
/// length and the same JSON path, so the offset is the only evidence that
/// names the real difference.
#[test]
pub(super) fn the_divergence_site_names_the_first_differing_byte() {
    let rank0 = b"data: {\"error\":{\"message\":\"decode step published no token for \
                      slot 4\"}}\n\n";
    let rank1 = b"data: {\"error\":{\"message\":\"decode step published no token for \
                      slot 4\"}}\n\n";
    assert!(
        first_byte_difference(rank0, rank1).ends_with("identical prefix and length"),
        "{}",
        first_byte_difference(rank0, rank1)
    );

    let rank1 = rank0
        .iter()
        .copied()
        .map(|byte| if byte == b'4' { b'5' } else { byte })
        .collect::<Vec<u8>>();
    let site = divergence_site(rank0, &rank1);
    assert!(site.starts_with("$frame[0].data.error.message"), "{site}");
    assert!(site.contains("byte 67"), "{site}");
    assert!(site.contains("slot 4"), "{site}");
    assert!(site.contains("slot 5"), "{site}");
}

pub(super) fn sweep_body(path: &str, stream: bool) -> String {
    let mut value = match path {
        "/v1/chat/completions" => serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4
        }),
        "/v1/completions" => serde_json::json!({"prompt": "hi", "max_tokens": 4}),
        "/v1/responses" => serde_json::json!({"input": "hi", "max_output_tokens": 4}),
        "/v1/messages" | "/anthropic/v1/messages" => serde_json::json!({
            "model": "replay-model", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        "/api/chat" => serde_json::json!({
            "model": "replay-model",
            "messages": [{"role": "user", "content": "hi"}]
        }),
        "/api/generate" => serde_json::json!({"model": "replay-model", "prompt": "hi"}),
        _ => unreachable!("not a generation route"),
    };
    value["stream"] = serde_json::json!(stream);
    value.to_string()
}

/// Render every protocol's reply on two ranks whose clocks, ids and
/// measured durations all differ, and assert agreement. Each case also
/// asserts a genuine answer difference still disagrees.
#[test]
pub(super) fn every_protocol_reply_agrees_across_rank_clocks_and_ids() {
    let chat = |answer: &str| {
        (
            flavor_chat(FLAVOR0, answer).to_string().into_bytes(),
            flavor_chat(FLAVOR1, answer).to_string().into_bytes(),
        )
    };
    let (a, b) = chat("hi");
    assert_ne!(a, b, "the fixtures must differ before normalising");
    assert!(bodies_agree(&a, &b));
    assert!(!bodies_agree(&a, &chat("bye").1));

    assert!(bodies_agree(
        &flavor_chat_frames(FLAVOR0),
        &flavor_chat_frames(FLAVOR1)
    ));
    assert!(!flavor_chat_frames(FLAVOR0).is_empty());

    assert!(bodies_agree(
        &flavor_completions(FLAVOR0).to_string().into_bytes(),
        &flavor_completions(FLAVOR1).to_string().into_bytes()
    ));
    assert!(bodies_agree(
        &flavor_completions_frames(FLAVOR0),
        &flavor_completions_frames(FLAVOR1)
    ));

    let responses = |answer: &str| {
        (
            flavor_responses(FLAVOR0, answer).to_string().into_bytes(),
            flavor_responses(FLAVOR1, answer).to_string().into_bytes(),
        )
    };
    let (a, b) = responses("hi");
    assert_ne!(a, b);
    assert_eq!(
        flavor_responses(FLAVOR1, "hi")["output"][0]["id"],
        "item_resp-ember-bb_0",
        "the ticket's differing field is an item-wrapped minted id"
    );
    assert!(bodies_agree(&a, &b));
    assert!(!bodies_agree(&a, &responses("bye").1));
    assert!(bodies_agree(
        &flavor_responses_frames(FLAVOR0),
        &flavor_responses_frames(FLAVOR1)
    ));

    assert!(bodies_agree(
        &flavor_messages(FLAVOR0).to_string().into_bytes(),
        &flavor_messages(FLAVOR1).to_string().into_bytes()
    ));
    assert!(bodies_agree(
        &flavor_messages_frames(FLAVOR0),
        &flavor_messages_frames(FLAVOR1)
    ));

    assert!(bodies_agree(
        &flavor_ollama_chat(FLAVOR0).to_string().into_bytes(),
        &flavor_ollama_chat(FLAVOR1).to_string().into_bytes()
    ));
    assert!(bodies_agree(
        &flavor_ollama_chat_lines(FLAVOR0),
        &flavor_ollama_chat_lines(FLAVOR1)
    ));
    assert!(bodies_agree(
        &flavor_ollama_generate(FLAVOR0).to_string().into_bytes(),
        &flavor_ollama_generate(FLAVOR1).to_string().into_bytes()
    ));
    assert!(!bodies_agree(
        &flavor_ollama_generate(FLAVOR0).to_string().into_bytes(),
        &crate::protocols::ollama_generate_response(
            "replay-model",
            FLAVOR1.stamp,
            "bye",
            "stop",
            &timing(FLAVOR1),
        )
        .to_string()
        .into_bytes()
    ));
}

/// The abort log names the first field that differs after normalisation.
#[test]
pub(super) fn the_first_divergence_names_the_json_path() {
    let a = br#"{"id":"resp-ember-aa","created_at":1700000000,"output":[{"id":"item_resp-ember-aa_0","text":"hi"}]}"#;
    let b = br#"{"id":"resp-ember-bb","created_at":1700000001,"output":[{"id":"item_other_0","text":"hi"}]}"#;
    assert_eq!(first_divergence(a, b), "$.output[0].id");

    let a = br#"{"choices":[{"text":" OK"}]}"#;
    let b = br#"{"choices":[{"text":" WRONG"}]}"#;
    assert_eq!(first_divergence(a, b), "$.choices[0].text");

    let a = b"data: {\"choices\":[{\"text\":\"a\"}]}\n\ndata: [DONE]\n\n";
    let b = b"data: {\"choices\":[{\"text\":\"b\"}]}\n\ndata: [DONE]\n\n";
    assert_eq!(first_divergence(a, b), "$frame[0].data.choices[0].text");

    let a = b"{\"response\":\"a\"}\n{\"done\":true}\n";
    let b = b"{\"response\":\"a\"}\n{\"done\":false}\n";
    assert_eq!(first_divergence(a, b), "$line[1].done");
}

/// Every generation route, buffered and streamed, answers on a two-rank
/// world whose ranks disagree in every per-rank field, and the world stays
/// up after each request.
#[test]
pub(super) fn every_generation_route_answers_on_a_two_rank_world() {
    let ports = [protocol_rank(FLAVOR0), protocol_rank(FLAVOR1)];
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        // DeepSeek's spelling of the Messages route: the front must stamp
        // and wave it exactly like the native path, or chat-demo's first
        // request reaches the ranks untagged.
        "/anthropic/v1/messages",
        "/api/chat",
        "/api/generate",
    ] {
        for stream in [false, true] {
            let sink = TestSink::default();
            let body = sweep_body(path, stream);
            let item = Incoming {
                stream: ClientStream::Sink(sink.clone()),
                request: Request {
                    method: "POST".into(),
                    path: path.into(),
                    headers: Vec::new(),
                    body: body.into_bytes(),
                    stream,
                },
                head_at: Instant::now(),
            };
            let world = RankWorld::new(world_gpus(2)).unwrap();
            dispatch_wave(vec![item], &ports, &world).expect("wave dispatch");
            let response = String::from_utf8_lossy(&sink.bytes()).to_string();
            assert!(
                response.starts_with("HTTP/1.1 200"),
                "{path} stream={stream}: {response}"
            );
            assert!(
                !response.contains("rank_world"),
                "{path} stream={stream}: {response}"
            );
            let answer = if path == "/v1/completions" {
                " OK"
            } else {
                "hi"
            };
            assert!(
                response.contains(answer),
                "{path} stream={stream}: the answer is published: {response}"
            );
            assert!(
                world.abort_reason().is_none(),
                "{path} stream={stream}: {:?}",
                world.abort_reason()
            );
        }
    }
}

/// The DeepSeek alias names the Messages route, so the world front must
/// classify it as a generation. A request the accept loop called a read
/// went to `handle_parsed`, reached the ranks unstamped and outside any
/// wave, and the rank dispatch then launched it with no cohort: refused at
/// boot (`UNTAGGED_GENERATION`) or run under a stale generation after a
/// tagged wave. `/v1/messages` is the control — both spellings carry the
/// same tag.
#[test]
pub(super) fn the_anthropic_messages_alias_is_a_world_front_generation_route() {
    const MESSAGES_BODY: &str = "{\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}";
    for path in ["/v1/messages", "/anthropic/v1/messages"] {
        let (port0, seen0) = head_recording_rank(MESSAGES_BODY, "aa");
        let (port1, seen1) = head_recording_rank(MESSAGES_BODY, "aa");
        let ports = vec![port0, port1];
        let world = RankWorld::new(world_gpus(2)).unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let front_world = Arc::clone(&world);
        let front_ports = ports.clone();
        let front = std::thread::spawn(move || {
            run_wave(
                listener,
                front_ports,
                front_world,
                8,
                8,
                GatherPolicy {
                    settle: std::time::Duration::ZERO,
                    mode: crate::admission::SettleMode::Adaptive,
                    quiet_gap: WAVE_QUIET_GAP,
                    cap: WAVE_GATHER_CAP,
                },
            )
        });
        let mut client = TcpStream::connect(address).unwrap();
        let body = sweep_body(path, false);
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(request.as_bytes()).unwrap();
        client.flush().unwrap();
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{path}: {response}");
        for (rank, seen) in [seen0, seen1].iter().enumerate() {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 1, "{path}: rank {rank} received one lane");
            let lower = seen[0].to_ascii_lowercase();
            for header in [
                "x-ember-request-stamp:",
                "x-ember-wave-id:",
                "x-ember-wave-lane: 0",
                "x-ember-wave-lanes: 1",
            ] {
                assert!(
                    lower.contains(header),
                    "{path}: rank {rank} lacks {header}: {}",
                    seen[0]
                );
            }
        }
        world.abort(0, "the request completed");
        let _ = front.join();
    }
}

/// Four ranks answer the same buffered and streamed chat request with
/// `x-request-id` and the `return_token_ids` fields. The ranks differ only
/// in rank-local measured durations; the bodies must survive the real
/// comparator (the streamed body through the SSE gate) and rank 0's
/// response, header included, must publish.
#[test]
pub(super) fn a_four_rank_response_with_x_request_id_and_token_ids_agrees() {
    let flavors = [0u8, 1, 2, 3].map(|rank| Flavor {
        id: "aaaa",
        created: 1_700_000_000,
        stamp: "2026-11-12T06:00:00.000000000Z",
        duration: 111 + u64::from(rank),
    });
    for streaming in [false, true] {
        let bodies: Vec<Vec<u8>> = flavors
            .iter()
            .map(|flavor| request_id_reply(streaming, *flavor).1)
            .collect();
        for rank in 1..bodies.len() {
            assert_ne!(
                bodies[0], bodies[rank],
                "rank {rank} must differ before normalising"
            );
            let agree = if streaming {
                super::sse_responses_agree(&bodies[0], &bodies[rank])
            } else {
                super::bodies_agree(&bodies[0], &bodies[rank])
            };
            assert!(
                agree,
                "rank {rank} must agree after normalising rank-local fields (streaming={streaming})"
            );
        }

        let ports: Vec<u16> = flavors
            .iter()
            .map(|flavor| request_id_rank(*flavor))
            .collect();
        let body = if streaming {
            r#"{"stream":true,"return_token_ids":true}"#
        } else {
            r#"{"return_token_ids":true}"#
        };
        let (response, world) = drive_request(&ports, "/v1/chat/completions", body);
        let text = String::from_utf8_lossy(&response);
        assert!(text.starts_with("HTTP/1.1 200"), "{text}");
        assert!(
            text.to_ascii_lowercase()
                .contains("x-request-id: chatcmpl-ember-aaaa"),
            "the published response keeps the minted id: {text}"
        );
        assert!(
            text.contains("\"token_ids\":[11,22,33]"),
            "the published body keeps the token ids: {text}"
        );
        assert!(
            world.abort_reason().is_none(),
            "streaming={streaming}: {:?}",
            world.abort_reason()
        );
    }
}

/// A real content difference also differs in the completion record; the
/// record witness is what proves the device state diverged, so the world
/// still aborts and no text is published.
#[test]
pub(super) fn a_disagreeing_rank_body_aborts_the_world_and_publishes_no_text() {
    let ports = [
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        fake_rank("{\"choices\":[{\"text\":\" WRONG\"}]}", "bb"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(text.contains("rank_world_disagrees"), "{text}");
    assert!(
        !text.contains("WRONG"),
        "no model text may be published: {text}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
    assert!(
        reason.contains("completion record"),
        "the body difference is backed by a record difference: {reason}"
    );
}

/// An unnormalised metadata difference with an identical completion record
/// proves the ranks committed the same tokens: the request gets its typed
/// 502, nothing is published, and the next wave may run.
#[test]
pub(super) fn a_metadata_only_disagreement_keeps_the_world_up() {
    let ports = [
        fake_rank(
            "{\"id\":\"cmpl-ember-aa\",\"model\":\"replay-model\",\
                 \"choices\":[{\"text\":\" OK\"}]}",
            "aa",
        ),
        fake_rank(
            "{\"id\":\"cmpl-ember-bb\",\"model\":\"other-model\",\
                 \"choices\":[{\"text\":\" OK\"}]}",
            "aa",
        ),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(text.contains("rank_world_disagrees"), "{text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

#[test]
pub(super) fn a_disagreeing_completion_record_aborts_without_publishing() {
    let ports = [
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "bb"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(text.contains("disagrees with rank 0 aa"), "{text}");
    assert!(!text.ends_with(" OK\"}]}"), "{text}");
    assert!(world.abort_reason().is_some());
}

/// Parse one raw request through `read_request` over a real socket pair.
pub(super) fn parse_request(path: &str, body: &str) -> Request {
    let (mut server, mut client) = pair();
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(raw.as_bytes()).unwrap();
    client.flush().unwrap();
    read_request(&mut server).expect("parse request")
}

/// The front parses `stream` once from the JSON body, and a `?query`
/// suffix never hides a generation route from the streaming path.
#[test]
pub(super) fn read_request_parses_stream_and_a_query_keeps_the_generation_route() {
    let streaming = parse_request("/v1/chat/completions", r#"{"stream":true}"#);
    assert!(streaming.stream);
    assert!(streaming.is_generation());

    let buffered = parse_request("/v1/completions", r#"{"stream":false}"#);
    assert!(!buffered.stream);
    assert!(buffered.is_generation());

    let absent = parse_request("/v1/completions", "{}");
    assert!(!absent.stream);

    let not_json = parse_request("/v1/completions", "not json");
    assert!(!not_json.stream);

    let traced = parse_request("/v1/chat/completions?trace=1", r#"{"stream":true}"#);
    assert!(traced.stream);
    assert!(traced.is_generation());

    let health = parse_request("/health?verbose=1", "{}");
    assert!(!health.is_generation());
}

/// A lane canceled after the front starts its blocking read is absence, not
/// a rank failure. The rank drops a canceled job's stream at a boundary;
/// checking the mask only before `read_to_end` turned that EOF into
/// `response has no header terminator` and aborted the process world (the
/// GPU stress observed exactly that line after 16 mixed requests). The
/// check must happen when the response is missing.
#[test]
pub(super) fn a_lane_canceled_during_the_read_is_absence_not_a_rank_failure() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake rank");
    let port = listener.local_addr().unwrap().port();
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("fake rank accept");
        let mut buf = Vec::new();
        let mut chunk = [0u8; 2048];
        let header_end = loop {
            if let Some(position) = find_header_end(&buf) {
                break position;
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
        let mut have = buf.len().saturating_sub(header_end + 4);
        while have < length {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => have += n,
            }
        }
        seen_tx.send(()).expect("request read");
        close_rx.recv().expect("close signal");
        // Drop the stream with no response, as a rank does a canceled job.
    });
    let admission = Arc::new(crate::continuous::WorldAdmission::new(1));
    admission
        .announce_initial(1, 1, &[false])
        .expect("announce the lane");
    let request = Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"messages":[]}"#.to_vec(),
        stream: false,
    };
    let dispatch = {
        let admission = Arc::clone(&admission);
        std::thread::spawn(move || send_wave_continuous(port, &[request], 1, &admission))
    };
    seen_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the rank read the request");
    std::thread::sleep(Duration::from_millis(30));
    admission.cancel(crate::continuous::LaneKey::new(1, 0));
    close_tx.send(()).expect("release the rank");
    let result = dispatch.join().expect("dispatch thread");
    let responses = result.expect("a canceled lane is absence, not a rank failure");
    assert_eq!(responses.len(), 1);
    assert!(responses[0].is_none(), "the lane has no response");
}

pub(super) fn pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind pair");
    let address = listener.local_addr().unwrap();
    let client = TcpStream::connect(address).expect("connect pair");
    let (server, _) = listener.accept().expect("accept pair");
    (server, client)
}

/// One buffered lane whose client is a test sink, not a socket.
pub(super) fn incoming(path: &str) -> (Incoming, TestSink) {
    let sink = TestSink::default();
    (
        Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                stream: false,
            },
            head_at: Instant::now(),
        },
        sink,
    )
}

/// The adaptive gather at the shipped gap and cap. `settle` is the
/// diagnostic switch only: zero takes what is already queued.
pub(super) fn adaptive_gather(settle: Duration) -> GatherPolicy {
    GatherPolicy {
        settle,
        mode: SettleMode::Adaptive,
        quiet_gap: WAVE_QUIET_GAP,
        cap: WAVE_GATHER_CAP,
    }
}

/// The pre-adaptive control arm.
pub(super) fn fixed_gather(settle: Duration) -> GatherPolicy {
    GatherPolicy {
        settle,
        mode: SettleMode::Fixed,
        quiet_gap: WAVE_QUIET_GAP,
        cap: WAVE_GATHER_CAP,
    }
}

/// A deterministic clock/channel/busy backend for the front collector.
/// Nothing sleeps and no wall clock is read: arrivals are absolute times
/// after `base`, and `busy` intervals model waves in flight.
pub(super) struct FakeWaveIo {
    pub(super) base: Instant,
    pub(super) now: Instant,
    pub(super) arrivals: std::collections::VecDeque<(Instant, Incoming)>,
    pub(super) busy: Vec<(Instant, Instant)>,
}

impl FakeWaveIo {
    pub(super) fn new(base: Instant, busy_us: &[(u64, u64)]) -> Self {
        Self {
            base,
            now: base,
            arrivals: std::collections::VecDeque::new(),
            busy: busy_us
                .iter()
                .map(|(start, end)| {
                    (
                        base + Duration::from_micros(*start),
                        base + Duration::from_micros(*end),
                    )
                })
                .collect(),
        }
    }

    pub(super) fn at(&self, us: u64) -> Instant {
        self.base + Duration::from_micros(us)
    }

    /// Queue a same-route arrival at `us` after `base`, returning its sink.
    /// The head arrives with the body: this is the plain client timeline.
    pub(super) fn queue(&mut self, us: u64, path: &str) -> TestSink {
        self.queue_body(us, us, path)
    }

    /// Queue a request whose head is seen at `head_us` and whose completed
    /// body is queued at `body_us`, the long-prompt timeline.
    pub(super) fn queue_body(&mut self, head_us: u64, body_us: u64, path: &str) -> TestSink {
        let (mut item, sink) = incoming(path);
        item.head_at = self.at(head_us);
        self.arrivals.push_back((self.at(body_us), item));
        sink
    }

    pub(super) fn elapsed_us(&self) -> u64 {
        self.now.saturating_duration_since(self.base).as_micros() as u64
    }
}

impl WaveIo for FakeWaveIo {
    fn now(&self) -> Instant {
        self.now
    }

    fn busy(&self) -> bool {
        self.busy
            .iter()
            .any(|(start, end)| *start <= self.now && self.now < *end)
    }

    fn pending_heads(&self) -> usize {
        // Exactly the production rule: a head is announced once its
        // header block is parsed and retires when its body is handed over.
        self.arrivals
            .iter()
            .filter(|(at, item)| item.head_at <= self.now && *at > self.now)
            .count()
    }

    fn try_recv(&mut self) -> Option<Incoming> {
        match self.arrivals.front() {
            Some((at, _)) if *at <= self.now => self.arrivals.pop_front().map(|(_, item)| item),
            _ => None,
        }
    }

    fn recv(&mut self) -> WaveWake {
        let (at, item) = self
            .arrivals
            .pop_front()
            .expect("fake collector recv needs a queued arrival");
        if at > self.now {
            self.now = at;
        }
        WaveWake::Item(item)
    }

    fn recv_until(&mut self, deadline: Instant) -> WaveWake {
        if let Some((at, _)) = self.arrivals.front() {
            if *at <= deadline {
                let (at, item) = self.arrivals.pop_front().expect("front arrival");
                if at > self.now {
                    self.now = at;
                }
                return WaveWake::Item(item);
            }
        }
        if deadline > self.now {
            self.now = deadline;
        }
        WaveWake::Timeout
    }

    fn sleep_until(&mut self, deadline: Instant) {
        if deadline > self.now {
            self.now = deadline;
        }
    }
}

pub(super) fn header_of<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim())
    })
}

/// A rank that answers with the lane header it received and records every
/// `(wave, lane, lanes)` it saw. One digest for all lanes.
pub(super) fn lane_echo_rank(
    seen: Arc<std::sync::Mutex<Vec<(u64, usize, usize)>>>,
    digest: &'static str,
) -> u16 {
    lane_rank(seen, digest, None)
}

/// The same rank, but one lane answers a per-request 500 (a prompt the
/// sampler refuses) instead of its echo body.
pub(super) fn lane_rank(
    seen: Arc<std::sync::Mutex<Vec<(u64, usize, usize)>>>,
    digest: &'static str,
    fail_lane: Option<usize>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind lane rank");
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
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else {
                let wave: u64 = header_of(&head, "x-ember-wave-id")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                let lane: usize = header_of(&head, "x-ember-wave-lane")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                let lanes: usize = header_of(&head, "x-ember-wave-lanes")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0);
                seen.lock().unwrap().push((wave, lane, lanes));
                if fail_lane == Some(lane) {
                    (
                        "500 Internal Server Error",
                        "{\"error\":\"refused prompt\"}".to_string(),
                    )
                } else {
                    ("200 OK", format!("{{\"lane\":{lane}}}"))
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A rank that answers one whole JSON body, except for one lane, which it
/// answers with `variant`. `differ_lane` is read from the wave-lane header,
/// so a four-rank cohort differs on exactly that lane and agrees elsewhere.
/// `/internal/record` answers `digest`; when `lane_record` is set,
/// `/internal/lane` answers that per-lane token witness.
pub(super) fn lane_variant_rank(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
) -> u16 {
    lane_variant_rank_with(body, variant, differ_lane, digest, None)
}

/// [`lane_variant_rank`] whose `/internal/lane` answers a token witness.
pub(super) fn lane_record_rank(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
    lane_digest: &'static str,
    lane_tokens: usize,
) -> u16 {
    lane_variant_rank_with(
        body,
        variant,
        differ_lane,
        digest,
        Some((lane_digest, lane_tokens)),
    )
}

pub(super) fn lane_variant_rank_with(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
    lane_record: Option<(&'static str, usize)>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind variant rank");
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
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else if path.starts_with("/internal/lane") {
                match lane_record {
                    Some((lane_digest, lane_tokens)) => (
                        "200 OK",
                        serde_json::json!({
                            "digest": lane_digest,
                            "tokens": lane_tokens,
                            "usage": lane_tokens,
                            "exact": true,
                        })
                        .to_string(),
                    ),
                    None => (
                        "404 Not Found",
                        "{\"error\":\"no lane record\"}".to_string(),
                    ),
                }
            } else {
                let lane = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                if lane == differ_lane {
                    ("200 OK", variant.to_string())
                } else {
                    ("200 OK", body.to_string())
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A rank for a mixed wave (one buffered lane, one relayed stream). Lane 0
/// answers a per-lane 500 when `refuse_buffered`, otherwise a whole JSON
/// body; lane 1 answers `frames` as SSE. Both answer `/internal/record`
/// with `digest`, so a wave whose lanes are all 200 can run the witness.
pub(super) fn mixed_wave_rank(frames: &'static str, digest: &'static str, refuse_buffered: bool) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mixed rank");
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
            let (status, content_type, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    "application/json",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else {
                let lane: usize = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(usize::MAX);
                if lane == 0 {
                    if refuse_buffered {
                        (
                            "500 Internal Server Error",
                            "application/json",
                            "{\"error\":{\"code\":\"sampler_refused\"}}".to_string(),
                        )
                    } else {
                        ("200 OK", "application/json", "{\"lane\":0}".to_string())
                    }
                } else {
                    ("200 OK", "text/event-stream", frames.to_string())
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    port
}

/// Build a wave of `lanes` client/server pairs and return the client ends.
pub(super) fn wave_clients(lanes: usize) -> (Vec<Incoming>, Vec<TcpStream>) {
    let mut wave = Vec::new();
    let mut clients = Vec::new();
    for _ in 0..lanes {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::Tcp(server),
            request: Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                stream: false,
            },
            head_at: Instant::now(),
        });
        clients.push(client);
    }
    (wave, clients)
}

pub(super) fn read_client(mut client: TcpStream) -> String {
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut response = Vec::new();
    let _ = client.read_to_end(&mut response);
    String::from_utf8_lossy(&response).to_string()
}

/// Every rank receives every lane, in lane order and with the same wave id;
/// each client receives its own lane's body.
#[test]
pub(super) fn a_wave_reaches_every_rank_in_lane_order_and_publishes_per_lane() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(4);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "{response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        let lanes: Vec<usize> = seen.iter().map(|(_, lane, _)| *lane).collect();
        assert_eq!(lanes, vec![0, 1, 2, 3]);
        assert!(seen.iter().all(|(_, _, lanes)| *lanes == 4));
        assert!(seen.iter().all(|(wave, _, _)| *wave == seen[0].0));
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The GSM8K wave shape: 32 distinct clients, one lane each. Every client
/// must receive its own lane's body, and every rank must see the complete
/// 0..31 set in lane order. A response that reaches another client is the
/// cross-assignment the accuracy run measured.
#[test]
pub(super) fn a_32_lane_wave_publishes_each_lane_its_own_body() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(32);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "client {lane} received another lane's body: {response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        let lanes: Vec<usize> = seen.iter().map(|(_, lane, _)| *lane).collect();
        assert_eq!(lanes, (0..32).collect::<Vec<_>>());
        assert!(seen.iter().all(|(_, _, lanes)| *lanes == 32));
        assert!(seen.iter().all(|(wave, _, _)| *wave == seen[0].0));
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The public front bounds the body it buffers before forwarding it. The
/// rank ports already refuse a body over 32 MiB; without this, the front was
/// the only unbounded reader in the chain. The refusal is typed, so the
/// committed answer is `413 request_too_large` and not the generic
/// malformed-request `400 bad_request`.
#[test]
pub(super) fn an_oversized_public_request_body_is_refused_before_it_is_buffered() {
    let (mut server, mut client) = pair();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        MAX_BODY + 1
    );
    client.write_all(head.as_bytes()).expect("write head");
    let error = match read_request(&mut server) {
        Ok(_) => panic!("an oversized body must not be buffered"),
        Err(error) => error,
    };
    assert!(
        error.downcast_ref::<RequestTooLarge>().is_some(),
        "a body past the bound is a typed refusal: {error}"
    );
    let (code, kind) = read_failure_status(&error);
    assert_eq!((code, kind), (413, "request_too_large"), "{error}");
    let mut wire = Vec::new();
    write_json_error(&mut wire, code, kind, &error.to_string());
    let wire = String::from_utf8(wire).expect("utf-8 error body");
    assert!(wire.starts_with("HTTP/1.1 413 Payload Too Large"), "{wire}");
    assert!(wire.contains("request_too_large"), "{wire}");
    assert!(!wire.contains("400 Bad Request"), "{wire}");
}

/// A one-lane wave is tagged like any other cohort. The tag is what routes
/// it to `take_queued_wave` + `handle_batch`, where the per-lane admission
/// plan can restore a prefix every rank holds. An untagged lane took the
/// single-request path, which forces `allow_hit = false` under a world
/// (`reason: "plan"`) and re-prefilled 164k tokens; the acceptance replay's
/// 26 `plan` misses were exactly its 22 warm-up + 4 measured one-lane
/// cohorts. `--max-batch 1` still passes the front's lane-count check.
#[test]
pub(super) fn a_one_lane_wave_is_tagged_like_any_cohort() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let response = read_client(clients.remove(0));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(
        response.ends_with("{\"lane\":0}"),
        "the lone lane keeps its index: {response}"
    );
    let seen0 = seen0.lock().unwrap().clone();
    let seen1 = seen1.lock().unwrap().clone();
    assert_eq!(seen0.len(), 1);
    assert_eq!(seen1.len(), 1);
    assert_eq!((seen0[0].1, seen0[0].2), (0, 1), "lane 0 of 1");
    assert_eq!((seen1[0].1, seen1[0].2), (0, 1), "lane 0 of 1");
    assert_eq!(seen0[0].0, seen1[0].0, "one wave id on every rank");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Four-rank form of the tag check: one lane, four rank ports, every rank
/// receives the same cohort tag. This is the dispatch change that lets a
/// one-lane wave reach the per-lane admission plan on all four ranks.
#[test]
pub(super) fn a_four_rank_front_tags_a_one_lane_cohort_on_every_rank() {
    const RANKS: usize = 4;
    let mut ports = Vec::with_capacity(RANKS);
    let mut heads = Vec::with_capacity(RANKS);
    for _ in 0..RANKS {
        let (port, seen) = head_recording_rank("{\"choices\":[{\"text\":\"hi\"}]}", "aa");
        ports.push(port);
        heads.push(seen);
    }
    let (wave, clients) = wave_clients(1);
    let world = RankWorld::new(world_gpus(RANKS)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (rank, seen) in heads.iter().enumerate() {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "rank {rank} received one lane");
        let lower = seen[0].to_ascii_lowercase();
        assert!(
            lower.contains("x-ember-wave-lanes: 1"),
            "rank {rank} got no one-lane tag: {}",
            seen[0]
        );
        assert!(
            lower.contains("x-ember-wave-lane: 0"),
            "rank {rank} got no lane index: {}",
            seen[0]
        );
        assert!(
            lower.contains("x-ember-wave-id:"),
            "rank {rank} got no wave id: {}",
            seen[0]
        );
    }
    assert_eq!(clients.len(), 1);
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// One lane's per-request failure must not withhold its siblings or abort
/// the world. The ranks' completion tables deliberately disagree here; a
/// mixed wave has no publication witness to compare, and the body check
/// already proved every successful lane.
#[test]
pub(super) fn a_mixed_wave_answers_each_lane_and_keeps_the_world_up() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_rank(Arc::clone(&seen0), "aa", Some(1)),
        lane_rank(Arc::clone(&seen1), "bb", Some(1)),
    ];
    let (wave, clients) = wave_clients(3);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(responses[0].starts_with("HTTP/1.1 200"), "{}", responses[0]);
    assert!(responses[0].ends_with("{\"lane\":0}"), "{}", responses[0]);
    assert!(responses[1].starts_with("HTTP/1.1 500"), "{}", responses[1]);
    assert!(responses[1].contains("refused prompt"), "{}", responses[1]);
    assert!(responses[2].starts_with("HTTP/1.1 200"), "{}", responses[2]);
    assert!(responses[2].ends_with("{\"lane\":2}"), "{}", responses[2]);
    assert!(
        world.abort_reason().is_none(),
        "a lane failure is not a world failure: {:?}",
        world.abort_reason()
    );
}

/// A rank that answers a different lane body revokes the whole wave: every
/// client gets 502 and no lane's text is published.
#[test]
pub(super) fn a_disagreeing_wave_lane_publishes_nothing() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "bb"),
    ];
    let (wave, clients) = wave_clients(3);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for client in clients {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 502"), "{response}");
        assert!(response.contains("rank_world_disagrees"), "{response}");
    }
    assert!(world.abort_reason().is_some());
}

/// The continuous front's accept channel is bounded. A full queue returns
/// the request to the acceptor, which answers 429; it never grows an
/// unbounded accept-side backlog.
#[test]
pub(super) fn a_bounded_incoming_sink_reports_a_full_queue() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let sink = IncomingSink::Bounded(tx);
    let (first, _) = incoming("/v1/completions");
    let (second, _) = incoming("/v1/completions");
    assert!(sink.send(first).is_ok());
    assert!(sink.send(second).is_err(), "a full queue pushes back");
    drop(rx);
    let (third, _) = incoming("/v1/completions");
    assert!(sink.send(third).is_err(), "a closed queue pushes back");
}

/// A continuous front that stops because a rank failed must return the
/// abort, not `Ok()`: `main` maps `Ok` to exit status 0, which is exactly
/// the silent swarm death the GPU run showed. The accept loop observes the
/// same abort and closes the queue, so the collector can wake on the
/// disconnect before it sees the abort at the top of the loop; both paths
/// must name the abort.
#[test]
pub(super) fn a_continuous_front_returns_the_world_abort_instead_of_exiting_zero() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let abort_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_continuous(
            listener,
            Vec::new(),
            world,
            8,
            8,
            std::time::Duration::ZERO,
            4,
        )
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    abort_world.abort(1, "fake rank failure");
    let result = front.join().expect("the continuous front thread");
    let error = result.expect_err("a stopped continuous front must not return Ok");
    assert!(
        format!("{error:#}").contains("fake rank failure"),
        "the exit must name the abort: {error:#}"
    );
    assert!(
        abort_world.abort_reason().is_some(),
        "the abort stays recorded"
    );
}

/// A wave-mode front that stops because a rank failed must return the
/// abort, not `Ok()`. `main` maps `Ok` to exit status 0; the
/// replay showed exactly that silent death (`exit code 0`, then 4,105
/// connection failures). On the base this test fails because `run_wave`
/// returns `Ok()` after the accept loop sees the abort.
#[test]
pub(super) fn a_wave_front_returns_the_world_abort_instead_of_exiting_zero() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let abort_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_wave(
            listener,
            Vec::new(),
            world,
            8,
            8,
            crate::world_proxy::GatherPolicy {
                settle: std::time::Duration::ZERO,
                mode: crate::admission::SettleMode::Adaptive,
                quiet_gap: WAVE_QUIET_GAP,
                cap: WAVE_GATHER_CAP,
            },
        )
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    abort_world.abort(1, "fake rank failure");
    let result = front.join().expect("the wave front thread");
    let error = result.expect_err("a stopped wave front must not return Ok");
    assert!(
        format!("{error:#}").contains("fake rank failure"),
        "the exit must name the abort: {error:#}"
    );
    assert!(
        abort_world.abort_reason().is_some(),
        "the abort stays recorded"
    );
}

/// A stale boundary refuses only the join lanes it settled. The front must
/// publish one typed 500 for that lane even though the fake rank answered
/// 200: the refusal is the cohort's decision, not a per-rank capacity
/// difference, and the running cohort is untouched.
#[test]
pub(super) fn a_refused_stale_join_is_published_as_a_typed_500() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let port = lane_echo_rank(Arc::clone(&seen), "aa");
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let admission = world.admission();
    admission.announce_initial(1, 0, &[]).unwrap();
    admission.enter_wave(0, 1).unwrap();
    admission.set_live(0, 1);
    let local = std::collections::BTreeSet::new();
    let at_five = admission.boundary(0, 5, 8, &local).unwrap();
    assert!(at_five.stale.is_none());
    assert!(admission.announce_join(2, 1, &[false]));
    let key = crate::continuous::LaneKey::new(2, 0);
    let held: std::collections::BTreeSet<_> = [key].into_iter().collect();
    let stale = admission.boundary(0, 0, 8, &held).unwrap();
    assert_eq!(stale.stale.as_ref().map(|stale| stale.resume), Some(6));
    assert_eq!(
        admission.refusal(key).as_deref(),
        Some(
            "admission boundary moved past this join (requested step 0, world at step 6); \
                 the running cohort continued"
        )
    );
    let (wave, mut clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &[port],
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("a refused join is not a dispatch error");
    let response = read_client(clients.pop().expect("one client"));
    assert!(response.starts_with("HTTP/1.1 500"), "{response}");
    assert!(response.contains("admission_boundary_stale"), "{response}");
    assert!(
        world.abort_reason().is_none(),
        "the running cohort must stay alive"
    );
}

/// A continuous cohort is tagged even when it has one lane: the rank must
/// route it through `take_queued_wave`, because an untagged one-lane job
/// takes the serial single path and can never join a running wave.
#[test]
pub(super) fn a_continuous_one_lane_wave_is_tagged_for_the_rank() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let port = lane_echo_rank(Arc::clone(&seen), "aa");
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let admission = world.admission();
    let request = Request {
        method: "POST".into(),
        path: "/v1/completions".into(),
        headers: Vec::new(),
        body: b"{}".to_vec(),
        stream: false,
    };
    let responses = send_wave_continuous(port, std::slice::from_ref(&request), 77, &admission)
        .expect("one tagged lane");
    assert_eq!(responses.len(), 1);
    assert!(responses[0].is_some());
    assert_eq!(*seen.lock().unwrap(), vec![(77, 0, 1)]);
}

/// The continuous dispatcher writes a join cohort to every rank and
/// publishes each lane only after the ranks agree. It does not wait for a
/// previous wave: the caller announced this cohort as a join first.
#[test]
pub(super) fn a_continuous_join_cohort_reaches_every_rank_and_publishes() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    admission.announce_initial(1, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let entering = scope.spawn(|| admission.enter_wave(0, 1));
        admission.enter_wave(1, 1).unwrap();
        entering.join().unwrap().unwrap();
    });
    admission.set_live(0, 1);
    admission.set_live(1, 1);
    let (wave, mut clients) = wave_clients(2);
    assert_eq!(
        admission.announce_cohort(2, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "{response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        assert_eq!(*seen, vec![(2, 0, 2), (2, 1, 2)]);
    }
    assert!(world.abort_reason().is_none());
}

/// The four-rank metadata-only case. Rank 3 renders a different
/// unnormalised `model` on one lane while every rank's cohort record
/// (computed from the same committed rows) agrees, so the lane gets one
/// typed 502, its sibling publishes, and the world survives: an initial
/// cohort classifies a decoded difference on its own lane records.
#[test]
pub(super) fn a_four_rank_initial_metadata_only_difference_costs_one_lane() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, Some((MODEL_ONLY, 1)), &[1, 2, 3], "aa").0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(
        responses[0].starts_with("HTTP/1.1 200"),
        "the agreeing lane publishes: {}",
        responses[0]
    );
    assert!(responses[0].ends_with(OK), "{}", responses[0]);
    assert!(
        responses[1].starts_with("HTTP/1.1 502"),
        "the differing lane is answered typed: {}",
        responses[1]
    );
    assert!(
        responses[1].contains("rank_world_disagrees"),
        "{}",
        responses[1]
    );
    assert!(
        !responses[1].ends_with(MODEL_ONLY),
        "the differing lane publishes no body: {}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "a metadata-only difference must leave the world up: {:?}",
        world.abort_reason()
    );
}

/// A cohort with no exact lane record still classifies a metadata-only
/// difference on the body whitelist, exactly as a join does: one lane 502,
/// the sibling publishes, the world stays up. An inexact record is not
/// evidence of a disagreement, so nothing aborts on its absence.
#[test]
pub(super) fn a_four_rank_initial_metadata_difference_without_an_exact_record_keeps_the_world_up() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, Some((MODEL_ONLY, 1)), &[1], "aa", false).0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(
        responses[0].starts_with("HTTP/1.1 200"),
        "the agreeing lane publishes: {}",
        responses[0]
    );
    assert!(
        responses[1].starts_with("HTTP/1.1 502"),
        "the differing lane is answered typed: {}",
        responses[1]
    );
    assert!(
        responses[1].contains("rank_world_disagrees"),
        "{}",
        responses[1]
    );
    assert!(
        responses[1].contains("fallback compared the bodies"),
        "the 502 names the body gate: {}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "an inexact record must not abort the world: {:?}",
        world.abort_reason()
    );
}
