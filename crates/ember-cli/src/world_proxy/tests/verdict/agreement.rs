//! The agreement and divergence tests, moved out of `verdict.rs` unchanged.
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

/// A continuous streaming cohort whose ranks record a pre-launch failure and
/// answer rank-local refusal bodies (`PageLeaseBusy` vs `SnapshotCapacity`)
/// fails only its wave: the lane's own verdict is the typed retryable 503, the
/// world is not aborted, the record is retired, and the next cohort commits.
#[test]
pub(super) fn a_continuous_streaming_wave_failure_fails_only_its_wave() {
    let world = continuous_running_world(1);
    let admission = world.admission();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        wave_failure_rank(
            "503 Service Unavailable",
            PAGE_LEASE_BUSY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
        wave_failure_rank(
            "503 Service Unavailable",
            SNAPSHOT_CAPACITY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
    ];
    let (wave, mut clients) = streaming_wave_clients(2);
    dispatch_stream_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous streaming dispatch");
    let wave_ids = seen.lock().expect("seen wave ids").clone();
    assert!(!wave_ids.is_empty(), "the cohort reached both ranks");
    let wave_id = wave_ids[0];
    assert!(
        wave_ids.iter().all(|seen| *seen == wave_id),
        "one wave id reaches both ranks: {wave_ids:?}"
    );
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "lane {lane}: {response}"
        );
        assert!(
            response.contains("Retry-After: 1"),
            "lane {lane} must be retryable: {response}"
        );
        assert!(
            !response.contains("data: "),
            "a continuous lane that never started sends no SSE frame: {response}"
        );
        let body: serde_json::Value =
            serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap_or(""))
                .unwrap_or_else(|error| panic!("{error}: {response:?}"));
        assert_eq!(
            body["error"]["code"], "rank_world_wave_failed",
            "lane {lane}: {response}"
        );
    }
    assert!(
        world.abort_reason().is_none(),
        "a recorded pre-launch failure must not abort the continuous world"
    );
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "the continuous dispatch retires the wave's record"
    );

    // The next cohort is a fresh round: a normal streaming pair commits.
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES, "aa");
    let (next, mut next_clients) = streaming_wave_clients(2);
    dispatch_stream_wave_continuous(
        next,
        &[port0, port1],
        &world,
        &admission,
        3,
        crate::continuous::CohortKind::Join,
    )
    .expect("the next continuous streaming cohort");
    for (lane, client) in next_clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "lane {lane} after the failed wave: {response}"
        );
        assert_eq!(
            response.matches("data: [DONE]").count(),
            1,
            "lane {lane} must commit: {response}"
        );
    }
    assert!(
        world.abort_reason().is_none(),
        "the next cohort must not see the retired failure"
    );
}

/// A streaming `Initial` lane whose `/internal/lane` witness read fails before
/// its commit: the front answers typed, the body gate agrees, and the lane
/// gets one terminal `rank_world_wave_failed` frame instead of `[DONE]`.
/// The world stays up and the front writes no rank record.
#[test]
pub(super) fn a_streaming_initial_record_read_failure_fails_only_its_lane() {
    let (port0, _) = rows_streaming_rank(SSE_FRAMES, &[1], "aa");
    let port1 = failing_lane_record_rank(SSE_FRAMES, "text/event-stream", "aa");
    let ports = [port0, port1];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, mut clients) = streaming_wave_clients(1);
    dispatch_stream_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous streaming dispatch");
    let response = read_client(clients.remove(0));
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_one_terminal_error_frame(&response);
    assert!(
        response.contains("rank_world_wave_failed"),
        "the terminal frame carries the wave-failure code: {response}"
    );
    assert!(
        world.abort_reason().is_none(),
        "a streaming witness read failure must not abort the world: {:?}",
        world.abort_reason()
    );
    assert_eq!(
        world.wave_failure(1),
        None,
        "the front writes no rank record for a record read failure"
    );
}

/// The front's own record-read failure must stay local to its lane. Lane 0 is
/// all-200 and agreeing, but its `/internal/lane` read fails, so lane 0 gets
/// the typed `rank_world_wave_failed`. Lane 1 of the same wave is all-non-200
/// with two different bodies and **no rank-written record**: it must still
/// abort the world, never be downgraded by lane 0's local failure. The fake
/// ranks hold lane 1 until lane 0's client has received its terminal error,
/// ensuring lane 1 decides after lane 0's local failure.
#[test]
pub(super) fn a_front_record_read_failure_cannot_answer_a_sibling_lane() {
    const LANE_B_0: &str = "{\"error\":\"cohort refused by rank 0\"}";
    const LANE_B_1: &str = "{\"error\":\"cohort refused by rank 1\"}";
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let lane_one = Arc::new(AnswerGate::default());
    let ports = [
        wave_record_probe_rank(
            SSE_FRAMES,
            "500 Internal Server Error",
            LANE_B_0,
            "200 OK",
            Arc::clone(&lane_one),
        ),
        wave_record_probe_rank(
            SSE_FRAMES,
            "503 Service Unavailable",
            LANE_B_1,
            "500 Internal Server Error",
            Arc::clone(&lane_one),
        ),
    ];
    let (wave, mut clients) = streaming_wave_clients(2);
    let lane_a = std::thread::scope(|scope| {
        let dispatch = scope.spawn(|| {
            dispatch_stream_wave_continuous(
                wave,
                &ports,
                &world,
                &admission,
                1,
                crate::continuous::CohortKind::Initial,
            )
        });
        let release = ReleaseOnDrop(Arc::clone(&lane_one));
        let lane_a = read_client(clients.remove(0));
        drop(release);
        dispatch.join().unwrap().expect("continuous streaming cohort");
        lane_a
    });
    assert!(
        lane_a.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{lane_a}"
    );
    assert_one_terminal_error_frame(&lane_a);
    assert!(lane_a.contains("rank_world_wave_failed"), "{lane_a}");
    let lane_b = read_client(clients.remove(0));
    assert!(
        lane_b.starts_with("HTTP/1.1 503 Service Unavailable"),
        "lane B's own unproven difference must abort: {lane_b}"
    );
    assert!(lane_b.contains("Retry-After: 1"), "{lane_b}");
    assert!(
        !lane_b.contains("rank_world_wave_failed"),
        "lane 0's local read failure must not answer lane 1: {lane_b}"
    );
    let reason = world
        .abort_reason()
        .expect("lane B's all-non-200 difference must abort the world");
    assert!(reason.contains("lane 1"), "{reason}");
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
        "only the generated identifier inside the item differs"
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
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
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
    assert_retryable_abort(&text);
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
    assert_retryable_abort(&text);
    assert!(text.contains("disagrees with rank 0 aa"), "{text}");
    assert!(!text.ends_with(" OK\"}]}"), "{text}");
    assert!(world.abort_reason().is_some());
}

/// Parse one raw request through `read_request` over a real socket pair.
pub(crate) fn parse_request(path: &str, body: &str) -> Request {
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
    let (started, reading) = std::sync::mpsc::channel();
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
        std::thread::spawn(move || {
            CONTINUOUS_READ_STARTED.set(Some(started));
            send_wave_continuous(port, &[request], 1, &admission)
        })
    };
    reading
        .recv_timeout(Duration::from_secs(30))
        .expect("dispatch reached the blocking response read");
    let (mut rank, _) = listener.accept().expect("fake rank accept");
    assert!(read_fake_head(&mut rank).starts_with("POST /v1/chat/completions "));
    admission.cancel(crate::continuous::LaneKey::new(1, 0));
    drop(rank); // EOF is only possible after the cancellation.
    let result = dispatch.join().expect("dispatch thread");
    let responses = result.expect("a canceled lane is absence, not a rank failure");
    assert_eq!(responses.len(), 1);
    assert!(responses[0].is_none(), "the lane has no response");
}

#[test]
pub(super) fn zero_dom_json_comparator_matches_decode_body_across_volatile_and_edge_cases() {
    let ids: Vec<u32> = (0..4096u32).map(|i| (i * 37) % 128_000).collect();
    let base_a = serde_json::to_vec(&serde_json::json!({
        "id": "chatcmpl-ember-aaaa",
        "object": "chat.completion",
        "created": 1_700_000_001,
        "model": "deepseek-v4.1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "ok \u{1f600}",
                "tool_calls": [{"id": "call_chatcmpl-ember-aaaa_0", "type": "function", "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}}]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 4096, "completion_tokens": 2, "total_tokens": 4098},
        "ember": {"ttft_ms": 20.11, "itl_ms": [1.1, 1.2], "replay_seconds": 0.02, "snapshot_slot": 3, "prefix": "hit"},
        "engram_warm": {"state": "running", "resident_bytes": 100, "unsettled_bytes": 50, "total_bytes": 200},
        "prompt_token_ids": ids,
    }))
    .unwrap();
    let base_b = serde_json::to_vec(&serde_json::json!({
        "id": "chatcmpl-ember-bbbb",
        "object": "chat.completion",
        "created": 1_700_000_002,
        "model": "deepseek-v4.1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "ok \u{1f600}",
                "tool_calls": [{"id": "call_chatcmpl-ember-bbbb_0", "type": "function", "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}}]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 4096, "completion_tokens": 2, "total_tokens": 4098},
        "ember": {"ttft_ms": 21.85, "itl_ms": [2.4, 2.5], "replay_seconds": 0.03},
        "engram_warm": {"state": "done", "resident_bytes": 200, "unsettled_bytes": 0, "total_bytes": 200},
        "prompt_token_ids": ids,
    }))
    .unwrap();
    assert_eq!(
        json_objects_agree_fast(&base_a, &base_b),
        Some(true),
        "volatile-only differences including optional ember diagnostics must take the fast path"
    );
    assert_eq!(compare_bodies(&base_a, &base_b), BodyAgreement::Agree);

    // Every tricky case must match `decode_body` identically: never a false Agree!
    let pairs: &[(&[u8], &[u8], BodyAgreement)] = &[
        (
            br#"{"x":12,"ttft_ms":1}"#,
            br#"{"x":123,"ttft_ms":2}"#,
            BodyAgreement::Disagree,
        ),
        (
            br#"{"prompt_token_ids":[1,2,3],"ttft_ms":1}"#,
            br#"{"prompt_token_ids":[1,2,4],"ttft_ms":2}"#,
            BodyAgreement::Disagree,
        ),
        (
            br#"{"prompt_token_ids":[1,2,BAD],"ttft_ms":1}"#,
            br#"{"prompt_token_ids":[1,2,BAD],"ttft_ms":2}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"ember":{"snapshot_slot":1,},"x":1}"#,
            br#"{"ember":{},"x":1}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"s":"\uD800","ttft_ms":1}"#,
            br#"{"s":"\uD800","ttft_ms":2}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"s":"\uD83D\uDE00","ttft_ms":1}"#,
            br#"{"s":"\uD83D\uDE00","ttft_ms":2}"#,
            BodyAgreement::Agree,
        ),
        (
            br#"{"engram_warm":{"state":"a","total_bytes":100}}"#,
            br#"{"engram_warm":{"state":"b","total_bytes":200}}"#,
            BodyAgreement::Disagree,
        ),
        (
            br#"{"a":1,"ttft_ms":1}"#,
            br#"{"ttft_ms":2,"a":1}"#,
            BodyAgreement::Agree,
        ),
        (
            br#"{"prompt_token_ids":[0,01,2],"ttft_ms":1}"#,
            br#"{"prompt_token_ids":[0,01,2],"ttft_ms":2}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"prompt_token_ids":[1,2,],"ttft_ms":1}"#,
            br#"{"prompt_token_ids":[1,2,],"ttft_ms":2}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"prompt_token_ids":[0, 1, -2, 3.5],"ttft_ms":1}"#,
            br#"{"prompt_token_ids":[0, 1, -2, 3.5],"ttft_ms":2}"#,
            BodyAgreement::Agree,
        ),
        // Exponents, signed zeros, duplicate keys, control bytes, trailing
        // garbage, and non-volatile fields inside `engram_warm`.
        (
            br#"{"x":1e2,"ttft_ms":1}"#,
            br#"{"x":100.0,"ttft_ms":2}"#,
            BodyAgreement::Agree,
        ),
        (
            br#"{"x":1e2,"ttft_ms":1}"#,
            br#"{"x":100,"ttft_ms":2}"#,
            BodyAgreement::Disagree,
        ),
        (
            br#"{"x":-0.0,"ttft_ms":1}"#,
            br#"{"x":0.0,"ttft_ms":2}"#,
            BodyAgreement::Agree,
        ),
        (
            br#"{"x":-0,"ttft_ms":1}"#,
            br#"{"x":0,"ttft_ms":2}"#,
            BodyAgreement::Disagree,
        ),
        (
            br#"{"a":1,"a":2,"ttft_ms":1}"#,
            br#"{"a":9,"a":2,"ttft_ms":2}"#,
            BodyAgreement::Agree,
        ),
        (
            br#"{"a":1,"a":2,"ttft_ms":1}"#,
            br#"{"a":1,"a":3,"ttft_ms":2}"#,
            BodyAgreement::Disagree,
        ),
        (
            b"{\"s\":\"a\x01b\",\"ttft_ms\":1}",
            b"{\"s\":\"a\x01b\",\"ttft_ms\":2}",
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"x":1,"ttft_ms":1} trailing"#,
            br#"{"x":1,"ttft_ms":2} trailing"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"engram_warm":{"state":"a","elapsed_ms":1}}"#,
            br#"{"engram_warm":{"state":"b","elapsed_ms":2}}"#,
            BodyAgreement::Disagree,
        ),
        // Mantissa + exponent finite f64 overflow must never falsely agree:
        // `serde_json` rejects `9999999999e299` and `-1.8e308` as out of range.
        (
            br#"{"ttft_ms":9999999999e299}"#,
            br#"{"ttft_ms":1}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"ttft_ms":-1.8e308,"x":1}"#,
            br#"{"ttft_ms":1,"x":1}"#,
            BodyAgreement::Undecodable,
        ),
        (
            br#"{"ttft_ms":1e-5,"x":1}"#,
            br#"{"ttft_ms":2e-5,"x":1}"#,
            BodyAgreement::Agree,
        ),
    ];
    assert_eq!(
        json_objects_agree_fast(br#"{"ttft_ms":1e-5,"x":1}"#, br#"{"ttft_ms":2e-5,"x":1}"#,),
        Some(true),
        "valid finite scientific notation stays on the fast path"
    );
    for (a, b, expected) in pairs {
        let fast = json_objects_agree_fast(a, b);
        if *expected != BodyAgreement::Agree {
            assert_ne!(
                fast,
                Some(true),
                "fast path falsely agreed on {:?} vs {:?}",
                String::from_utf8_lossy(a),
                String::from_utf8_lossy(b)
            );
        }
        assert_eq!(
            compare_bodies(a, b),
            *expected,
            "mismatch on {:?} vs {:?}",
            String::from_utf8_lossy(a),
            String::from_utf8_lossy(b)
        );
    }

    // Nesting-depth boundary: fast path falls back conservatively before
    // `serde_json`'s 128-container limit, so 127 total containers agree while
    // 128 total containers stay Undecodable just like `decode_body`.
    let make_nested = |total_containers: usize, created: u64| -> Vec<u8> {
        let mut s = format!("{{\"created\":{created},\"x\":");
        let nested = total_containers.saturating_sub(1);
        for _ in 0..nested {
            s.push_str("{\"a\":");
        }
        s.push('1');
        for _ in 0..nested {
            s.push('}');
        }
        s.push('}');
        s.into_bytes()
    };
    for total in [62usize, 63, 64, 65, 126, 127, 128, 129] {
        let a = make_nested(total, 1);
        let b = make_nested(total, 2);
        let ref_verdict = match (decode_body(&a), decode_body(&b)) {
            (Some(da), Some(db)) if da == db => BodyAgreement::Agree,
            (Some(_), Some(_)) => BodyAgreement::Disagree,
            _ => BodyAgreement::Undecodable,
        };
        if total >= 65 {
            assert_eq!(
                json_objects_agree_fast(&a, &b),
                None,
                "depth {total} must fall back conservatively to decode_body"
            );
        }
        assert_eq!(
            compare_bodies(&a, &b),
            ref_verdict,
            "nesting depth {total} diverged from decode_body"
        );
    }
    assert_eq!(
        compare_bodies(&make_nested(127, 1), &make_nested(127, 2)),
        BodyAgreement::Agree
    );
    assert_eq!(
        compare_bodies(&make_nested(128, 1), &make_nested(128, 2)),
        BodyAgreement::Undecodable
    );
}

#[test]
pub(super) fn compare_lane_reuses_first_body_cache_across_peers_and_fallback_cases() {
    let wrap = |body: &[u8]| -> Response {
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);
        parse_response(raw).unwrap()
    };
    let ids: Vec<u32> = (0..512u32).map(|i| (i * 19) % 64_000).collect();
    let make_ok = |rank: usize| -> Response {
        let body = serde_json::to_vec(&serde_json::json!({
            "id": format!("chatcmpl-ember-{rank:04x}"),
            "created": 1_700_000_000 + rank as u64,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "ember": {"ttft_ms": 10.0 + rank as f64 * 0.25},
            "prompt_token_ids": ids,
        }))
        .unwrap();
        wrap(&body)
    };

    // 1. All 4 ranks agree on the fast path; peers 2 and 3 reuse rank 0's
    //    validated `prompt_token_ids` span.
    let ok_ranks: Vec<Response> = (0..4).map(make_ok).collect();
    assert!(matches!(
        compare_lane(&ok_ranks[0], ok_ranks.iter().enumerate().skip(1), false),
        LaneComparison::Agree
    ));

    // 2. Mixed peers: rank 1 hits fast path (populating `valid_span`), rank 2
    //    reorders keys (falls back to `decode_body`, populating `decoded`,
    //    agrees), rank 3 reorders keys and changes content (reuses cached
    //    `decoded` and reports Differs on rank 3 only).
    let ids_json = serde_json::to_string(&ids).unwrap();
    let reordered_ok = wrap(
        format!(
            "{{\"prompt_token_ids\":{ids_json},\"ember\":{{\"ttft_ms\":12.5}},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"ok\"}},\"finish_reason\":\"stop\"}}],\"created\":1700000002,\"id\":\"chatcmpl-ember-0002\"}}"
        )
        .as_bytes(),
    );
    let reordered_diff = wrap(
        format!(
            "{{\"prompt_token_ids\":{ids_json},\"ember\":{{\"ttft_ms\":13.5}},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"drift\"}},\"finish_reason\":\"stop\"}}],\"created\":1700000003,\"id\":\"chatcmpl-ember-0003\"}}"
        )
        .as_bytes(),
    );
    match compare_lane(
        &ok_ranks[0],
        [(1, &ok_ranks[1]), (2, &reordered_ok), (3, &reordered_diff)],
        false,
    ) {
        LaneComparison::Differs { ranks } => {
            assert_eq!(ranks.len(), 1);
            assert_eq!(ranks[0].0, 3);
        }
        other => panic!(
            "expected Differs on rank 3, got {:?}",
            std::mem::discriminant(&other)
        ),
    }

    // 3. Overflowing scientific notation in a volatile field stays Undecodable.
    let overflow = wrap(br#"{"ttft_ms":9999999999e299,"x":1}"#);
    let finite = wrap(br#"{"ttft_ms":1,"x":1}"#);
    assert!(matches!(
        compare_lane(&finite, [(1, &overflow), (2, &finite)], false),
        LaneComparison::Undecodable { rank: 1, .. }
    ));

    // 4. 128 total nested containers stay Undecodable across peers even when
    //    only `created` differs.
    let deep = |created: u64| -> Response {
        let mut s = format!("{{\"created\":{created},\"x\":");
        for _ in 0..127 {
            s.push_str("{\"a\":");
        }
        s.push('1');
        for _ in 0..127 {
            s.push('}');
        }
        s.push('}');
        wrap(s.as_bytes())
    };
    let d0 = deep(1);
    let d1 = deep(2);
    let d2 = deep(3);
    assert!(matches!(
        compare_lane(&d0, [(1, &d1), (2, &d2)], false),
        LaneComparison::Undecodable { rank: 1, .. }
    ));
}

#[test]
#[ignore = "timed CPU receipt, not an assertion about card throughput"]
pub(super) fn bench_four_rank_173k_prompt_token_ids_verdict_cost() {
    let ids: Vec<u32> = (0..173_000u32)
        .map(|i| (i.wrapping_mul(2654435761)) % 128_000)
        .collect();
    let make_resp = |rank: usize| {
        let body = serde_json::to_vec(&serde_json::json!({
            "id": format!("chatcmpl-ember-{rank:04x}"),
            "object": "chat.completion",
            "created": 1_700_000_000 + rank as u64,
            "model": "deepseek-v4.1",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 173_000, "completion_tokens": 2, "total_tokens": 173_002},
            "ember": {"ttft_ms": 20.1 + rank as f64 * 0.37, "itl_ms": [1.1], "replay_seconds": 0.02},
            "prompt_token_ids": ids,
        }))
        .unwrap();
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(&body);
        parse_response(raw).unwrap()
    };
    let resps: Vec<Response> = (0..4).map(make_resp).collect();
    // Warmup + verify parity
    assert!(matches!(
        compare_lane(&resps[0], resps.iter().enumerate().skip(1), false),
        LaneComparison::Agree
    ));
    let mut fast_times = Vec::new();
    for _ in 0..11 {
        let t0 = Instant::now();
        let cmp = compare_lane(&resps[0], resps.iter().enumerate().skip(1), false);
        assert!(matches!(cmp, LaneComparison::Agree));
        fast_times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    fast_times.sort_by(|a, b| a.total_cmp(b));

    // Reference legacy cost: 6x decode_body (3 peers * 2 parses)
    let mut dom_times = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for other in &resps[1..] {
            let a = decode_body(resps[0].body());
            let b = decode_body(other.body());
            assert_eq!(a, b);
        }
        dom_times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    dom_times.sort_by(|a, b| a.total_cmp(b));
    let fast_med = fast_times[fast_times.len() / 2];
    let dom_med = dom_times[dom_times.len() / 2];
    eprintln!(
        "[ verdict bench ] 4-rank 173k prompt_token_ids ({} KiB/rank): legacy 6x decode_body={dom_med:.2} ms -> zero-DOM compare_lane={fast_med:.2} ms ({:.1}x faster)",
        resps[0].body().len() / 1024,
        dom_med / fast_med
    );
}
