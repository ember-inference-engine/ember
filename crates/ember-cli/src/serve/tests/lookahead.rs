//! The `lookahead` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
/// Blocker 2: `/v1/completions` and every other deferred
/// row) takes the single path on every rank, and the world front forwards
/// it to all of them. That path has no step plan, so a world forces one
/// deterministic ladder: no prefix hit, no session checkpoint and no
/// rank-local speculative arm. Here four rank servings — the state a
/// `--gpus` boot gives each rank — serve the same request, one of them with
/// a resident prefix that would otherwise hit; the responses are identical
/// and no rank restored.
#[test]
fn a_four_rank_world_forces_the_completions_single_path_onto_one_ladder() {
    use crate::contract_stage::Resume;

    const RANKS: usize = 4;
    let page = 16usize;
    let (tokenizer, _) = replay_tokenizer();
    let prompt = "a".repeat(40);
    let ids = text_tokens(&tokenizer, &prompt);
    // `/v1/completions` prefixes the publisher's BOS, so the request's
    // ids are one longer than the encoded prompt.
    let bos = packaged_bos(&tokenizer, &ember_core::FrontendSettings::default())
        .expect("replay tokenizer packages a BOS");
    let mut request_ids = ids.clone();
    request_ids.insert(0, bos);
    let completion = crate::contract_stage::pending_page_cpu::completions(3, &[], 1)
        .pop()
        .expect("one completion");
    let rank_serving = |rank: usize, world: bool| {
        let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
        serving.world = world;
        serving.rank = rank;
        serving.page_tokens = page;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.prefix_boot = Some(test_boot(0x11, page as u32));
        serving.snapshot_row_lo = 1;
        serving.slot_lo = 1;
        serving.slot_hi = 8;
        serving.next_slot = 1;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: "snapshot1".to_string(),
                kind: 3,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        serving
    };
    let mut ranks: Vec<Serving> = (0..RANKS).map(|rank| rank_serving(rank, true)).collect();
    // Rank 1 holds a matching resident entry: without the world forcing
    // the miss it would restore 32 tokens and stage a different ladder.
    // The store runs on the legacy prefix path (the session path verifies
    // the answer round-trip, which is not part of this fixture).
    ranks[1].session_cache = false;
    assert!(
        ranks[1].prefix_store(
            &request_ids[..32],
            32,
            32,
            false,
            2,
            0,
            &[],
            None,
            3,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false
        ),
        "the rank's fixture entry stores"
    );
    ranks[1].session_cache = true;
    // The world front mints one stamp and writes it to every rank; the
    // direct helper reproduces that so the ids can be compared.
    const STAMP: &str = "X-Ember-Request-Stamp: 1.abcdef\n";
    let body = serde_json::json!({"prompt": prompt, "max_tokens": 4});
    let responses: Vec<String> = ranks
        .iter_mut()
        .map(|serving| {
            run_handle_request_with_headers(serving, "/v1/completions", body.clone(), STAMP)
        })
        .collect();
    for rank in 1..RANKS {
        assert_eq!(
            responses[rank], responses[0],
            "rank {rank} answered differently"
        );
    }
    for (rank, serving) in ranks.iter().enumerate() {
        assert_eq!(
            serving.metrics.session_admission_hits, 0,
            "rank {rank} restored a rank-local prefix in a world"
        );
        assert_eq!(serving.metrics.session_admission_misses, 1);
    }

    // The control: the same entry and request without the world flag is a
    // hit, so the zero above is the world's decision, not an empty cache.
    let mut control = rank_serving(0, false);
    control.session_cache = false;
    assert!(control.prefix_store(
        &request_ids[..32],
        32,
        32,
        false,
        2,
        0,
        &[],
        None,
        3,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false
    ));
    control.session_cache = true;
    let _ = run_handle_request_with_headers(&mut control, "/v1/completions", body, STAMP);
    assert_eq!(control.metrics.session_admission_hits, 1);

    let resume = Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 2,
        generation: 1,
        page_base: 0,
    };
    let world_names: Vec<Vec<String>> = ranks
        .iter()
        .map(|serving| {
            serving
                .plan_ladder(
                    31,
                    4,
                    &resume,
                    &[],
                    None,
                    false,
                    !serving.world,
                    16,
                    false,
                    true,
                )
                .expect("world ladder")
                .0
        })
        .collect();
    for names in &world_names {
        assert_eq!(names, &world_names[0], "the four ranks stage one ladder");
        assert!(
            !names.iter().any(|name| name.starts_with("snapshot")),
            "a world single request stages no rank-local checkpoint: {names:?}"
        );
    }
    let control_names = control
        .plan_ladder(31, 4, &resume, &[], None, false, true, 16, false, true)
        .expect("control ladder")
        .0;
    assert!(
        control_names.iter().any(|name| name == "snapshot1"),
        "the control package schedules the checkpoint: {control_names:?}"
    );
}

/// The Anthropic and Responses surfaces are lanes on a four-rank world: two
/// `/v1/messages` rows share one wave and the row whose prompt matches the
/// resident session entry restores it. Before this change
/// `batchable_chat_request` named only `/v1/chat/completions`, so both rows
/// went `handle_batch_inner` → `DeferredWave` → `Serving::handle`, one at a
/// time, and a local restore could never be planned.
///
/// The entry is seeded through the legacy prefix path (the session store
/// verifies an answer round-trip a scripted replay has no request for),
/// exactly as `a_four_rank_world_forces_the_completions_single_path_onto_one_ladder`
/// seeds the entry its control restores. It sits at page 32, not page 0: on
/// a static-slice boot the restoring lane's destination window includes its
/// answer page, so a fresh lane placed directly after a base-0 entry would
/// overlap that window and `prefix_admit` would (correctly) demote the hit
/// to a miss. A disjoint base lets the wave carry one cold and one
/// restoring lane, which is the production shape.
#[test]
fn a_four_rank_world_batches_messages_rows_and_restores_the_shared_prefix() {
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    const PAGE: usize = 16;
    /// The page the resident entry owns, disjoint from the cold row's
    /// window (see the test's store note).
    const SHARED_BASE: i64 = 32;

    // One row diverges before the shared prefix (a miss), the second repeats
    // it (the resident hit). The order matters: the hit is the second row.
    let miss = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "another context ".repeat(12)}],
    });
    let hit = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "shared context ".repeat(12)}],
    });
    // The prompt ids the seam derives for the hit row: the same canonical
    // body and template render the lane runs.
    let probe = session_store_serving(PAGE);
    let hit_plan = messages_plan_stamped(&hit, &RequestStamp::now(), false).expect("hit plan");
    let hit_canonical = protocols::messages_chat_body(&hit_plan.request);
    let hit_ids = chat_input(
        &probe,
        probe.tokenizer.as_ref(),
        &hit_canonical,
        "/v1/messages",
    )
    .expect("the hit prompt admits")
    .ids;
    let span = hit_ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span >= PAGE, "the fixture prompt needs a whole page");
    let miss_body = serde_json::to_vec(&miss).expect("miss json");
    let hit_body = serde_json::to_vec(&hit).expect("hit json");
    // The second row is DeepSeek's alias spelling: same handler, and its
    // one relaxation (a request without `anthropic-version`) must still
    // reach the wave as a lane.
    let native_headers = "x-ember-request-stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let alias_headers = "x-ember-request-stamp: 1.abcdef\n";

    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        std::time::Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = Arc::new(Barrier::new(RANKS));
    let results: Vec<(Vec<String>, u64, u64, Vec<f64>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let plan_world = Arc::clone(&plan_world);
                let ready = Arc::clone(&ready);
                let hit_ids = hit_ids.clone();
                let miss_body = miss_body.clone();
                let hit_body = hit_body.clone();
                scope.spawn(move || {
                    let mut serving = session_store_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.snapshot_row_lo = 1;
                    serving.slot_lo = 1;
                    serving.slot_hi = 8;
                    serving.next_slot = 1;
                    serving.max_batch = 4;
                    serving.scripted_decode = true;
                    // The resident entry every rank restores.
                    serving.session_cache = false;
                    assert!(
                        serving.prefix_store(
                            &hit_ids,
                            span,
                            span,
                            false,
                            2,
                            SHARED_BASE,
                            &[],
                            None,
                            SHARED_BASE as usize + span.div_ceil(PAGE) + 1,
                            StateArm::Dense,
                            &[],
                            false,
                        ),
                        "rank {rank} stores the shared prefix"
                    );
                    serving.session_cache = true;
                    serving.begin_wave(1);
                    let (miss_server, miss_client) = pair();
                    let (hit_server, hit_client) = pair();
                    let rows = vec![
                        BatchRow {
                            stream: miss_server.stream,
                            method: "POST".to_string(),
                            path: "/v1/messages".to_string(),
                            body: miss_body,
                            headers: native_headers.to_string(),
                            enqueued_at: std::time::Instant::now(),
                        },
                        BatchRow {
                            stream: hit_server.stream,
                            method: "POST".to_string(),
                            path: "/anthropic/v1/messages".to_string(),
                            body: hit_body,
                            headers: alias_headers.to_string(),
                            enqueued_at: std::time::Instant::now(),
                        },
                    ];
                    let (_tx, work) = mpsc::channel::<Job>();
                    let mut queue = crate::admission::Queue::new();
                    ready.wait();
                    if let Err(failure) = serving.handle_batch(rows, &work, &mut queue, None) {
                        panic!("rank {rank} wave failed: {failure:?}");
                    }
                    let replies = [read_reply(miss_client), read_reply(hit_client)];
                    let bodies: Vec<String> = replies
                        .iter()
                        .map(|reply| {
                            assert!(
                                status_line(reply).starts_with("HTTP/1.1 200"),
                                "rank {rank}: {reply}"
                            );
                            let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
                            body.to_string()
                        })
                        .collect();
                    let widths = vec![
                        serving.metrics.decode_lanes.count as f64,
                        serving.metrics.decode_lanes.sum,
                    ];
                    (
                        bodies,
                        serving.metrics.session_admission_hits,
                        serving.metrics.session_admission_misses,
                        widths,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    let (bodies, hits, misses, widths) = &results[0];
    for (rank, row) in results.iter().enumerate().skip(1) {
        assert_eq!(&row.0, bodies, "rank {rank} answered different bodies");
        assert_eq!(row.1, *hits, "rank {rank} counted a different hit total");
        assert_eq!(row.2, *misses, "rank {rank} counted a different miss total");
        assert_eq!(&row.3, widths, "rank {rank} ran a different decode shape");
    }
    assert_eq!((*hits, *misses), (1, 1), "one row restored, one missed");
    assert_eq!(
        widths,
        &vec![1.0, 2.0],
        "both rows were admitted in one wave: one two-lane decode step"
    );
    let miss_body: serde_json::Value =
        serde_json::from_str(&bodies[0]).expect("an Anthropic message");
    let hit_body: serde_json::Value =
        serde_json::from_str(&bodies[1]).expect("an Anthropic message");
    for body in [&miss_body, &hit_body] {
        assert_eq!(body["type"], "message", "{body}");
        assert_eq!(body["role"], "assistant");
        assert_eq!(body["content"][0]["type"], "text");
    }
    assert_eq!(
        miss_body["usage"]["cache_read_input_tokens"], 0,
        "the diverging row restored nothing: {miss_body}"
    );
    assert_eq!(
        hit_body["usage"]["cache_read_input_tokens"], span,
        "the second Messages row restored the session entry: {hit_body}"
    );
    assert_eq!(
        hit_body["usage"]["input_tokens"],
        hit_ids.len() as u64 - span as u64,
        "a restored prefix is reported as cache read, not input"
    );
}

/// A batched Messages/Responses stream renders the single path's bytes: the
/// seam normalizes the row, and the lane's named lifecycle (start, deltas,
/// stop, terminal usage) must equal the HTTP handler's for the same request,
/// stamp and token script. A shape that drifted would fail here.
#[test]
fn a_batched_protocol_stream_renders_the_single_paths_bytes() {
    let (tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i", "!"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let headers = "x-ember-request-stamp: 1.abcdef\n";
    for (path, body, extra_headers) in [
        (
            "/v1/messages",
            serde_json::json!({
                "model": "replay-model",
                "max_tokens": 8,
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }),
            "anthropic-version: 2023-06-01\n",
        ),
        (
            "/v1/responses",
            serde_json::json!({
                "model": "replay-model",
                "max_output_tokens": 8,
                "stream": true,
                "input": [{"role": "user", "content": "hi"}],
            }),
            "",
        ),
    ] {
        let headers = format!("{headers}{extra_headers}");
        let single = run_handle_request_with_headers(
            &mut replay_serving(false, &tokens, true),
            path,
            body.clone(),
            &headers,
        );
        assert!(
            status_line(&single).starts_with("HTTP/1.1 200"),
            "{path}: {single}"
        );
        let (_, single_body) = single.split_once("\r\n\r\n").expect("headers and body");
        assert!(
            !single_body.contains("[DONE]"),
            "{path}: this surface has no sentinel: {single_body}"
        );

        // The lane the batch seam admits for the same row.
        let mut serving = replay_serving(false, &tokens, true);
        let (mut conn, client) = pair();
        let bytes = serde_json::to_vec(&body).expect("request json");
        let lane = prepare_batch_lane(&mut serving, &mut conn, &headers, &bytes, path)
            .unwrap_or_else(|| panic!("{path}: the row admits as a lane"));
        let BatchLane {
            input,
            req,
            reply,
            stamp,
        } = lane;
        let mut live = test_live(conn);
        live.reply = reply;
        live.req = req;
        live.ids = input.ids;
        live.budget = input.budget.max(1) as u32;
        live.streaming = input.streaming;
        live.reasoning_expected = input.reasoning_expected;
        live.chunk = ChunkMeta::stamped(&serving.model_id, &stamp);
        // The scripted run ends on a stop id, so the answer's finish reason
        // is the same on both paths.
        live.stopped = true;
        live.sink.begin_sse().expect("commit the SSE header");
        for index in 0..tokens.len() {
            live.out = tokens[..=index].to_vec();
            stream_delta(&mut live, &tokenizer, index + 1 == tokens.len())
                .unwrap_or_else(|error| panic!("{path} delta {index}: {error:#}"));
        }
        assert!(
            serving.finish_lane(live, &mut None).is_none(),
            "{path}: the lane finished without a pending world fact"
        );
        let lane_reply = read_reply(client);
        let (_, lane_body) = lane_reply.split_once("\r\n\r\n").expect("headers and body");
        assert_eq!(
            lane_body, single_body,
            "{path}: the batch lane's stream must be the single path's bytes"
        );
    }
}

/// The batch seam resolves a Files API `document` block before the Messages
/// parser, exactly as `handle` does.
///
/// Only the single path called `resolve_message_blocks`, so a wave row
/// carrying the `document`/`file_id` block chat-demo sends for an upload
/// answered `unsupported content block type document` while the same row on
/// the single path rendered the file's text.
#[test]
fn a_batch_lane_resolves_a_document_block_from_the_files_store() {
    let (tokenizer, _ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &[], false);
    let headers = "x-ember-request-stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let scope = files::scope(headers);
    let boundary = "batch-document";
    let mut upload = Vec::new();
    upload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
                 user_data\r\n"
        )
        .as_bytes(),
    );
    upload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"notes.md\"\r\nContent-Type: text/markdown\r\n\r\n"
        )
        .as_bytes(),
    );
    upload.extend_from_slice(b"# Notes\n\nfixture body\n");
    upload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let upload_headers = format!("content-type: multipart/form-data; boundary={boundary}\n");
    let file = files::upload(&serving.files, &upload, &upload_headers, &scope)
        .expect("the upload is stored");
    let id = file["id"].as_str().expect("a file id").to_string();

    let request = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "read this"},
            {"type": "document", "source": {"type": "file", "file_id": id}},
        ]}],
    });
    let bytes = serde_json::to_vec(&request).expect("request json");
    let (mut conn, _client) = pair();
    let lane = prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/messages")
        .expect("the document row admits as a lane");
    let prompt = tokenizer
        .decode_visible(&lane.input.ids)
        .expect("the prompt decodes");
    assert!(prompt.contains("read this"), "{prompt}");
    assert!(
        prompt.contains("[document: notes.md]\n# Notes"),
        "the upload's text is inlined into the prompt: {prompt}"
    );
    assert!(prompt.contains("fixture body"), "{prompt}");
    let canonical = lane.req["messages"][0]["content"]
        .as_str()
        .expect("the canonical chat body's turn is one text string");
    assert!(canonical.contains("# Notes"), "{canonical}");
    assert_eq!(lane.req["stream"], false);

    // An id the store does not hold is the single path's typed refusal,
    // not a lane: the resolver runs before admission.
    let stale = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": [
            {"type": "document", "source": {"type": "file", "file_id": "file-api-stale"}},
        ]}],
    });
    let stale_bytes = serde_json::to_vec(&stale).expect("request json");
    let (mut stale_conn, stale_client) = pair();
    assert!(
        prepare_batch_lane(
            &mut serving,
            &mut stale_conn,
            headers,
            &stale_bytes,
            "/v1/messages"
        )
        .is_none(),
        "a stale file id is refused, never admitted"
    );
    let refusal = read_reply(stale_client);
    assert!(refusal.contains("file_ids do not exist"), "{refusal}");
}

/// A Messages lane that fails before its first delta still opens its
/// lifecycle.
///
/// The single path answers `write_messages_failure_after_start`:
/// `message_start` then the named `error` event. A lane that took the
/// generic terminal seam published the error alone, which no Anthropic
/// client can attribute to a message. The failure seam must emit the start
/// first, exactly once, and never a success stop.
#[test]
fn a_messages_lane_failure_before_its_first_delta_opens_the_lifecycle() {
    let body = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let headers = "x-ember-request-stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let mut serving = replay_serving(false, &[], true);
    let (mut conn, client) = pair();
    let bytes = serde_json::to_vec(&body).expect("request json");
    let lane = prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/messages")
        .expect("the row admits as a lane");
    let BatchLane {
        input,
        req,
        reply,
        stamp,
    } = lane;
    let mut live = test_live(conn);
    live.reply = reply;
    live.req = req;
    live.ids = input.ids;
    live.budget = input.budget.max(1) as u32;
    live.streaming = input.streaming;
    live.reasoning_expected = input.reasoning_expected;
    live.chunk = ChunkMeta::stamped(&serving.model_id, &stamp);
    live.sink.begin_sse().expect("commit the SSE header");
    // The wave refuses the lane before any token can publish.
    live.failure = Some(anyhow::anyhow!("the wave refused this lane"));
    assert!(
        serving.finish_lane(live, &mut None).is_none(),
        "the lane finished without a pending world fact"
    );
    let reply = read_reply(client);
    assert!(
        status_line(&reply).starts_with("HTTP/1.1 200"),
        "the committed stream keeps its status: {reply}"
    );
    let events = named_sse_events(&reply);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        ["message_start", "error"],
        "the error event follows the opened lifecycle: {reply}"
    );
    assert_eq!(events[1].1["type"], "error", "{}", events[1].1);
}

/// A Responses lane that published a delta closes its own stream on failure.
///
/// The lane holds its `ResponsesStream`, so `response.failed` continues the
/// stream's `sequence_number` and carries the response object, exactly as
/// the single path's `write_responses_failure` does. The stateless terminal
/// reset the ordinal to 0 and dropped the id/model/output.
#[test]
fn a_responses_lane_failure_closes_its_own_stream() {
    let (tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h']];
    let body = serde_json::json!({
        "model": "replay-model",
        "max_output_tokens": 8,
        "stream": true,
        "input": [{"role": "user", "content": "hi"}],
    });
    let headers = "x-ember-request-stamp: 1.abcdef\n";
    let mut serving = replay_serving(false, &tokens, true);
    let (mut conn, client) = pair();
    let bytes = serde_json::to_vec(&body).expect("request json");
    let lane = prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/responses")
        .expect("the row admits as a lane");
    let BatchLane {
        input,
        req,
        reply,
        stamp,
    } = lane;
    let mut live = test_live(conn);
    live.reply = reply;
    live.req = req;
    live.ids = input.ids;
    live.budget = input.budget.max(1) as u32;
    live.streaming = input.streaming;
    live.reasoning_expected = input.reasoning_expected;
    live.chunk = ChunkMeta::stamped(&serving.model_id, &stamp);
    live.sink.begin_sse().expect("commit the SSE header");
    live.out = tokens;
    stream_delta(&mut live, &tokenizer, false).expect("the first delta publishes");
    live.failure = Some(anyhow::anyhow!("the wave refused this lane"));
    assert!(
        serving.finish_lane(live, &mut None).is_none(),
        "the lane finished without a pending world fact"
    );
    let reply = read_reply(client);
    let events = named_sse_events(&reply);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert!(
        names.contains(&"response.output_text.delta"),
        "the lane published a delta before failing: {reply}"
    );
    assert_eq!(
        names.last(),
        Some(&"response.failed"),
        "the terminal is the lane's own failure event: {reply}"
    );
    let failed = events.last().expect("a terminal event").1.clone();
    assert_eq!(
        failed["sequence_number"].as_u64(),
        Some(events.len() as u64 - 1),
        "the terminal continues the stream's ordinal: {failed}"
    );
    assert!(
        failed["response"]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("resp-")),
        "the response keeps its identity: {failed}"
    );
    assert_eq!(failed["response"]["model"], "replay-model", "{failed}");
    assert_eq!(failed["response"]["status"], "failed", "{failed}");
    assert!(
        failed["response"]["output"]
            .as_array()
            .is_some_and(|output| !output.is_empty()),
        "the response keeps its output item: {failed}"
    );
    assert!(failed["response"]["error"].is_object(), "{failed}");
}

/// A Responses lane that fails before its first delta opens its lifecycle.
///
/// The single path creates its `ResponsesStream` at admission, so the same
/// turn always answers `response.created`, `in_progress` and the empty item
/// pair before any terminal event. A lane that failed before publishing
/// wrote the stateless `response.failed` alone (sequence 0, no response
/// object); the seam must build the state from the lane's plan, as
/// `finish_reply` does.
#[test]
fn a_responses_lane_failure_before_its_first_delta_opens_the_lifecycle() {
    let body = serde_json::json!({
        "model": "replay-model",
        "max_output_tokens": 8,
        "stream": true,
        "input": [{"role": "user", "content": "hi"}],
    });
    let headers = "x-ember-request-stamp: 1.abcdef\n";
    let mut serving = replay_serving(false, &[], true);
    let (mut conn, client) = pair();
    let bytes = serde_json::to_vec(&body).expect("request json");
    let lane = prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/responses")
        .expect("the row admits as a lane");
    let BatchLane {
        input,
        req,
        reply,
        stamp,
    } = lane;
    let mut live = test_live(conn);
    live.reply = reply;
    live.req = req;
    live.ids = input.ids;
    live.budget = input.budget.max(1) as u32;
    live.streaming = input.streaming;
    live.reasoning_expected = input.reasoning_expected;
    live.chunk = ChunkMeta::stamped(&serving.model_id, &stamp);
    live.sink.begin_sse().expect("commit the SSE header");
    // The wave refuses the lane before any token can publish.
    live.failure = Some(anyhow::anyhow!("the wave refused this lane"));
    assert!(
        serving.finish_lane(live, &mut None).is_none(),
        "the lane finished without a pending world fact"
    );
    let reply = read_reply(client);
    let events = named_sse_events(&reply);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names.first(),
        Some(&"response.created"),
        "the failure is inside an opened response: {reply}"
    );
    assert!(
        names.contains(&"response.in_progress") && names.contains(&"response.output_item.added"),
        "the lifecycle and its empty item precede the terminal: {reply}"
    );
    assert_eq!(
        names.last(),
        Some(&"response.failed"),
        "the terminal is the lane's own failure event: {reply}"
    );
    let failed = events.last().expect("a terminal event").1.clone();
    assert_eq!(
        failed["sequence_number"].as_u64(),
        Some(events.len() as u64 - 1),
        "the terminal continues the stream's ordinal: {failed}"
    );
    assert!(
        failed["response"]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("resp-")),
        "the response keeps its identity: {failed}"
    );
    assert_eq!(failed["response"]["model"], "replay-model", "{failed}");
    assert_eq!(failed["response"]["status"], "failed", "{failed}");
    assert!(
        failed["response"]["output"]
            .as_array()
            .is_some_and(|output| !output.is_empty()),
        "the response keeps its output item: {failed}"
    );
    assert!(failed["response"]["error"].is_object(), "{failed}");
}

#[test]
fn production_handle_request_image_chat_admits_media_at_the_sink() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "describe"}],
            "images": [path],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the admitted image reached production generation"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(buffered["usage"]["prompt_tokens_details"]["image_tokens"]
        .as_u64()
        .is_some_and(|tokens| tokens > 0));
}

/// A DSV41 image request runs the production ingress: the marker token is
/// expanded to the declared row-major span, admission sees four feature
/// rows and a 14-token span, and the answer path is the ordinary sink.
/// Before this, `supports_images` was false and the request was refused
/// with no span.
#[test]
fn production_handle_request_dsv41_image_chat_admits_the_row_major_span() {
    use base64::Engine as _;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
            "max_tokens": 8
        }),
    ));
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the row-major image reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 4,
        "the image contributes four feature rows to usage: {body}"
    );
    // The prompt carries start + 2x(2 features + newline) + end = 8
    // tokens for the image; usage.prompt_tokens counts the whole prompt.
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap() >= 8);
    assert!(body["choices"][0]["message"]["content"].is_string());
}

/// The chat-input seam resolves the live checkpoint's differently-spelled
/// placeholder by the contract's declared id, not by the recipe spelling.
/// Before the fix this returned the 400 `container: special-token spelling
/// "<｜image｜>" is not in the added vocabulary` after the tower had run.
#[test]
fn a_live_dsv41_image_request_builds_the_chat_input_by_declared_placeholder_id() {
    use base64::Engine as _;
    let serving = replay_dsv41_live_serving(&[1], false);
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/api/half_left-384.png"
    );
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "what do you see?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
        "max_tokens": 4
    });
    let input = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/chat/completions",
    )
    .expect("the declared placeholder id resolves");
    assert_eq!(input.images.len(), 1);
    assert_eq!(input.images[0].image_tokens, 169);
    assert!(
        input.ids.contains(&129_280) && input.ids.contains(&129_283),
        "the image marker expanded to the declared row-major span: {:?}",
        input.ids
    );
    assert_eq!(
        input.ids.iter().filter(|id| **id == 129_281).count(),
        169,
        "the span carries one feature token per merged row"
    );
}

/// The same live package through `handle_request`: the production path must
/// select the image's prefill rung, not refuse it at tokenization. The
/// scripted run fakes the tower and the device; the ladder plan is real.
#[test]
fn production_handle_request_serves_the_live_packages_image_marker_by_id() {
    use base64::Engine as _;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_live_serving(&tokens, false);
    serving
        .scripted
        .as_mut()
        .expect("scripted run")
        .stage_prefill = true;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/api/half_left-384.png"
    );
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "what do you see?"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
            "max_tokens": 4
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the image reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 169,
        "the 384x384 fixture is 13x13 merged rows: {body}"
    );
    let graphs = &serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .prefill_graphs;
    assert!(
        graphs.iter().any(|name| name == "vision2304"),
        "the 169-token image pads to 1,521 patches, so it selects vision2304: {graphs:?}"
    );
}

/// The exact request chat-demo's first chat sends, on the DeepSeek path:
/// no `max_tokens`, no `anthropic-version`, a `latest_reminder` turn, the
/// server tool declarations, `safety_check` and `title`. It must reach the
/// production renderer (not be refused as an unknown field) and stream the
/// ordinary Anthropic lifecycle.
#[test]
fn production_deepseek_messages_request_streams_chat_demos_first_turn() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    // The client's first request verbatim.
    let body = serde_json::json!({
        "model": "deepseek-flash",
        "system": "该助手为DeepSeek，由深度求索公司创造。",
        "messages": [
            {"role": "latest_reminder", "content": "2026-11-16,Monday,,Web,English"},
            {"role": "user", "content": "hello"}
        ],
        "thinking": {"type": "disabled"},
        "safety_check": {"level": "high"},
        "tools": [{"type": "deepseek_read_url", "name": "deepseek_read_url"}],
        "title": {"enabled": true},
        "stream": true
    });
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Content-Type: text/event-stream")),
        "{reply}"
    );
    for event in [
        "\"type\":\"message_start\"",
        "\"type\":\"content_block_start\"",
        "\"type\":\"text_delta\"",
        "\"type\":\"message_stop\"",
    ] {
        assert!(reply.contains(event), "{event} missing: {reply}");
    }
    assert!(!reply.contains("\"type\":\"error\""), "{reply}");
}

/// The DeepSeek surface's other two path rules: chat-demo's key probe is
/// `GET /models` with `Authorization: Bearer`, and an absent
/// `anthropic-version` is accepted there but not on Anthropic's own
/// `/v1/messages`. A present wrong version is refused on both.
#[test]
fn the_deepseek_paths_map_to_the_one_messages_implementation() {
    let mut serving = replay_dsv41_serving(&[], false);
    serving.api_key = Some("secret".to_string());
    let allowed = run_handle_request_raw(
        &mut serving,
        "GET",
        "/models",
        Vec::new(),
        "Authorization: Bearer secret\r\n",
    );
    assert!(allowed.starts_with("HTTP/1.1 200"), "{allowed}");
    assert!(allowed.contains("\"object\":\"list\""), "{allowed}");
    let refused = run_handle_request_raw(&mut serving, "GET", "/models", Vec::new(), "");
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("json");
    let no_version = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body.clone(),
        "x-api-key: secret\r\n",
    );
    // No `anthropic-version` and no `max_tokens`: both omissions are legal
    // on this surface, so the request reaches the ordinary reply path.
    assert!(no_version.starts_with("HTTP/1.1 200"), "{no_version}");
    assert!(
        !no_version.contains("max_tokens is required"),
        "{no_version}"
    );
    assert!(
        !no_version.contains("anthropic-version must be"),
        "{no_version}"
    );

    let wrong = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body.clone(),
        "x-api-key: secret\r\nanthropic-version: 1999-01-01\r\n",
    );
    assert!(wrong.starts_with("HTTP/1.1 400"), "{wrong}");
    assert!(wrong.contains("anthropic-version must be"), "{wrong}");

    let native = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        body,
        "x-api-key: secret\r\n",
    );
    assert!(native.starts_with("HTTP/1.1 400"), "{native}");
    assert!(native.contains("anthropic-version must be"), "{native}");
}

/// The DeepSeek alias and the browser grant compose: the preflight is
/// answered after canonicalisation, and a real stream on the alias carries
/// the same grant. A stack that canonicalised only after the preflight (or
/// not at all) would 405 the browser before the first token.
#[test]
fn a_deepseek_preflight_and_stream_carry_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    serving.cors_origins = vec!["http://ui.example".to_string()];
    let headers = "Origin: http://ui.example\r\n\
                       Access-Control-Request-Method: POST\r\n\
                       Access-Control-Request-Headers: x-api-key,content-type\r\n";
    let preflight = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/anthropic/v1/messages",
        Vec::new(),
        headers,
    );
    assert!(preflight.starts_with("HTTP/1.1 204"), "{preflight}");
    assert!(
            response_headers(&preflight)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{preflight}"
        );

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    }))
    .expect("json");
    let stream = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body,
        "Origin: http://ui.example\r\n",
    );
    assert!(stream.starts_with("HTTP/1.1 200"), "{stream}");
    assert!(
            response_headers(&stream)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{stream}"
        );
}

pub(crate) fn multipart_file_body(
    boundary: &str,
    purpose: Option<&str>,
    filename: &str,
    media_type: &str,
    data: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some(purpose) = purpose {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
                     {purpose}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"{filename}\"\r\nContent-Type: {media_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

/// chat-demo's attachment path end to end at the HTTP seam: upload a
/// Markdown document, ask a Messages request that names its `file_id`, and
/// see the same token count as the inlined text. The upload is scoped to
/// the credential, and delete removes the id for every later reference.
#[test]
fn the_files_route_inlines_a_document_in_messages() {
    let mut serving = replay_dsv41_serving(&[], false);
    let boundary = "EmberBoundary42";
    let text = "# Title\nbody\n";
    let upload = multipart_file_body(
        boundary,
        Some("user_data"),
        "notes.md",
        "text/markdown",
        text.as_bytes(),
    );
    let upload_headers = format!(
        "Content-Type: multipart/form-data; boundary={boundary}\r\n\
             anthropic-beta: files-api-2025-04-14\r\nx-api-key: alpha\r\n"
    );
    let uploaded = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/files",
        upload,
        &upload_headers,
    );
    assert!(uploaded.starts_with("HTTP/1.1 200"), "{uploaded}");
    let body = response_body(&uploaded);
    let id = body["id"].as_str().expect("file id").to_string();
    assert!(id.starts_with("file-api-"), "{body}");
    assert_eq!(body["filename"], "notes.md");
    assert_eq!(body["mime_type"], "text/markdown");
    assert_eq!(body["size_bytes"], text.len());
    assert_eq!(body["downloadable"], false);

    let document = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "document", "source": {"type": "file", "file_id": id}}
        ]}]
    });
    let counted = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages/count_tokens",
        document.clone(),
        "x-api-key: alpha\r\n",
    );
    assert!(counted.starts_with("HTTP/1.1 200"), "{counted}");
    let via_file = response_body(&counted)["input_tokens"]
        .as_u64()
        .expect("input tokens");
    assert!(
        via_file > 0,
        "the file block really carries the document: {counted}"
    );
    let inline = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": format!("[document: notes.md]\n{text}")}
        ]}]
    });
    let counted = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages/count_tokens",
        inline,
        "x-api-key: alpha\r\n",
    );
    assert_eq!(
        response_body(&counted)["input_tokens"].as_u64(),
        Some(via_file),
        "the document is the same text block: {counted}"
    );

    let answer = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document.clone(),
        "x-api-key: alpha\r\n",
    );
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");

    // Another credential is another scope: it cannot read or delete it.
    let refused = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document.clone(),
        "x-api-key: beta\r\n",
    );
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert!(
        refused.contains("file_ids do not exist or are not created under your account"),
        "{refused}"
    );
    let delete_other = run_handle_request_raw(
        &mut serving,
        "DELETE",
        &format!("/anthropic/v1/files/{id}"),
        Vec::new(),
        "x-api-key: beta\r\n",
    );
    assert!(delete_other.starts_with("HTTP/1.1 404"), "{delete_other}");

    let deleted = run_handle_request_raw(
        &mut serving,
        "DELETE",
        &format!("/anthropic/v1/files/{id}"),
        Vec::new(),
        "x-api-key: alpha\r\n",
    );
    assert!(deleted.starts_with("HTTP/1.1 200"), "{deleted}");
    assert_eq!(response_body(&deleted)["type"], "file_deleted");
    let after = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document,
        "x-api-key: alpha\r\n",
    );
    assert!(after.starts_with("HTTP/1.1 400"), "{after}");
    assert!(
        after.contains("file_ids do not exist or are not created under your account"),
        "{after}"
    );
}

/// The turn chat-demo performs, over the real front: preflight the upload
/// from the page origin, upload a Markdown document with the client's
/// `user_data` purpose, then stream a Messages request that names the
/// `file_id`. The replay model answers "hi"; the smoke is that the upload,
/// the block resolution, the grant and the SSE writer compose end to end.
#[test]
fn the_chat_demo_attachment_turn_streams_an_answer() {
    use std::io::{Read as _, Write as _};

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let addr = spawn_front_dispatch(
        vec!["http://ui.example".to_string()],
        Some("secret".to_string()),
        tokens,
    );
    let origin = "Origin: http://ui.example\r\n";
    let boundary = "EmberSmoke42";

    // The browser preflights the multipart POST: `x-api-key`,
    // `anthropic-beta` and `content-type` are not CORS-safelisted.
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "OPTIONS /anthropic/v1/files HTTP/1.1\r\nHost: test\r\n{origin}\
                     Access-Control-Request-Method: POST\r\n\
                     Access-Control-Request-Headers: x-api-key,anthropic-beta,content-type\r\n\r\n"
            )
            .as_bytes(),
        )
        .expect("preflight");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 204"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );

    let upload = multipart_file_body(
        boundary,
        Some("user_data"),
        "notes.md",
        "text/markdown",
        b"# Notes\nbody\n",
    );
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "POST /anthropic/v1/files HTTP/1.1\r\nHost: test\r\n{origin}\
                     x-api-key: secret\r\nanthropic-beta: files-api-2025-04-14\r\n\
                     Content-Type: multipart/form-data; boundary={boundary}\r\n\
                     Content-Length: {}\r\n\r\n",
                upload.len()
            )
            .as_bytes(),
        )
        .expect("upload header");
    client.write_all(&upload).expect("upload body");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("upload body");
    let file: serde_json::Value = serde_json::from_str(body).expect("file object");
    let id = file["id"].as_str().expect("file id").to_string();

    let body = serde_json::json!({
        "model": "deepseek-flash",
        "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "document", "source": {"type": "file", "file_id": id}},
                {"type": "text", "text": "Summarize the attachment."}
            ]
        }]
    })
    .to_string();
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "POST /anthropic/v1/messages HTTP/1.1\r\nHost: test\r\n{origin}\
                     x-api-key: secret\r\nanthropic-beta: files-api-2025-04-14\r\n\
                     Content-Type: application/json\r\nAccept: text/event-stream\r\n\
                     Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .expect("messages request");
    // The replay prefill can take longer than the generic 2 s reply
    // helper; the stream itself is the thing under test, so wait it out.
    let mut bytes = Vec::new();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .expect("stream timeout");
    client.read_to_end(&mut bytes).expect("the whole stream");
    let reply = String::from_utf8_lossy(&bytes);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{reply}"
    );
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );
    assert!(reply.contains("message_start"), "{reply}");
    // The replay publishes one delta per token; the client concatenates
    // them into the "hi" answer it renders.
    assert!(
        reply.contains(r#""text":"h""#) && reply.contains(r#""text":"i""#),
        "the scripted answer renders: {reply}"
    );
    assert!(reply.contains("message_stop"), "{reply}");
}

/// The two attachment kinds this build cannot render are refused by name
/// before tokenization: a PDF because no text extractor is linked, an image
/// because the Messages surface serves no vision lane. chat-demo renders
/// both as the error message on the turn.
#[test]
fn a_pdf_or_image_file_is_refused_by_name() {
    let mut serving = replay_dsv41_serving(&[], false);
    // chat-demo uploads PDF/Word/PowerPoint with the layout-recognition
    // purpose. No parser is linked, and the wording is its parse-failure
    // card, not a generic upload error.
    let pdf = multipart_file_body(
        "B",
        Some("rich_layout_recognition"),
        "paper.pdf",
        "application/pdf",
        b"%PDF-1.7",
    );
    let uploaded = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/files",
        pdf,
        "Content-Type: multipart/form-data; boundary=B\r\nx-api-key: alpha\r\n",
    );
    assert!(uploaded.starts_with("HTTP/1.1 400"), "{uploaded}");
    assert!(
        uploaded.contains("Failed to recognize the file"),
        "{uploaded}"
    );
    for (filename, media_type, bytes, reference, expected) in [
        (
            "paper.pdf",
            "application/pdf",
            b"%PDF-1.7".to_vec(),
            serde_json::json!({
                "type": "document",
                "source": {"type": "file", "file_id": ""}
            }),
            "PDF documents are not supported",
        ),
        (
            "picture.png",
            "image/png",
            b"\x89PNG".to_vec(),
            serde_json::json!({
                "type": "image",
                "source": {"type": "file", "file_id": ""}
            }),
            "image content is not supported on /v1/messages",
        ),
    ] {
        let upload = multipart_file_body("B", None, filename, media_type, &bytes);
        let uploaded = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/files",
            upload,
            "Content-Type: multipart/form-data; boundary=B\r\nx-api-key: alpha\r\n",
        );
        assert!(
            uploaded.starts_with("HTTP/1.1 200"),
            "{filename}: {uploaded}"
        );
        let id = response_body(&uploaded)["id"]
            .as_str()
            .expect("file id")
            .to_string();
        let mut reference = reference;
        reference["source"]["file_id"] = serde_json::json!(id);
        let request = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [reference]}]
        });
        let reply = run_handle_request_with_headers(
            &mut serving,
            "/anthropic/v1/messages",
            request,
            "x-api-key: alpha\r\n",
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{filename}: {reply}");
        assert!(reply.contains(expected), "{filename}: {reply}");
    }
}

/// One real accept front wired to the production handler: the front reads
/// and parses the socket, hands the job to the dispatch thread, and
/// `Serving::handle_request` answers it. The handler is built on that
/// thread because `Serving` is not `Send`; the front's origin list is
/// copied into both sides, exactly as the boot does.
pub(crate) fn spawn_front_dispatch(
    cors_origins: Vec<String>,
    api_key: Option<String>,
    tokens: Vec<u32>,
) -> std::net::SocketAddr {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

    static PENDING: AtomicUsize = AtomicUsize::new(0);
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, work) = std::sync::mpsc::sync_channel::<Job>(16);
    let config = front::FrontConfig {
        limit: std::sync::Arc::new(crate::accept::Limit::bounded(8).expect("limit")),
        read_timeout: std::time::Duration::from_secs(5),
        pending_limit: 8,
        pending: &PENDING,
        malformed_reads: std::sync::Arc::new(AtomicU64::new(0)),
        wave_delivery: std::sync::Arc::new(WaveDelivery::default()),
        context_dead: std::sync::Arc::new(AtomicBool::new(false)),
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::complete()),
        metrics_snapshot: std::sync::Arc::new(front::MetricsSnapshot::default()),
        cors_origins: cors_origins.clone(),
        lane_witness: Default::default(),
    };
    std::thread::spawn(move || {
        front::run_front(listener, tx, config, std::time::Instant::now()).expect("front runs");
    });
    std::thread::spawn(move || {
        let mut serving = replay_dsv41_serving(&tokens, false);
        serving.api_key = api_key;
        serving.cors_origins = cors_origins;
        for job in work {
            let Some((method, path, body, headers)) = job.request else {
                continue;
            };
            // The job's stamp is the front's arrival clock, the same one
            // the production dispatch loop passes as the row's queue wait.
            let enqueued_at = Some(job.enqueued_at);
            let mut conn = NetConn::new(job.stream);
            if let Err(error) =
                serving.handle_request(&mut conn, method, path, body, headers, enqueued_at)
            {
                eprintln!("dispatch: {error:#}");
            }
        }
    });
    addr
}

/// `GET /models` is chat-demo's key probe and the browser makes it from its
/// page origin, so the front path must carry the grant, not only a direct
/// `handle_request` call. Both spellings are driven through the real accept
/// front: the route answer echoes the listed origin with `Vary: Origin`,
/// an unlisted origin is served without a grant, and the preflight on the
/// same path is answered after the front's handoff.
#[test]
fn the_models_key_probe_carries_the_cors_grant_through_the_accept_front() {
    use std::io::Write as _;

    let addr = spawn_front_dispatch(
        vec!["http://ui.example".to_string()],
        Some("secret".to_string()),
        Vec::new(),
    );
    for path in ["/models", "/anthropic/v1/models"] {
        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .expect("read timeout");
        client
            .write_all(
                format!(
                    "GET {path} HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\
                         Authorization: Bearer secret\r\n\r\n"
                )
                .as_bytes(),
            )
            .expect("models request");
        let reply = read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 200"), "{path}: {reply}");
        assert!(reply.contains("\"object\":\"list\""), "{path}: {reply}");
        assert!(
            reply
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{path}: {reply}"
        );
        assert!(
            reply
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
            "{path}: {reply}"
        );
    }

    // An unlisted origin is still served (CORS is a grant, not auth), but
    // with no `Access-Control-*` header.
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            b"GET /models HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\
                  Authorization: Bearer secret\r\n\r\n",
        )
        .expect("unlisted-origin request");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        !reply.to_ascii_lowercase().contains("access-control-"),
        "{reply}"
    );

    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            b"OPTIONS /models HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\
                  Access-Control-Request-Method: GET\r\n\
                  Access-Control-Request-Headers: authorization\r\n\r\n",
        )
        .expect("preflight request");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 204"), "{reply}");
    assert!(
            reply
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{reply}"
        );
    assert!(
        reply
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{reply}"
    );
}

/// Two DSV41 images: both markers are expanded, their feature rows
/// accumulate (4 + 4), and neither image is dropped by the span placement.
#[test]
fn production_handle_request_dsv41_two_images_accumulate_feature_rows() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "describe"}],
            "images": [path, path],
            "max_tokens": 4
        }),
    ));
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        2,
        "both row-major images reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 8,
        "two images contribute four feature rows each: {body}"
    );
}

#[test]
fn production_handle_request_audio_chat_admits_media_at_the_sink() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(true, &tokens, true);
    let wav = audio_wav_pcm(&audible_pcm(16_000), 16_000, 1);
    let body = audio_request(vec![
        serde_json::json!({"type": "text", "text": "hi"}),
        audio_part(&wav, "wav"),
    ]);
    let mut body = body;
    body["stop"] = serde_json::json!(["STOP"]);
    body["max_tokens"] = serde_json::json!(8);
    let (buffered, content, finish, _frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
    let seen = serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .seen_audio_tokens;
    assert!(
        seen > 0,
        "the admitted WAV reached production generation with {seen} audio tokens"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(buffered["usage"]["prompt_tokens_details"]["audio_tokens"]
        .as_u64()
        .is_some_and(|tokens| tokens > 0));
}

/// The production Chat route reports the reference `completion_tokens_details`
/// object in the buffered body and in the terminal SSE usage chunk. The
/// close delimiter belongs to the reasoning region; an ordinary answer
/// reports zero rather than omitting the field.
#[test]
fn production_chat_reasoning_usage_matches_buffered_and_sse() {
    let (_tokenizer, ids) = replay_tokenizer();
    for (text, reasoning, answer) in [
        ("reason</think>answer", 14u64, "answer"),
        ("answer", 0, "answer"),
    ] {
        let tokens = text.chars().map(|ch| ids[&ch]).collect::<Vec<_>>();
        let mut serving = replay_serving(false, &tokens, true);
        let (buffered, content, finish, frames) = handle_buffered_and_stream(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": true,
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
        // The stream and the buffered body publish the same two regions:
        // `reasoning_content` for the preamble and `content` for the answer.
        // Before the plain sink published the whole visible
        // prefix, marker included, as content.
        let streamed_reasoning: String = frames
            .iter()
            .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        let expected_reasoning = buffered["choices"][0]["message"]
            .get("reasoning_content")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        if reasoning > 0 {
            assert_eq!(content, answer, "{text}");
            assert_eq!(streamed_reasoning, expected_reasoning, "{text}");
        } else {
            // A turn that opened thinking and never closed it is the one
            // deliberate stream/buffered difference: the first-token rule
            // published the preamble as reasoning before the close was
            // known, and a byte cannot be retracted.
            assert_eq!(content, "", "{text}: {frames:?}");
            assert_eq!(streamed_reasoning, answer, "{text}");
            assert!(expected_reasoning.is_empty(), "{text}");
        }
        assert!(!content.contains("</think>"), "{text}: {content:?}");
        // The first delta carries the assistant role, whichever region it
        // opens.
        assert_eq!(
            frames[0]["choices"][0]["delta"]["role"], "assistant",
            "{text}: {frames:?}"
        );
        assert_eq!(finish.as_deref(), Some("stop"), "{text}");
        if reasoning > 0 {
            assert_eq!(
                buffered["choices"][0]["message"]["reasoning_content"], "reason",
                "{text}"
            );
        } else {
            assert!(
                buffered["choices"][0]["message"]
                    .get("reasoning_content")
                    .is_none(),
                "an ordinary answer publishes no reasoning: {text}"
            );
        }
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

/// A turn that never closes keeps its bytes: at finalisation the marker
/// holdback and `trim_end` release the suffix they withheld, so when no
/// client stop string cuts the turn the concatenation of the stream's
/// `reasoning_content` and `content` equals the buffered
/// `reasoning_content + content` byte for byte. The region assignment of
/// an unclosed turn stays the documented divergence (the stream published
/// it as reasoning); only the bytes are not dropped. The stop-string case
/// is pinned separately by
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
        ("ans</thi", "ans</thi", "", "", "ans</thi"),
        ("ans ", "ans ", "", "", "ans "),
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
/// `reasoning_content` before finalisation applied the cut. Pins the
/// current behaviour recorded: the stream is `ansSTOP`
/// while the buffered body is `content: "ans"` with no reasoning. A byte
/// once sent cannot be retracted, so equality holds only when no stop
/// string cuts the turn.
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
    assert_eq!(message["content"], "ans", "{message}");
    assert!(
        message.get("reasoning_content").is_none(),
        "an unclosed text-marker turn has no buffered reasoning: {message}"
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

/// A fake-engine HTTP server for the acceptance transcript. It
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
    let request = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": true,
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
        &request,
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
    .unwrap();
    let plain = chat_reply(
        &serving,
        &tokenizer,
        &request,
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
    .unwrap();
    assert_eq!(
        reasoning["usage"]["completion_tokens_details"]["reasoning_tokens"],
        14
    );
    assert_eq!(
        plain["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );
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

/// C8 lane replacement through the production admission path: a candidate
/// window that conflicts with a replacement lane's alias must demote that
/// lane onto a row no survivor names. Reverting the assignment to the old
/// index fallback gives the replacement row 6, the survivor's row, and
/// fails this test.
#[test]
fn lease_admission_demotes_a_replacement_to_a_distinct_scratch_row() {
    let (survivor_conn, _) = pair();
    let (replacement_conn, _) = pair();
    let mut survivor = test_live(survivor_conn);
    survivor.slot = 1;
    survivor.resume.page_base = 0;
    survivor.pages = vec![0; 4];
    survivor.resume.snapshot_slot = scratch_snapshot_row(4, 1);
    let mut replacement = test_live(replacement_conn);
    replacement.slot = 0;
    replacement.resume.page_base = 0;
    replacement.pages = vec![0; 4];
    replacement.resume.snapshot_slot = scratch_snapshot_row(4, 0);
    let mut lives = [survivor, replacement];
    let mut cached = std::collections::VecDeque::new();
    let mut reserved: std::collections::BTreeSet<i64> =
        [scratch_snapshot_row(4, 0), scratch_snapshot_row(4, 1)]
            .into_iter()
            .collect();
    // Row 5 aliases the candidate's KV window, so admission must demote it.
    let aliases = std::iter::once(100u32..104).collect::<Vec<_>>();
    let mut resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 7,
        generation: 1,
        page_base: 100,
    };
    let mut released = Vec::new();
    let state = LeaseState {
        page_tokens: 1,
        snapshot_row_lo: 5,
        snapshot_pages: &aliases,
        max_batch: 4,
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
    };
    let ids = [0u32; 4];
    let invalidated =
        lease_admission_with(state, &mut lives, &ids, 0, &mut resume, None).expect("admit");
    assert_eq!(invalidated, 0);
    assert_eq!(resume.page_base, 100);
    assert_eq!(
        lives[1].resume.snapshot_slot,
        scratch_snapshot_row(4, 0),
        "the replacement keeps a row of its own"
    );
    assert_ne!(
        lives[1].resume.snapshot_slot, lives[0].resume.snapshot_slot,
        "the replacement must not publish into the survivor's row"
    );
    assert!(
        !reserved.contains(&scratch_snapshot_row(4, 0)),
        "the demoted lane's old reservation is dropped"
    );
    assert!(
        reserved.contains(&scratch_snapshot_row(4, 1)),
        "the survivor's reservation stays"
    );
}

/// C8 lane replacement: a survivor's dedicated scratch row is a physical
/// lane resource; a replacement in physical slot 0 at another vector index
/// must not resolve to the same row.
#[test]
fn replacement_scratch_rows_do_not_alias_a_survivor() {
    let (c0, _client0) = pair();
    let (c1, _client1) = pair();
    let mut survivor = test_live(c0);
    survivor.slot = 1;
    survivor.resume.snapshot_slot = scratch_snapshot_row(4, 1);
    let mut replacement = test_live(c1);
    replacement.slot = 0;
    replacement.resume.snapshot_slot = scratch_snapshot_row(4, 0);
    let lives = [survivor, replacement];
    assert_eq!(
        scratch_snapshot_row_for_lane(&lives, 0, 4),
        lives[0].resume.snapshot_slot,
        "a survivor keeps its scratch row"
    );
    assert_ne!(
        scratch_snapshot_row_for_lane(&lives, 1, 4),
        lives[0].resume.snapshot_slot,
        "the replacement must take a different scratch row"
    );
}

/// The integration tripwire: dropping C9's context validation, C13's
/// incremental decoder, or C8's alias/scratch split fails this test even
/// when the rest of the suite still compiles.
#[test]
fn the_c9_c13_c8_measured_mechanisms_are_all_live() {
    // C9: the constructor's first step is the package-context validation.
    let good = ember_core::manifest::CudaContext {
        flags: 24,
        cache: 0,
        limits: vec![ember_core::manifest::CudaLimit {
            id: 6,
            value: 25_165_824,
        }],
    };
    assert!(good.validate().is_ok());
    assert!(ember_core::manifest::CudaContext {
        cache: 4,
        ..Default::default()
    }
    .validate()
    .is_err());

    // C13: the incremental decoder retains a completed character once.
    let tokenizer = incremental_text_tokenizer();
    let mut incremental = IncrementalVisibleText::default();
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4], false)
            .unwrap(),
        "héi"
    );

    // C8: an official-shaped row maps to KV pages while a scratch row does
    // not, so only aliased rows can retain a restore.
    let aliases = std::iter::once(100u32..104).collect::<Vec<_>>();
    assert_eq!(snapshot_alias_at(5, &aliases, 5), Some(100..104));
    assert_eq!(
        snapshot_alias_at(5, &aliases, scratch_snapshot_row(2, 0)),
        None
    );
}

/// A request whose prompt + answer exceeds the declared window is a 400 with
/// ember's typed context_limit code, not a 500 and not an SSE stream.
#[test]
fn a_context_window_refusal_is_a_400_context_limit() {
    let err = anyhow::Error::new(crate::contract_stage::ContextWindow {
        prompt: 131_072,
        max_new: 24,
        declared: 131_072,
    });
    let (status, body) = error_response(&err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("\"code\":\"context_limit\""), "{body}");
    assert!(
        body.contains("exceeds this boot's 131072-token request window"),
        "{body}"
    );
    assert!(!body.contains("context_length_exceeded"), "{body}");
    assert!(!body.contains("  "), "no embedded space runs: {body}");
}

/// A zero or negative budget is refused instead of silently clamped to one
/// token; the declared check would otherwise reserve zero and admit a request
/// that decodes one position past the window.
#[test]
fn zero_or_negative_max_tokens_is_a_400_invalid_request() {
    for value in [0i64, -1, -4096] {
        let req = serde_json::json!({"max_tokens": value});
        let errors = budget_control_errors(&req);
        assert!(
            errors.iter().any(|e| e.contains("positive integer")),
            "{value}: {errors:?}"
        );
    }
    assert!(budget_control_errors(&serde_json::json!({"max_tokens": 1})).is_empty());
    let mixed =
        budget_control_errors(&serde_json::json!({"max_tokens": 0, "max_completion_tokens": 5}));
    assert!(
        mixed.iter().any(|e| e.contains("max_tokens must be")),
        "the range problem is named even when the two spellings disagree: {mixed:?}"
    );
}

/// The context seam decides per lane: one over-window lane is refused while
/// its siblings are admitted and keep going. `context_refusal` is the same
/// function both the single path and the batch lane check call.
#[test]
fn a_refused_batch_lane_leaves_its_siblings_admitted() {
    let admitted: Vec<bool> = [(131_072usize, 24i64), (131_048, 24), (10, 8)]
        .iter()
        .map(|(prompt, budget)| {
            context_refusal(*prompt, *budget, 131_072, 128, Some(2_000), 0).is_none()
        })
        .collect();
    assert_eq!(admitted, vec![false, true, true]);
}

/// The addressable sequence is the declared context bounded by the page
/// ids one `page_tables` row can name. The DSV41 package declares
/// 1,048,576 tokens and its row holds 8,192 pages of 128, so the two agree;
/// a 1,280-page row would bound the same declaration at 163,840.
#[test]
fn the_addressable_context_is_the_declared_window_bounded_by_the_page_row() {
    assert_eq!(effective_context(1_048_576, 8_192, 128), 1_048_576);
    assert_eq!(effective_context(1_048_576, 1_280, 128), 163_840);
    assert_eq!(effective_context(0, 1_280, 128), 163_840);
    assert_eq!(effective_context(131_072, 0, 128), 131_072);
    assert_eq!(effective_context(0, 0, 128), 0);
    // The deployment's 173,843-token warm request fits the package's true
    // 1,048,576-token window and the 94,045 mapped pages. The wedge the
    // ticket investigated is the LAUNCHGATE race, not any bound here.
    assert!(
        context_refusal(173_843, 256, 1_048_576, 128, Some(94_045), 0).is_none(),
        "the warm request fits every bound; its wedge is the launch gate, not a rank divergence"
    );
    // The same request against a 1,280-page reach is a typed request error,
    // not a launch-time 500.
    let err = context_refusal(
        173_843,
        256,
        effective_context(1_048_576, 1_280, 128),
        128,
        Some(94_045),
        0,
    )
    .expect("the row bound refuses");
    let (status, body) = error_response_for(WireProtocol::Chat, &err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("context_limit"), "{body}");
    assert!(body.contains("163840"), "{body}");
}

/// A contract boot whose plan has no `page_tables` buffer is
/// a supported static-slice boot, and it keeps the declared window.
/// `page_table_reach` answers 1 for the absent buffer (a real row width, not
/// a sentinel); assigning that 1 as a row bound refused every request longer
/// than one page. This is the earlier checker's reproduction.
#[test]
fn a_boot_without_page_tables_keeps_the_declared_window() {
    let plan = replay_plan();
    assert!(
        !plan.buffers.iter().any(|b| b.name == "page_tables"),
        "the replay plan is the static-slice shape"
    );
    assert_eq!(
        crate::session::page_table_reach(&plan),
        1,
        "an absent buffer still reports one row width"
    );
    assert_eq!(
        page_table_row_bound(&plan),
        0,
        "the row bound applies only when the plan declares the buffer"
    );
    let mut serving = replay_serving(false, &[], false);
    serving.max_tokens = 4096;
    serving.page_table_reach = page_table_row_bound(&plan);
    assert!(
        serving.context_limit_tokens() > 128,
        "a static-slice boot must not refuse a multi-page request: {}",
        serving.context_limit_tokens()
    );
    assert_eq!(serving.context_limit_tokens(), 4096);
}

/// A prompt no declared prefill bucket can stage is a request error. It used
/// to unwind as a generic 500 after admission; the client can shorten it.
/// A streaming single request must decide this before its
/// SSE header, so the client gets the typed 400 rather than a 200 with one
/// terminal error frame.
#[test]
fn a_prompt_no_prefill_bucket_can_stage_is_a_typed_400() {
    let err = anyhow::Error::new(crate::contract_stage::ContextStage {
        prompt: 300,
        staged: 300,
        limit: 128,
    });
    let (status, body) = error_response_for(WireProtocol::Chat, &err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("context_limit"), "{body}");
    assert!(body.contains("300"), "{body}");

    // The production single path: a prompt that fits the request window
    // (4096 declared, 96 + 8 tokens here) but exceeds the plan's
    // `token_ids` buffer (32 tokens) with the only prefill bucket
    // (`prefill64`). `stage_contract_prefill` raises `ContextStage` while
    // the connection is still unstarted; no status line or SSE header has
    // been written when the refusal is decided.
    let mut serving = replay_serving(false, &[], false);
    serving.scripted = None;
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "token_ids".to_string(),
            capacity: 32 * 8,
            dtype: "int64".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let (mut conn, client) = pair();
    let request = serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(96)}],
        "max_tokens": 8,
        "stream": true
    });
    let outcome = serving.handle_request(
        &mut conn,
        "POST".to_string(),
        "/v1/chat/completions".to_string(),
        serde_json::to_vec(&request).expect("request json"),
        String::new(),
        None,
    );
    assert!(
        outcome.is_err(),
        "the staging refusal must not be swallowed"
    );
    assert!(
        !conn.started,
        "no status line or SSE header may be written before the refusal"
    );
    let _ = dispatch_outcome_for(
        &mut conn,
        &mut serving.metrics,
        WireProtocol::Chat,
        serving.context_dead,
        outcome,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 400 Bad Request"),
        "the refusal is a typed status: {reply}"
    );
    assert!(reply.contains("context_limit"), "{reply}");
    assert!(
        !reply.contains("text/event-stream"),
        "no SSE header before the refusal: {reply}"
    );
    assert!(
        !reply.contains("data: "),
        "no stream frame before the refusal: {reply}"
    );
}

/// The clamp boundary uses the runtime's effective budget (at least one
/// token), and the page cause still fires when the declared window is ample.
#[test]
fn the_clamp_boundary_uses_the_effective_budget() {
    assert!(
        context_refusal(131_072, 0, 131_072, 128, Some(2_000), 0).is_some(),
        "131072 + effective 1 is past the window"
    );
    assert!(
        context_refusal(131_071, 0, 131_072, 128, Some(2_000), 0).is_none(),
        "131071 + effective 1 fits exactly"
    );
    assert!(
        context_refusal(1_000, 8, 10_000, 128, Some(4), 0).is_some(),
        "the page bound still refuses when the declared window is ample"
    );
}

/// Contract mode refuses a zero declared window at boot; template replay may
/// still use the zero fallback.
#[test]
fn contract_mode_requires_a_declared_window() {
    assert!(require_declared_window(true, 131_072).is_ok());
    let err = require_declared_window(true, 0).expect_err("contract needs a window");
    assert!(
        format!("{err:#}").contains("max_sequence_tokens"),
        "{err:#}"
    );
    require_declared_window(false, 0).expect("template replay keeps page-only bounds");
}

/// A raw signed export has no capture template; without one, contract
/// staging is the only request-frame source and the boot selects it
/// automatically. An explicit `--contract` and a supplied template keep
/// their usual precedence.
#[test]
fn a_template_less_boot_selects_contract_staging() {
    let template = Path::new("capture.log");
    assert!(
        contract_staging_selected(false, None),
        "no template: the declarations are the only staging source"
    );
    assert!(contract_staging_selected(true, None));
    assert!(contract_staging_selected(true, Some(template)));
    assert!(
        !contract_staging_selected(false, Some(template)),
        "a supplied template keeps template replay"
    );
}

/// The two seams agree at the window boundary: an omitted budget that leaves
/// no room is an output-limit error before the declared check, and a fitted
/// omitted budget passes both; an explicit budget that overruns is refused by
/// the declared seam.
#[test]
fn omitted_budget_and_context_seam_agree_at_the_boundary() {
    let declared = 131_072u64;
    assert!(
        effective_budget(None, None, declared, declared, 131_072, true).is_err(),
        "prompt fills the window: no output room"
    );
    let budget =
        effective_budget(None, None, declared, declared, 131_048, true).expect("24 remain");
    assert_eq!(budget, 24);
    assert!(
        context_refusal(131_048, budget, declared, 128, Some(2_000), 0).is_none(),
        "the fitted omitted request passes both seams"
    );
    assert!(
        context_refusal(131_072, 24, declared, 128, Some(2_000), 0).is_some(),
        "an explicit overrun still fails the declared seam"
    );
}

/// A batch must run the decode graph built for its lane count: decode1 for
/// one lane, decode2 for two, decode4 for three or four. Running decode1
/// with live_rows > 1 leaves later lanes uncomputed (P0 corruption).
#[test]
fn the_decode_graph_follows_the_lane_count() {
    let model = |names: &[&str]| ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: names
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let m = model(&["init1", "prefill64", "decode1", "decode2", "decode4"]);
    assert_eq!(decode_graph_for(&m, 1).as_deref(), Some("decode1"));
    assert_eq!(decode_graph_for(&m, 2).as_deref(), Some("decode2"));
    assert_eq!(decode_graph_for(&m, 3).as_deref(), Some("decode4"));
    assert_eq!(decode_graph_for(&m, 4).as_deref(), Some("decode4"));
    assert!(
        decode_graph_for(&m, 5).is_none(),
        "a wave wider than the widest declared decodeN is refused, not narrowed"
    );
    assert!(decode_graph_for(&model(&["init1", "prefill64"]), 2).is_none());
    // Non-numeric decode names keep the old first-match fallback.
    assert_eq!(
        decode_graph_for(&model(&["init1", "decode_step", "decode_finish"]), 2).as_deref(),
        Some("decode_step")
    );
    // Numeric names win over the fallback.
    assert_eq!(
        decode_graph_for(&model(&["decode_step", "decode2"]), 2).as_deref(),
        Some("decode2")
    );
}

/// The lookahead's launch-count fact is the policy's count, not the
/// exact-width ladder's: a `cover` boot stages 31 live rows as one padded
/// `decode32` launch, so a prefetched successor stages the same graph and
/// the per-token launch count is unchanged. Continuous admission's steady
/// state is exactly such a lane count (31 of 32 rows while a join
/// prefills), and the old exact-ladder fact refused the prefetch there.
#[test]
fn a_cover_step_prefetches_a_lane_count_the_exact_ladder_splits() {
    let model = |names: &[&str]| ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: names
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let m = model(&[
        "init1",
        "prefill64",
        "decode1",
        "decode2",
        "decode4",
        "decode8",
        "decode16",
        "decode32",
    ]);
    let costs = crate::decode_cover::CoverCosts::new();
    let none = DecodeExclusions::default();
    // The exact ladder always split this count; the default cover does not.
    let ladder = dense_graph_groups_with(&m, 31, &none);
    assert_eq!(ladder.iter().sum::<usize>(), 31);
    assert!(ladder.len() > 1, "the exact ladder splits 31: {ladder:?}");
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 31, &none, &costs),
        1,
        "a cover boot stages one padded decode32 launch"
    );
    assert_eq!(
        cover_launches_with(&m, 31, &none, &costs),
        vec![crate::decode_cover::CoverLaunch {
            width: 32,
            live: 31
        }]
    );
    // A batched boot keeps the ladder and with it the refusal.
    assert_eq!(
        planned_decode_launches(DecodeWave::Batched, &m, 31, &none, &costs),
        ladder.len()
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::Padded, &m, 31, &none, &costs),
        1
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::PerLane, &m, 31, &none, &costs),
        31
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 0, &none, &costs),
        0
    );
    // The seed table's near tie (16+1 = 24,030 us against decode32 =
    // 24,100 us) stays on one launch at 17 rows too.
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 17, &none, &costs),
        1
    );
    // The verdict now admits the 31-row lookahead under the default policy.
    let mut facts = prefetch_facts();
    facts.lanes = 31;
    facts.groups = planned_decode_launches(DecodeWave::Cover, &m, 31, &none, &costs);
    assert_eq!(dense_lookahead_verdict(&facts), None);
    facts.join_active = true;
    assert_eq!(
        dense_lookahead_verdict(&facts),
        Some("a continuous join is pending or prefilling"),
        "a join's prefill still vetoes the successor"
    );
}

/// The selected graph is never narrower than the wave: a batch with more
/// than one lane must not run a one-lane graph (the P0 corruption class).
#[test]
fn the_selected_decode_graph_covers_every_lane() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    for lanes in 1..=4 {
        let graph = decode_graph_for(&model, lanes).expect("a decode graph");
        let width: usize = graph.trim_start_matches("decode").parse().unwrap();
        assert!(
            width >= lanes,
            "lanes {lanes} selected {graph}, narrower than the wave"
        );
        if lanes > 1 {
            assert_ne!(graph, "decode1", "a wider wave must not run decode1");
        }
    }
    assert_eq!(decode_width(&model), Some(4));
    assert!(
        decode_graph_for(&model, 5).is_none(),
        "the boot cap is 4; a 5-lane wave has no graph and is refused"
    );
    assert_eq!(decode_width(&model2_without_numeric()), None);
}

/// A three-lane wave is the first width that is not a power of two: it must
/// take decode4, the narrowest graph that covers it, and never decode1.
#[test]
fn a_three_lane_wave_selects_decode4_and_never_decode1() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_for(&model, 2).as_deref(), Some("decode2"));
    assert_eq!(
        decode_graph_for(&model, 3).as_deref(),
        Some("decode4"),
        "a non-power-of-two width takes the next graph that covers it"
    );
    assert_eq!(decode_graph_for(&model, 4).as_deref(), Some("decode4"));
    for lanes in 2..=4 {
        assert_ne!(
            decode_graph_for(&model, lanes).as_deref(),
            Some("decode1"),
            "a {lanes}-lane wave must never run the one-lane graph"
        );
    }
}

#[test]
fn a_missing_graph_and_a_too_wide_wave_are_named_differently() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let too_wide = decode_refusal(&model, 5);
    assert!(
        too_wide.contains("widest declared decode graph (decode4)"),
        "{too_wide}"
    );
    let none = decode_refusal(&model2_without_numeric(), 2);
    assert!(none.contains("declares no decode graph"), "{none}");
}

#[test]
fn dense_groups_only_use_declared_decode_widths() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(dense_graph_groups(&model, 32), vec![32], "one exact launch");
    assert_eq!(
        dense_graph_groups(&model, 31),
        vec![16, 8, 4, 2, 1],
        "a short wave keeps every launch at its captured width"
    );
    assert_eq!(dense_graph_groups(&model, 6), vec![4, 2]);
    assert_eq!(dense_graph_groups(&model, 3), vec![2, 1]);
    assert_eq!(dense_graph_groups(&model, 0), Vec::<usize>::new());
}

/// `--decode-exclude-widths`: an excluded width is never a launch group, so
/// its lane count is composed from the package's next smaller captured
/// widths. `padded` keeps its single covering launch.
#[test]
fn excluded_widths_are_never_a_launch_group() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let eight = DecodeExclusions::parse("8").expect("a width list");
    assert_eq!(dense_graph_groups_with(&model, 8, &eight), vec![4, 4]);
    assert_eq!(dense_graph_groups_with(&model, 7, &eight), vec![4, 2, 1]);
    assert_eq!(
        dense_graph_groups_with(&model, 32, &eight),
        vec![32],
        "a full wave still takes its exact captured width"
    );
    assert_eq!(dense_graph_groups_with(&model, 16, &eight), vec![16]);
    assert_eq!(dense_graph_groups_with(&model, 6, &eight), vec![4, 2]);
    let both = DecodeExclusions::parse("8, 16").expect("a width list");
    assert_eq!(dense_graph_groups_with(&model, 32, &both), vec![32]);
    assert_eq!(dense_graph_groups_with(&model, 16, &both), vec![4, 4, 4, 4]);
    assert_eq!(
        dense_graph_groups_with(&model, 31, &both),
        vec![4, 4, 4, 4, 4, 4, 4, 2, 1]
    );
    // `none`, `-` and an empty list are the plain ladder.
    for list in ["none", "-", "", "  "] {
        assert!(DecodeExclusions::parse(list).expect("list").is_empty());
    }
    assert_eq!(
        dense_graph_groups_with(&model, 8, &DecodeExclusions::default()),
        vec![8]
    );
    // The switch is for the exact-width ladder: `padded` still launches the
    // smallest captured width covering the cohort.
    assert_eq!(
        decode_graph_groups_with(&model, 8, DecodeWave::Padded, &eight),
        vec![8]
    );
    assert!(DecodeExclusions::parse("0").is_err());
    assert!(DecodeExclusions::parse("eight").is_err());
}

/// A fake launch backend for the step-order tests.
///
/// Launch and Prefetch are free (they only enqueue work); Drain models the
/// device step and advances the clock. The recorded clock therefore shows
/// exactly where a readback wait sits relative to a launch, without a GPU.
#[derive(Default)]
pub(crate) struct FakeDenseClock {
    pub(crate) now_us: u64,
    pub(crate) actions: Vec<(u64, DenseStepAction)>,
}

impl FakeDenseClock {
    pub(crate) fn run(&mut self, schedule: &[DenseStepAction], step_us: u64) {
        for &action in schedule {
            if matches!(action, DenseStepAction::Drain(_)) {
                self.now_us += step_us;
            }
            self.actions.push((self.now_us, action));
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FakeDenseRow {
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) token: i64,
    pub(crate) terminal: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct FakeDenseLaunch {
    pub(crate) sequence: i64,
    pub(crate) frame: usize,
    pub(crate) rows: Vec<FakeDenseRow>,
}

impl FakeDenseLaunch {
    /// The production row identity a drain filters on: a row belongs to a
    /// lane only when both the physical slot and the request generation
    /// match.
    pub(crate) fn inflight(&self) -> DenseInflight {
        DenseInflight {
            sequence: self.sequence,
            frame: self.frame,
            slots: self.rows.iter().map(|row| row.slot).collect(),
            generations: self.rows.iter().map(|row| row.generation).collect(),
            prefix_tags: vec![0; self.rows.len()],
            lease_tags: vec![0; self.rows.len()],
            event: None,
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        }
    }
}

/// A fake launch/drain backend for the production scheduler loop.
///
/// It stages one row per live lane, enqueues the successor over the lanes
/// `dense_lane_survives_next` predicts, and commits only rows the
/// completion read actually returned for a current lane. The commit is the
/// production `commit_dense_publications`, so finishing, KV/page ownership
/// and the live-set transition are the real code; only the device side is
/// modeled.
pub(crate) struct FakeDenseBackend {
    pub(crate) serving: Serving,
    pub(crate) live: Vec<Live>,
    pub(crate) order: Vec<DenseStepAction>,
    pub(crate) prefetched: Option<FakeDenseLaunch>,
    pub(crate) completion_reads: usize,
    pub(crate) commits: Vec<(i64, i64, i64)>,
    pub(crate) done: Vec<Live>,
}

impl FakeDenseBackend {
    pub(crate) fn new(serving: Serving, live: Vec<Live>) -> Self {
        Self {
            serving,
            live,
            order: Vec::new(),
            prefetched: None,
            completion_reads: 0,
            commits: Vec::new(),
            done: Vec::new(),
        }
    }
}

impl DenseScheduleBackend for FakeDenseBackend {
    type Launched = FakeDenseLaunch;

    fn launch(&mut self, _group: usize) -> Result<Self::Launched> {
        self.order.push(DenseStepAction::Launch(0));
        let sequence = self.serving.submission + 1;
        self.serving.submission = sequence;
        let rows = self
            .live
            .iter()
            .map(|lane| FakeDenseRow {
                slot: lane.slot,
                generation: lane.resume.generation,
                token: 99,
                // The current step's row samples the EOS id: this is the
                // finish the budget guard did not predict.
                terminal: false,
            })
            .collect();
        Ok(FakeDenseLaunch {
            sequence,
            frame: sequence as usize & 1,
            rows,
        })
    }

    fn prefetch_successor(&mut self) -> Result<()> {
        self.order.push(DenseStepAction::Prefetch);
        let eligible: Vec<(i64, i64)> = self
            .live
            .iter()
            .filter(|lane| dense_lane_survives_next(lane))
            .map(|lane| (lane.slot, lane.resume.generation))
            .collect();
        if eligible.is_empty() {
            return Ok(());
        }
        let sequence = self.serving.submission + 1;
        self.serving.submission = sequence;
        self.prefetched = Some(FakeDenseLaunch {
            sequence,
            frame: sequence as usize & 1,
            rows: eligible
                .into_iter()
                .map(|(slot, generation)| FakeDenseRow {
                    slot,
                    generation,
                    token: 42,
                    terminal: false,
                })
                .collect(),
        });
        Ok(())
    }

    fn drain(&mut self, launch: FakeDenseLaunch) -> Result<()> {
        self.order.push(DenseStepAction::Drain(0));
        let inflight = launch.inflight();
        // The production drain reads only rows that still name a live lane.
        // A lane that finished at N has no live row, so the prefetched row
        // is never read; in particular it cannot publish a token or touch
        // KV/state.
        if !inflight.has_live_row(&self.live) {
            return Ok(());
        }
        self.completion_reads += 1;
        let rows: Vec<Option<(Vec<u32>, i64)>> = self
            .live
            .iter()
            .map(|lane| {
                inflight.row_for(lane).map(|row| {
                    let row = &launch.rows[row];
                    (
                        if row.terminal {
                            Vec::new()
                        } else {
                            vec![row.token as u32]
                        },
                        if row.terminal { 2 } else { 1 },
                    )
                })
            })
            .collect();
        let slots: Vec<i64> = self.live.iter().map(|lane| lane.slot).collect();
        let pending = vec![-1; self.live.len()];
        let (sampled, terminal) =
            Serving::dense_sampled_rows(&rows, &slots, &pending, &self.live, &self.serving.eos);
        let commit: Vec<bool> = rows.iter().map(Option::is_some).collect();
        for (row, commit) in commit.iter().enumerate() {
            if *commit {
                self.commits
                    .push((launch.sequence, self.live[row].slot, sampled[row]));
            }
        }
        let done = self.serving.commit_dense_publications(
            &mut self.live,
            &sampled,
            &terminal,
            None,
            &commit,
        )?;
        self.done.extend(done);
        Ok(())
    }
}

pub(crate) fn prefetch_facts() -> DenseLookaheadFacts {
    DenseLookaheadFacts {
        lanes: 1,
        has_session: true,
        logits_dump: false,
        groups: 1,
        logprob_lane: false,
        grammar_lane: false,
        mtp_lane: false,
        graph_contract: true,
        frames: Some(2),
        frame_index: true,
        pending_state_view: true,
        consumes_pending_page: true,
        hosts_pending_input: false,
        join_active: false,
    }
}

/// The steady-state drain issues the successor before the wait when the
/// drain reads no device state first. A gated lane's pending page, the
/// logits verifier and a live set the launch does not cover each keep the
/// wait-first order. Full Engram delivery is not a blocker: the
/// consumer-completed event orders the successor's copy after the previous
/// graph.
#[test]
fn the_drain_prefetches_before_the_wait_only_without_a_device_read() {
    let facts = |pending_page_lane, verify, covers| DenseDrainFacts {
        lanes: 8,
        pending_page_lane,
        verify,
        covers,
    };
    assert!(
        dense_prefetch_first(&facts(false, false, true)),
        "the default dense drain has no device read before the launch"
    );
    assert_eq!(
        dense_drain_schedule(true),
        [DenseDrainAction::Prefetch, DenseDrainAction::Wait]
    );
    assert_eq!(
        dense_drain_schedule(false),
        [DenseDrainAction::Wait, DenseDrainAction::Prefetch]
    );
    for blocked in [
        facts(true, false, true),
        facts(false, true, true),
        facts(false, false, false),
        DenseDrainFacts {
            lanes: 0,
            ..facts(false, false, true)
        },
    ] {
        assert!(!dense_prefetch_first(&blocked), "{blocked:?}");
    }
}

/// The drain order changes when the successor is enqueued, not what the
/// current step commits. Run the production sampler and publication path
/// over the same fake row in both orders: the committed pending token,
/// generated count, step count and text are identical, and the prefetch
/// sits before the modeled device completion in the early order and after
/// it in the late one.
#[test]
fn the_drain_prefetch_order_commits_the_same_row() {
    let run = |prefetch_first: bool| {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.streaming = false;
        lane.slot = 0;
        lane.resume.generation = 7;
        lane.budget = 8;
        lane.pending = -1;
        let mut serving = replay_serving(false, &[], false);
        serving.session_cache = true;
        let mut live = vec![lane];
        let rows = vec![Some((vec![7u32], 1i64))];
        let slots = vec![0i64];
        let mut clock_us = 0u64;
        let mut events = Vec::new();
        for action in dense_drain_schedule(prefetch_first) {
            match action {
                DenseDrainAction::Prefetch => {
                    events.push((clock_us, "prefetch"));
                    clock_us += 1;
                }
                DenseDrainAction::Wait => {
                    clock_us += 6_000;
                    events.push((clock_us, "wait"));
                }
            }
        }
        let (sampled, terminal) =
            Serving::dense_sampled_rows(&rows, &slots, &[], &live, &serving.eos);
        serving
            .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
            .expect("the one committed row");
        let lane = &live[0];
        (
            events,
            lane.pending,
            lane.generated,
            lane.steps,
            lane.out.clone(),
        )
    };
    let early = run(true);
    let late = run(false);
    assert_eq!(
        (early.1, early.2, early.3, early.4.clone()),
        (late.1, late.2, late.3, late.4.clone()),
        "the two orders commit the same token, counts and text"
    );
    assert_eq!(early.1, 7, "the sampled token is the next input");
    assert_eq!(early.2, 1, "one token was generated");
    assert_eq!(early.3, 1, "one step was committed");
    assert_eq!(early.4, vec![7], "the published text is unchanged");
    let position = |events: &[(u64, &str)], name: &str| {
        events
            .iter()
            .position(|(_, event)| *event == name)
            .expect("the event ran")
    };
    assert!(
        position(&early.0, "prefetch") < position(&early.0, "wait"),
        "the default drain enqueues the successor before the wait"
    );
    assert!(
        position(&late.0, "prefetch") > position(&late.0, "wait"),
        "a device read before the launch keeps the wait-first order"
    );
}

/// A padded cover launch delivers the launched width's positions, not the
/// live lanes: five live rows run a `decode16` graph, whose `_hash` grid
/// covers 16 positions. The delivery count is the graph width (16), so the
/// worker gathers all 16 x heads compact rows; positions 5..16 are the
/// graph's `-1` dead tail and the worker zero-fills them.
/// A padded cover launch runs a `decode16` graph for five live rows. Its
/// `_hash` grid covers 16 positions, so the delivery's *capacity* is 16;
/// the uploaded extent is the five-lane live prefix (`5 x heads`), and the
/// dead tail keeps the boot zero because its hashes are `-1` and the
/// lookup masks them.
#[test]
fn a_padded_cover_launch_delivers_the_launched_widths_positions() {
    let graph = |name: &str| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let contracts = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/padded-cover"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![graph("decode16")],
        },
        frontend: Default::default(),
        max_sequence_tokens: 8192,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 16,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let live = 5;
    let launches = cover_launches_with(
        &contracts.model,
        live,
        &DecodeExclusions::default(),
        &crate::decode_cover::CoverCosts::new(),
    );
    assert_eq!(
        launches,
        vec![crate::decode_cover::CoverLaunch { width: 16, live }],
        "the only captured width covers five live rows with a padded launch"
    );
    let graph = decode_graph_for(&contracts.model, launches[0].width).expect("decode16");
    assert_eq!(graph, "decode16");
    assert_eq!(
        engram_tokens_for(&contracts, &plan, &graph).expect("delivery count"),
        16,
        "the launched width, not the five live lanes"
    );
}

/// A prefill report's live window is the launch's upload prefix; a
/// decode/spec report names no window and consumes its whole packed width.
#[test]
fn the_engram_live_count_is_the_prefill_window_or_the_packed_width() {
    let mut report = crate::contract_stage::Report {
        graph: "prefill4096".to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 7,
        prompt_end: 58,
        frame: 0,
        sequence: 1,
        boundary: None,
    };
    assert_eq!(Serving::engram_live_tokens(&report, 4096), 51);
    assert_eq!(
        Serving::engram_live_tokens(&report, 32),
        32,
        "a window wider than the packed width is clamped"
    );
    report.graph = "decode32".to_string();
    report.prompt_start = 0;
    report.prompt_end = 0;
    assert_eq!(
        Serving::engram_live_tokens(&report, 32),
        32,
        "a decode launch consumes every packed row"
    );
}

/// The consumer-completed event is the gate that makes the successor safe:
/// the next copy waits until the previous graph finished reading the
/// shared device plane. With it, full delivery admits the lookahead and the
/// early drain order again. A split ladder still uses no more groups than
/// Engram has host frames, because each group owns one frame's ticket and
/// failure slot.
#[test]
fn engram_full_admits_the_successor_behind_the_consumer_event() {
    assert_eq!(
        dense_lookahead_verdict(&prefetch_facts()),
        None,
        "the consumer wait, not the frame count, is the successor's safety edge"
    );
    assert!(
        dense_prefetch_first(&DenseDrainFacts {
            lanes: 1,
            pending_page_lane: false,
            verify: false,
            covers: true,
        }),
        "the drain may arm the successor before its wait"
    );
    assert_eq!(
        dense_drain_schedule(true),
        [DenseDrainAction::Prefetch, DenseDrainAction::Wait]
    );
    assert_eq!(
        dense_group_pipeline_frames(4, true),
        crate::engram_delivery::STAGING_FRAMES,
        "full delivery's frame accounting is two, even with four completion frames"
    );
    assert_eq!(
        dense_group_pipeline_frames(4, false),
        4,
        "without Engram delivery the completion table is the only frame bound"
    );
    assert!(
        dense_group_pipeline_choice(true, 2, Some(dense_group_pipeline_frames(2, true))),
        "a two-group ladder fits the two Engram frames"
    );
    assert!(
        !dense_group_pipeline_choice(true, 3, Some(dense_group_pipeline_frames(4, true))),
        "a third group would reuse a frame whose ticket is still armed"
    );
}

/// A prefill `ensure_built` failure returns while the launched graph is
/// still in flight. The tail must drain the serving stream and consume the
/// Engram ticket first; otherwise an abandoned graph writes into pages the
/// next admission reuses and the ticket FIFO reports the wrong launch.
#[test]
fn a_prefill_tail_error_drains_and_finishes_before_returning() {
    #[derive(Default)]
    struct Tail {
        events: Vec<&'static str>,
        fail_sync: bool,
        fail_finish: bool,
    }

    fn run(tail: &mut Tail, ensure: Result<()>) -> Result<()> {
        run_prefill_tail(
            tail,
            |tail| {
                tail.events.push("ensure");
                ensure
            },
            |tail| {
                tail.events.push("drain");
                if tail.fail_sync {
                    Err(anyhow::anyhow!("drain failed"))
                } else {
                    Ok(())
                }
            },
            |tail| {
                tail.events.push("finish");
                if tail.fail_finish {
                    Err(anyhow::anyhow!("finish failed"))
                } else {
                    Ok(())
                }
            },
        )
    }

    // The build fails: the launch is drained and its ticket consumed, and
    // the original error is what the wave aborts with.
    let mut tail = Tail::default();
    let error = run(&mut tail, Err(anyhow::anyhow!("ensure_built failed")))
        .expect_err("the ensure error returns");
    assert_eq!(error.to_string(), "ensure_built failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // The success path keeps the same order.
    let mut tail = Tail::default();
    run(&mut tail, Ok(())).expect("the tail succeeds");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // A failed sync still consumes the ticket, so the next finish cannot
    // pop this launch's ticket.
    let mut tail = Tail {
        fail_sync: true,
        ..Tail::default()
    };
    let error = run(&mut tail, Ok(())).expect_err("the sync error returns");
    assert_eq!(error.to_string(), "drain failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);

    // Best-effort drain/finish failures on the error path do not mask the
    // window error.
    let mut tail = Tail {
        fail_sync: true,
        fail_finish: true,
        ..Tail::default()
    };
    let error = run(&mut tail, Err(anyhow::anyhow!("ensure_built failed")))
        .expect_err("the window error survives");
    assert_eq!(error.to_string(), "ensure_built failed");
    assert_eq!(tail.events, ["ensure", "drain", "finish"]);
}

/// One launch record with an armed Engram ticket and one staged row.
pub(crate) fn engram_test_inflight(
    ticket: Option<crate::engram_delivery::EngramTicketGuard>,
) -> DenseInflight {
    DenseInflight {
        sequence: 9,
        frame: 0,
        slots: vec![0],
        generations: vec![1],
        prefix_tags: vec![0],
        lease_tags: vec![0],
        event: None,
        timeline: None,
        engram: ticket,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    }
}

/// [`engram_test_inflight`] with the host staging frame an asynchronous
/// pipelined group carries: three writes stand in for a decode block, and
/// the frame owns the source of each queued `copy_htod_async`.
pub(crate) fn engram_test_staged_inflight(
    ticket: Option<crate::engram_delivery::EngramTicketGuard>,
) -> DenseInflight {
    let writes = (0..3)
        .map(|index| ember_core::FrameWrite {
            launch: 0,
            buffer: format!("staged{index}"),
            offset: 0,
            alloc: None,
            data: Some(vec![index as u8; 8]),
            len: 8,
            addr: 0x1000 + 8 * index as u64,
            synchronous: false,
            stream: None,
        })
        .collect();
    DenseInflight {
        staged: Some(ember_core::Frame {
            writes,
            ..ember_core::Frame::default()
        }),
        ..engram_test_inflight(ticket)
    }
}

/// B1(a): the completion-group release is terminal for its lanes. An armed
/// ticket can survive there with `dense_inflight == None` (the group decode
/// seam bypassed `decode_step_and_fence`); the release must abort it, and
/// the next request must pop its own ticket.
#[test]
fn a_completion_group_release_aborts_an_armed_ticket_with_no_inflight() {
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let abandoned = delivery.arm_for_test("abandoned-completion");
    serving.engram_delivery = Some(delivery);
    assert!(serving.dense_inflight.is_none());

    let mut lanes: Vec<Live> = Vec::new();
    serving.release_completion_lanes(&mut lanes);
    // The abandoned launch's record (and its guard) is still alive here:
    // the assertions below test the release's own abort, not the guard.
    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the release cleared the abandoned launch's ticket"
    );
    let _second = delivery.arm_for_test("second-request");
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second-request"),
        "the second request owns the FIFO head"
    );
    delivery
        .finish()
        .expect("the second request finishes its own ticket");
    assert_eq!(delivery.pending_graph_for_test(), None);
    drop(abandoned);
}

/// B1(b): the lookahead prefetch runs after `drain_dense_inflight` took the
/// current launch. A failure there returns before the current launch's
/// `finish`; dropping that record must abort its ticket so the second
/// request's `finish` does not report the abandoned launch.
#[test]
fn a_failed_lookahead_prefetch_aborts_the_launch_it_left_behind() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let ticket = delivery.arm_for_test("abandoned-lookahead");
    serving.engram_delivery = Some(delivery);
    serving.dense_inflight = Some(engram_test_inflight(Some(ticket)));
    let mut live = vec![test_live(conn)];

    FAIL_DENSE_PREFETCH.with(|flag| flag.set(true));
    let error = match serving.drain_dense_inflight(&mut live, 0, false) {
        Ok(_) => panic!("the injected prefetch failure must return"),
        Err(error) => error,
    };
    FAIL_DENSE_PREFETCH.with(|flag| flag.set(false));
    assert!(
        error
            .to_string()
            .contains("injected dense prefetch failure"),
        "{error:#}"
    );
    assert!(
        serving.dense_inflight.is_none(),
        "the drain took the current launch before the prefetch"
    );

    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the dropped launch's ticket is gone"
    );
    let _second = delivery.arm_for_test("second-request");
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second-request")
    );
    delivery
        .finish()
        .expect("the second request finishes its own ticket");
    assert_eq!(delivery.pending_graph_for_test(), None);
}

/// B1(c), #1 / 3642: a pipelined split dense step that aborts
/// retains every group it launched but never drained.
///
/// `restore_dense_groups` is the error seam both the launch and drain arms
/// of `decode_dense_groups` take. A later pipelined group was staged with
/// `copy_htod_async` (`pipeline && group > 0`), so its `DenseInflight.staged`
/// frame is the source of copies that may still be queued on the serving
/// stream; dropping the record frees that frame and returns the group's rows
/// to a graph that can still write them. The disposition is therefore the
/// same one `drain_dense_group` uses for its own launch: retain the record in
/// `retired_launches` (leaked by `Drop for Serving`), freeze the pool so the
/// lanes' leases return nothing, and clear the Engram ledger without a stream
/// wait. The lanes themselves still return to the wave so the abort answers
/// them and releases their permits.
#[test]
fn an_aborted_pipelined_step_retains_every_undrained_group() {
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(PagePool::new(8));
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let second = delivery.arm_for_test("group-1");
    let third = delivery.arm_for_test("group-2");
    serving.engram_delivery = Some(delivery);
    let before = serving.kv_pool.as_ref().expect("pool").free_pages();
    let (conn0, _c0) = pair();
    let (conn1, _c1) = pair();
    let (conn2, _c2) = pair();
    let mut current = test_live(conn0);
    current.slot = 0;
    let mut second_lane = test_live(conn1);
    second_lane.slot = 1;
    let mut third_lane = test_live(conn2);
    third_lane.slot = 2;
    let mut slots: Vec<Option<Live>> = vec![None, None, None];
    // Group 0 drains first and fails; groups 1 and 2 are already enqueued.
    let mut launched = vec![
        None,
        Some(LaunchedDenseGroup {
            inflight: engram_test_staged_inflight(Some(second)),
            pending_input: true,
            lanes: vec![second_lane],
            keyed: vec![(1, 1)],
        }),
        Some(LaunchedDenseGroup {
            inflight: engram_test_staged_inflight(Some(third)),
            pending_input: true,
            lanes: vec![third_lane],
            keyed: vec![(2, 2)],
        }),
    ];
    restore_dense_groups(
        &mut serving,
        &mut slots,
        &mut launched,
        vec![current],
        vec![(0, 0)],
    );
    assert!(
        launched.iter().all(Option::is_none),
        "every launched group leaves the schedule"
    );
    assert!(
        slots.iter().all(Option::is_some),
        "every lane returns to the wave for the abort to answer"
    );
    assert_eq!(
        serving.retired_launches.len(),
        2,
        "both undrained launches are retained, not dropped"
    );
    assert!(
        serving
            .retired_launches
            .iter()
            .all(|next| next.staged.is_some()),
        "each retained record keeps the host frame its queued H2D copies read"
    );
    assert!(serving.abandoned_launch, "the disposition is recorded");
    let pool = serving.kv_pool.as_ref().expect("pool");
    assert!(
        pool.frozen(),
        "the groups' rows may still be written, so no page may be re-leased"
    );
    assert_eq!(
        pool.free_pages(),
        before,
        "returning the lanes' leases must add no page to the free set"
    );
    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the retained launches' tickets are cleared without a stream wait"
    );
    let _next = delivery.arm_for_test("second-request");
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second-request"),
        "the next request owns the FIFO head"
    );
    delivery
        .finish()
        .expect("the second request finishes its own ticket");
    assert_eq!(delivery.pending_graph_for_test(), None);
}

/// One active lane is a prefetch width: the successor's row fits the other
/// completion frame and its input token is the device pending page, so the
/// default boot enqueues it at the same clock point as this launch. The
/// only wait is the drain the successor's device work overlaps.
#[test]
fn one_active_lane_enqueues_its_successor_before_the_drain() {
    assert_eq!(
        dense_lookahead_verdict(&prefetch_facts()),
        None,
        "a lone lane is a prefetch width"
    );
    let mut clock = FakeDenseClock::default();
    clock.run(&dense_step_schedule(1, true, false), 6_000);
    assert_eq!(
        clock.actions,
        vec![
            (0, DenseStepAction::Launch(0)),
            (0, DenseStepAction::Prefetch),
            (6_000, DenseStepAction::Drain(0)),
        ],
        "the successor launch sits before the drain, with no wait between launches"
    );
}

/// The session cache no longer refuses the dense prefetch. Its only
/// checkpoint is the page-whole prompt boundary the prefill ladder writes
/// before the first decode launch (OMPCACHE, `77c8a175`); there is no
/// post-decode snapshot for a prefetched successor to overtake. This boot
/// has no CUDA session, so the next real fact is the refusal that remains.
#[test]
fn a_session_cache_boot_does_not_refuse_the_dense_prefetch() {
    let (conn, _client) = pair();
    let lane = test_live(conn);
    let mut serving = replay_serving(false, &[], false);
    serving.session_cache = true;
    assert_eq!(
        serving.dense_lookahead_refusal(&[&lane], "decode1"),
        Some("no CUDA session"),
        "the stale session-cache guard is gone; the package facts decide"
    );
}

/// An `--mtp` boot's multi-lane dense wave plans its successor prefetch.
/// Before the fix the boot-level `mtp` fact refused the dense lookahead
/// with `MTP serving`, so the dense arm lost the successor prefetch
/// entirely: measured 0/42216 `(prefetch)` step lines at
/// C8-C32 (-22.9..-31.8% steps). These lanes are dense-prefilled
/// (`mtp == None`), so only the boot flag could refuse them.
#[test]
fn an_mtp_boot_multi_lane_dense_step_plans_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..8i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1];
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode8"),
        None,
        "a dense wave on an --mtp boot has no refusing fact"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode8"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(prefetch.graph, "decode8");
    assert_eq!(prefetch.slots, (0..8).collect::<Vec<_>>());
}

/// The surviving gate: a lane that carries a speculative sidecar never
/// prefetches its successor, on any boot. Fails before the fix — the
/// boot-level `mtp` reason refused first — and passes after: the per-lane
/// `mtp_lane` refusal is what refuses at head, the real spec arm.
#[test]
fn an_mtp_boot_sidecar_lane_still_refuses_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1];
    lane.steps = 0;
    lane.budget = 4096;
    lane.pending = 0;
    lane.streaming = false;
    lane.mtp = Some(mtp_test_sidecar());
    assert_eq!(
        serving.dense_lookahead_refusal(&[&lane], "decode1"),
        Some("a lane has an MTP sidecar"),
        "the speculative one-lane arm never prefetches"
    );
}

/// The default-path identity pin: the same multi-lane dense wave with
/// the boot flag off (`serving.mtp == false`) plans the same `decode8`
/// successor. The removed fact read the boot flag — false on a default
/// boot — so its branch was dead on the default path: this test passes
/// before and after the change (run on base `1376fe68` too).
#[test]
fn a_default_boot_multi_lane_dense_step_plans_the_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..8i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1];
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode8"),
        None,
        "a dense wave on a default boot has no refusing fact"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode8"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(prefetch.graph, "decode8");
    assert_eq!(prefetch.slots, (0..8).collect::<Vec<_>>());
}

/// The dense arms the C8 cell runs on an `--mtp` boot: eight prefilled
/// lanes, no sidecar (the cohort is wider than one).
pub(crate) fn dense_wave_lanes(count: i64) -> Vec<Live> {
    (0..count)
        .map(|slot| {
            let (conn, _client) = pair();
            let mut lane = test_live(conn);
            lane.slot = slot;
            lane.ids = vec![1];
            lane.steps = 0;
            lane.budget = 4096;
            lane.pending = 0;
            lane.streaming = false;
            lane
        })
        .collect()
}

/// The dense launch path is identical whether the boot passed `--mtp`.
///
/// Same eight prefilled lanes, same step: both boots plan the same
/// successor, the same cover and the same ordered launches. The plan's
/// `costs`/`round_costs`/`acceptance` are the boot's arm diagnostics and
/// the table a *later* admission prices itself from (`mtp_speculation_arm`
/// reads the current plan); `arms` is each lane's prefilled arm. Those are
/// receipt facts, not launches, so they are not part of this comparison.
/// The plan never reads the request's packed bit; the request construction
/// is pinned by [`an_mtp_boot_dense_decode_request_is_the_default_boots`],
/// [`the_three_dense_sites_request_the_default_boots_key`] and by
/// `Request::new`'s two-argument signature.
#[test]
fn an_mtp_boot_dense_step_plan_is_identical_to_the_default_boot() {
    use crate::launch_plan::plan_step;
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let mut dense = replay_serving(false, &[], false);
    for serving in [&mut mtp, &mut dense] {
        serving.contracts.model = lookahead_model();
        serving.decode_wave = DecodeWave::Cover;
        serving.test_lookahead_session = Some((2, true));
    }
    let mtp_lanes = dense_wave_lanes(8);
    let dense_lanes = dense_wave_lanes(8);
    let empty = std::collections::BTreeSet::new();
    let mtp_report = mtp.plan_report(&mtp_lanes, &[], 7, false, &empty);
    let dense_report = dense.plan_report(&dense_lanes, &[], 7, false, &empty);
    assert_eq!(mtp_report.prefetch_allowed, dense_report.prefetch_allowed);
    assert_eq!(mtp_report.prefetch_graph, dense_report.prefetch_graph);
    assert_eq!(mtp_report.cover, dense_report.cover);
    let mtp_plan = plan_step(&[mtp_report]);
    let dense_plan = plan_step(&[dense_report]);
    let graph_for = |width: usize| Some(format!("decode{width}"));
    let mtp_launches = mtp_plan.launches(graph_for);
    let dense_launches = dense_plan.launches(graph_for);
    assert_eq!(
        mtp_launches, dense_launches,
        "the ordered dense launches are the boot's, not the flag's"
    );
    // A multi-lane dense step stages *one* dense decode launch on both
    // boots: the flag adds no draft head, no premise write and no verify
    // launch to a step that cannot speculate. The plan's second launch is
    // the successor prefetch, which is the same `decode8` graph staged for
    // the next step (the drain consumes it instead of re-launching), and
    // it is equal on both boots above.
    let decodes: Vec<_> = mtp_launches
        .iter()
        .filter(|launch| launch.kind == crate::launch_plan::LaunchKind::Decode)
        .collect();
    assert_eq!(
        decodes.len(),
        1,
        "one dense decode graph per step, eight lanes: {mtp_launches:?}"
    );
    assert_eq!(decodes[0].graph, "decode8");
    assert_eq!(decodes[0].slots, (0..8).collect::<Vec<_>>());
    assert_eq!(mtp_plan.cover, dense_plan.cover);
    assert_eq!(mtp_plan.prefetch, dense_plan.prefetch);
    assert_eq!(mtp_plan.lanes, dense_plan.lanes);
}

/// A dense decode launch plans the default boot's attention request.
///
/// The packed-row bit in `decode_attn::Request` is a captured-speculative
/// fact, never a dense one: a dense `decodeN` launch puts one lane on each
/// row on every boot. The base passed `self.mtp` at all three dense sites
/// (ladder seed, lone request, dense wave), so within one boot the seed and
/// the wave always agreed — there was no key mismatch and no lazy build
/// (the earlier check probe found 78 ladder keys with every 8-lane wave key
/// already present). What the bit did make was a dense key space of its own
/// on an `--mtp` boot (`-n8-1`, never the default boot's `-n8-0`), and it
/// feeds the M22 plan filter, which DSV41's decode graphs never trigger
/// . This
/// pins the unification: the request is unpacked and its key is the
/// default boot's. The three dense sites all call this constructor, and
/// `Request::new` has no packed parameter, so the pre-fix
/// `Request::new(..., self.mtp)` expression does not compile — the old
/// gap (a site could bypass the helper) is closed at the type level.
/// [`the_three_dense_sites_request_the_default_boots_key`] names each
/// site's expression, and [`an_mtp_boot_dense_wave_builds_the_unpacked_key`]
/// pins the wave's boot-key lookup.
#[test]
fn an_mtp_boot_dense_decode_request_is_the_default_boots() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let dense = replay_serving(false, &[], false);
    let request = mtp.dense_decode_request(131_072, 8);
    assert!(!request.packed_rows(), "a dense launch is one lane per row");
    assert_eq!(
        request.cache_key(),
        dense.dense_decode_request(131_072, 8).cache_key(),
        "the boot ladder and the dense wave use the same key"
    );
    assert!(
        request.cache_key().ends_with("-n8-0"),
        "the dense key carries the default packed bit: {}",
        request.cache_key()
    );
}

/// The three dense sites build the default boot's key.
///
/// One assertion per production expression: the ladder seed's request, the
/// lone request's and the dense wave's, each on an `mtp = true` serving
/// against a default serving. `Request::new` takes no packed bit, so these
/// helpers are the only requests a dense site can build; a revert to the
/// base's three-argument expression is a build error.
#[test]
fn the_three_dense_sites_request_the_default_boots_key() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    let dense = replay_serving(false, &[], false);
    let lanes = dense_wave_lanes(8);
    let refs: Vec<&Live> = lanes.iter().collect();
    let mtp_requests = [
        ("ladder seed", mtp.dense_decode_request(131_072, 8)),
        ("lone request", mtp.dense_lone_request(64, 128)),
        ("dense wave", mtp.dense_wave_request(&refs)),
    ];
    let dense_requests = [
        ("ladder seed", dense.dense_decode_request(131_072, 8)),
        ("lone request", dense.dense_lone_request(64, 128)),
        ("dense wave", dense.dense_wave_request(&refs)),
    ];
    for ((site, request), (_, expected)) in mtp_requests.iter().zip(dense_requests) {
        assert!(!request.packed_rows(), "{site} is not a packed launch");
        assert_eq!(
            request.cache_key(),
            expected.cache_key(),
            "{site} builds the default boot's key"
        );
        assert!(
            request.cache_key().ends_with("-0"),
            "{site} carries no packed bit: {}",
            request.cache_key()
        );
    }
}

/// An `--mtp` boot's dense wave builds the unpacked graph-cache key.
///
/// Invariant: a dense launch's attention request is never packed,
/// whatever the boot's flag. The base passed `self.mtp` at all three
/// dense `decode_attn::Request` sites (ladder seed, lone request, dense
/// wave), and a probe on the base boot found the seed and wave keys
/// always agreed within one boot, so this pins a key/semantics
/// unification — on an `--mtp` boot the dense keys move `-n8-1` to
/// `-n8-0`, unifying with the default boot's — not a lazy-build fix.
/// The test seeds the boot ladder through the production helpers exactly
/// as `preinstantiate_decode_ladder` does, then drives the wave helper's
/// request for the 8-lane width through `ensure_built`: `replay_serving`
/// has no CUDA session, so a packed key would miss the seeded rung and
/// panic in the builder. (No unit test can call the three site functions
/// themselves — they need a CUDA session; the constructor's signature is
/// what makes a site-level revert impossible.)
#[test]
fn an_mtp_boot_dense_wave_builds_the_unpacked_key() {
    let mut mtp = replay_serving(false, &[], false);
    mtp.mtp = true;
    mtp.mtp_catalog = Some(mtp_seam_catalog());
    mtp.contracts.model.graphs.push(ember_core::GraphContract {
        pending_token: None,
        name: "decode8".to_string(),
        kind: 5,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    });
    // Seed the boot ladder the way the boot does: every rung key from the
    // production helpers, always the unpacked request.
    let rungs = crate::decode_ladder::rungs(&mtp.contracts.model, 8, DecodeWave::Batched);
    let buckets = crate::decode_ladder::boot_buckets(mtp.contracts.max_sequence_tokens);
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    let boot_pos = buckets[build_index];
    for rung in &rungs {
        let exec = 1_000 + rung.width as u64;
        let boot = mtp.dense_decode_request(boot_pos, rung.live_rows[0]);
        for key in crate::decode_ladder::rung_keys(
            &rung.name,
            Some(boot),
            &rung.live_rows,
            &seeded_buckets,
        ) {
            mtp.built.insert(key, exec);
        }
    }
    // The wave site's own request for the 8-lane width: the widest
    // prompt-plus-budget bound in the cohort, one lane per row.
    let mut lanes = dense_wave_lanes(8);
    // The replay contract's declared window is 4,096 tokens; keep the
    // cohort's prompt-plus-budget bound inside the seeded buckets.
    for lane in &mut lanes {
        lane.budget = 64;
    }
    let refs: Vec<&Live> = lanes.iter().collect();
    let request = mtp.dense_wave_request(&refs);
    assert!(
        !request.packed_rows(),
        "a dense wave is one lane per row, whatever the boot flag"
    );
    let exec = mtp
        .ensure_built("decode8", false, Some(request), None)
        .expect("the wave request hits the boot-seeded unpacked key");
    assert_eq!(exec, 1_008, "the 8-wide rung's executable");
    assert!(
        request.cache_key().ends_with("-n8-0"),
        "the packed bit never entered the key: {}",
        request.cache_key()
    );
    for bucket in &seeded_buckets {
        let packed = crate::decode_ladder::cache_key(
            "decode8",
            Some(crate::decode_attn::Request::packed_for_test(*bucket, 8)),
        );
        assert!(
            !mtp.built.contains_key(&packed),
            "no packed key was registered: {packed}"
        );
    }
}

/// A package whose decode graphs take the successor's token from the device
/// pending page and cover every captured width: the package gates the dense
/// lookahead reads. `replay_contracts` names only `decode1`/`prefill64` and
/// declares no pending-token view, so the agreement tests install this one.
pub(crate) fn lookahead_model() -> ember_core::ModelContract {
    ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]
        .iter()
        .map(|name| ember_core::GraphContract {
            pending_token: name
                .starts_with("decode")
                .then(|| "request_pending_token".to_string()),
            name: name.to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        })
        .collect(),
    }
}

/// One pooled lane under `--session-cache on`, at `steps` committed steps.
/// Two 128-token pages cover prompt token 0 plus 255 decodes.
pub(crate) fn pooled_session_lane(serving: &mut Serving, steps: u32) -> Vec<Live> {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1];
    lane.steps = steps;
    lane.budget = 4096;
    lane.pending = 0;
    lane.streaming = false;
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pooled boot")
        .lease(2)
        .expect("two admission pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    vec![lane]
}

/// A pooled speculative lane is funded for its committed tokens plus the
/// width of its next round, not for its round count.
///
/// `apply_mtp_outcome` advances `steps` once per round while a round commits
/// up to the catalogue width. The old horizon
/// (`ids.len() + steps + 1`) therefore funded five pages for 64 prompt +
/// 90 committed tokens and left the round's page-table tail `-1`, which the
/// device reads as page 0 or refuses.
#[test]
fn a_pooled_mtp_lane_is_funded_for_its_round_width() {
    let page = 16usize;
    let catalog = mtp_seam_catalog();
    let reserved = catalog.max_width();
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving.mtp_catalog = Some(catalog);
    let lane = |serving: &mut Serving| {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lane.ids = vec![1; 64];
        lane.budget = 512;
        lane.pending = 0;
        lane.streaming = false;
        lane.steps = 5;
        lane.generated = 90;
        lane.mtp = Some(mtp_test_sidecar());
        let lease = serving
            .kv_pool
            .as_ref()
            .expect("the pooled boot")
            .lease(5)
            .expect("five admission pages");
        lane.pages = lease.pages().iter().map(|id| *id as i32).collect();
        lane.pool_lease = Some(lease);
        lane
    };
    let target = pages_through(page, 64 + 90 + reserved);
    let round_only = pages_through(page, 64 + 5 + 1);
    assert!(
        target > round_only,
        "the fixture must distinguish the two horizons"
    );

    let mut planned = vec![lane(&mut serving)];
    let exhausted = serving.grow_planned_decode_pages(&mut planned);
    assert!(exhausted.is_empty(), "the planned boundary funds the lane");
    assert_eq!(
        planned[0].pages.len(),
        target,
        "the planned arm funds committed tokens plus the round width"
    );

    let mut single = vec![lane(&mut serving)];
    let ended = serving.grow_decode_pages(&mut single);
    assert!(ended.is_empty(), "the single-request arm funds the lane");
    assert_eq!(
        single[0].pages.len(),
        target,
        "the single-request arm uses the same horizon"
    );
}

/// A share boundary funds the whole decode stretch, not only the next
/// token. `grow_decode_pages` runs with `cached` moved out and ends a lane
/// locally on a refused lease, so a stretch step must never need it: the
/// boundary's planned growth covers K steps and the loop breaks before a
/// step the funded horizon does not cover. The break counts exactly the
/// lanes growth funds, so a lane the plan retires or settles cannot shorten
/// one rank's stretch.
#[test]
fn a_share_boundary_funds_the_whole_decode_stretch() {
    let page = 16usize;
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving
        .plan_override
        .as_mut()
        .expect("the replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    assert!(
        serving.pending_sentinel_declared(),
        "the fixture must declare the sampler sentinel"
    );
    let settled_sentinel = serving.stretch_settled_sentinel(13);
    assert!(
        settled_sentinel,
        "a multi-step stretch on the pooled boot probes the sentinel"
    );
    assert!(
        !serving.stretch_settled_sentinel(1),
        "one step runs no stretch"
    );
    assert_eq!(
        crate::decode_share::with_decode_share(None, || serving.planned_stretch_steps(1)),
        1,
        "unset keeps the one-step horizon"
    );
    assert_eq!(
        crate::decode_share::with_decode_share(Some(500_000), || {
            serving.planned_stretch_steps(1)
        }),
        13,
        "one 1024 rung at s=0.5, priced at the smallest seed step"
    );
    assert_eq!(
        crate::decode_share::with_decode_share(Some(750_000), || {
            serving.planned_stretch_steps(1)
        }),
        41,
        "the same rung at s=0.75"
    );
    assert_eq!(serving.planned_stretch_steps(0), 1, "no turn, no stretch");

    let mut live = pooled_session_lane(&mut serving, 20);
    let one = serving.lane_pages_needed(&live[0]);
    let target = serving.lane_pages_needed_for(&live[0], 13);
    assert!(target > one, "the fixture must distinguish the horizons");
    let exhausted = crate::decode_share::with_decode_share(Some(500_000), || {
        serving.grow_planned_stretch_pages(&mut live, 1)
    });
    assert!(exhausted.is_empty(), "the boundary funds the stretch");
    assert_eq!(live[0].pages.len(), target);
    assert!(
        serving.stretch_step_funded(&live, settled_sentinel),
        "a lane the boundary funded never needs the rank-local growth"
    );

    // A lane the plan will retire or settle does not decode this boundary.
    // Growth skips it, and the stretch guard must skip it too: counting it
    // would cut the stretch on one rank only.
    let mut skipped = pooled_session_lane(&mut serving, 0);
    skipped[0].slot = 1;
    skipped[0].ids = vec![1; 64];
    skipped[0].pending = -1;
    assert!(
        !serving.stretch_step_funded(&skipped, false),
        "without the sentinel the fixture's unfunded lane is counted"
    );
    assert!(
        serving.stretch_step_funded(&skipped, settled_sentinel),
        "a lane its sampler settled is not decoded and cannot stop the stretch"
    );
    skipped[0].pending = 0;
    skipped[0].done = true;
    assert!(
        serving.stretch_step_funded(&skipped, settled_sentinel),
        "a done lane growth skips cannot cut the stretch"
    );

    // A joiner adopted after the boundary's growth was not funded for the
    // stretch. Its first unfunded step ends the stretch before
    // `grow_decode_pages` could end the lane locally.
    let mut adopted = pooled_session_lane(&mut serving, 0);
    adopted[0].slot = 1;
    adopted[0].ids = vec![1; 64];
    assert!(
        !serving.stretch_step_funded(&adopted, settled_sentinel),
        "an unfunded adopted lane stops the stretch before a page is grown"
    );
}

/// The stretch guard reads the package's sampler sentinel, not a lane's
/// `-1` alone. A package without `request_pending_token` never publishes
/// that sentinel, so a `-1` lane is one growth funds: the guard must count
/// it, or one rank's stretch would stop where its peers run on.
#[test]
fn a_package_without_the_sentinel_counts_a_settled_stretch_lane() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    let mut settled = pooled_session_lane(&mut serving, 0);
    settled[0].slot = 1;
    settled[0].ids = vec![1; 64];
    settled[0].pending = -1;
    assert!(
        !serving.pending_sentinel_declared(),
        "the replay package declares no pending sentinel"
    );
    let settled_sentinel = serving.stretch_settled_sentinel(13);
    assert!(
        !settled_sentinel,
        "without the package sentinel the stretch cannot settle a lane"
    );
    assert!(
        serving.lane_pages_needed_for(&settled[0], 13) > settled[0].pages.len(),
        "the fixture must need a page beyond its lease"
    );
    assert!(
        !serving.stretch_step_funded(&settled, settled_sentinel),
        "the counted lane's unfunded step stops the stretch"
    );
    let exhausted = crate::decode_share::with_decode_share(Some(500_000), || {
        serving.grow_planned_stretch_pages(&mut settled, 1)
    });
    assert!(exhausted.is_empty(), "growth funds the counted lane");
    assert!(
        serving.stretch_step_funded(&settled, settled_sentinel),
        "growth and the guard agree: the funded lane cannot cut the stretch"
    );
}

/// A boundary's real plan and its funded growth agree: the share's
/// `decode_steps` never exceeds the upper bound the boundary leased pages
/// for, so the guard stays true for the whole stretch. The joiner's staged
/// 1024-token rung is the plan's priced turn, so its cost is the share's
/// rung.
#[test]
fn a_boundary_plan_never_exceeds_the_funded_stretch() {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    let mut lives = pooled_session_lane(&mut serving, 20);
    let (conn, _client) = pair();
    let mut joiner = test_live(conn);
    joiner.slot = 1;
    joiner.ids = vec![1; 2_048];
    joiner.budget = 8;
    joiner.pending = 0;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 1_024)));
    let joining = vec![joiner];
    let funded = crate::decode_share::with_decode_share(Some(500_000), || {
        serving.planned_stretch_steps(joining.len())
    });
    assert_eq!(funded, 13, "one 1024 rung at the smallest seed step");
    let exhausted = crate::decode_share::with_decode_share(Some(500_000), || {
        serving.grow_planned_stretch_pages(&mut lives, joining.len())
    });
    assert!(exhausted.is_empty(), "the boundary funds the stretch");
    assert_eq!(
        lives[0].pages.len(),
        serving.lane_pages_needed_for(&lives[0], funded),
        "the boundary leased the upper-bound horizon"
    );
    let plan = crate::decode_share::with_decode_share(Some(500_000), || {
        serving.submit_step_plan(&lives, &joining, 1, true, &exhausted)
    })
    .expect("the boundary plan");
    let work = plan.work.as_ref().expect("a prefill decision");
    assert_eq!(work.prefill.len(), 1, "the joiner's rung is the turn");
    assert_eq!((work.prefill[0].start, work.prefill[0].end), (0, 1_024));
    assert!(
        work.decode_steps <= funded,
        "the plan's {} steps exceed the funded {funded}",
        work.decode_steps
    );
    assert!(work.decode_steps > 1, "the share ran a stretch");
    let settled_sentinel = serving.stretch_settled_sentinel(work.decode_steps);
    assert!(
        !settled_sentinel,
        "the replay package declares no pending sentinel"
    );
    for step in 0..work.decode_steps {
        assert!(
            serving.stretch_step_funded(&lives, settled_sentinel),
            "step {step} needs a page the boundary did not fund"
        );
        lives[0].steps = lives[0].steps.saturating_add(1);
    }
    assert!(
        serving.stretch_step_funded(&lives, settled_sentinel),
        "the whole planned stretch is inside the funded horizon"
    );
}

/// A dense pooled lane keeps the pre- horizon: one page past the token
/// its next step writes, not the `generated` count.
///
/// In production a dense lane carries `generated == steps + 1` (the prefill
/// commits the admission token while `steps` is 0). Funding
/// `max(steps, generated) + 1` therefore grew one extra page per dense lane
/// and stopped `pooled_lane_grows_page` refusing the successor prefetch at a
/// page boundary — a dense-arm behaviour change under a spec-only fix
/// . The fixture sits exactly on a page edge: 64 prompt
/// tokens + 15 steps + 1 is 80 tokens (5 pages), and one more token would
/// lease a sixth.
#[test]
fn a_dense_pooled_lane_keeps_its_step_horizon() {
    let page = 16usize;
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1; 64];
    lane.budget = 512;
    lane.pending = 0;
    lane.streaming = false;
    lane.steps = 15;
    // The production dense shape: the admission token is already
    // committed, so `generated` runs one ahead of `steps`.
    lane.generated = 16;
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pooled boot")
        .lease(5)
        .expect("five admission pages");
    lane.pages = lease.pages().iter().map(|id| *id as i32).collect();
    lane.pool_lease = Some(lease);

    let mut planned = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut planned);
    assert!(exhausted.is_empty(), "the boundary needs no page");
    assert_eq!(
        serving.lane_pages_needed(&planned[0]),
        pages_through(page, 64 + 15 + 1),
        "a dense lane funds its next step, not `generated` plus another token"
    );
    assert_eq!(
        planned[0].pages.len(),
        5,
        "a dense lane that grew a page its next step does not write"
    );
    let mut single = vec![planned.pop().expect("the lane")];
    let ended = serving.grow_decode_pages(&mut single);
    assert!(ended.is_empty(), "the single-request arm agrees");
    assert_eq!(single[0].pages.len(), 5);
}
