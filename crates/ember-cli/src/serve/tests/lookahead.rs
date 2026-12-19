//! The `lookahead` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;

mod admission;
mod continuous_usage;
mod dense;
mod funding;
mod media;
mod streaming;
mod unversioned_chat;
pub(crate) use dense::engram_test_inflight;
pub(crate) use dense::lookahead_model;
pub(crate) use dense::pooled_session_lane;
pub(crate) use dense::prefetch_facts;
pub(crate) use dense::FakeDenseBackend;

/// Blocker 2 of review 400: `/v1/completions` (and every other deferred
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
                    false,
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
        .plan_ladder(
            31,
            4,
            &resume,
            &[],
            None,
            false,
            true,
            16,
            false,
            false,
            false,
            true,
        )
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
    let (hit_canonical, _) =
        messages_plan_stamped(&hit, &RequestStamp::now(), false).expect("hit plan");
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
            session: _,
            ..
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
    drop(stale_conn);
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
        session: _,
        ..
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
        session: _,
        ..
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
        session: _,
        ..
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
