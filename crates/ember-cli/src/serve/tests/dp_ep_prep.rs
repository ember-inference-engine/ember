//! Unit tests and CPU-only release A/B receipt for off-rank DP-EP request
//! preparation (`serve/dp_ep_prep.rs`).
use super::*;
use crate::rank_group::RankWorld;
use crate::serve::dp_ep_prep::{pre_prepare_dp_ep_batch_lane, DpEpPrePrepHandle};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn make_dp_ep_world() -> Arc<RankWorld> {
    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP4-EP4 contract"),
        )
        .expect("install DP4-EP4 parallelism");
    world
}

fn drain_socket(stream: &mut std::net::TcpStream) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let mut buf = Vec::new();
    let _ = std::io::Read::read_to_end(stream, &mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn dp_ep_async_prep_chat_messages_responses_match_local_bit_for_bit() {
    let world = make_dp_ep_world();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    let context_dead = Arc::new(AtomicBool::new(false));
    let env = serving.batch_prep_env(context_dead);

    let chat_body = serde_json::to_vec(&agent_conformance::trace_bodies("real-01")[0])
        .expect("trace chat body");
    let messages_body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-v4.1",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply with one word."}]
    }))
    .expect("messages body");
    let responses_body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-v4.1",
        "max_output_tokens": 32,
        "input": "Reply with one word."
    }))
    .expect("responses body");

    let cases = [
        (
            "/v1/chat/completions",
            "X-Ember-Request-Stamp: 1.a100\r\n",
            chat_body.as_slice(),
        ),
        (
            "/v1/messages",
            "X-Ember-Request-Stamp: 1.a101\r\nanthropic-version: 2023-06-01\r\n",
            messages_body.as_slice(),
        ),
        (
            "/anthropic/v1/messages",
            "X-Ember-Request-Stamp: 1.a102\r\n",
            messages_body.as_slice(),
        ),
        (
            "/v1/responses",
            "X-Ember-Request-Stamp: 1.a103\r\n",
            responses_body.as_slice(),
        ),
    ];

    for (idx, (path, headers, body)) in cases.into_iter().enumerate() {
        // Baseline local preparation on a clean miss.
        let (mut local_conn, _local_client) = pair();
        let rest: String = headers
            .lines()
            .skip(1)
            .map(|l| format!("{l}\r\n"))
            .collect();
        let local_headers = format!("X-Ember-Request-Stamp: 9.local{idx:x}\r\n{rest}");
        let local = prepare_batch_lane(&mut serving, &mut local_conn, &local_headers, body, path)
            .expect("local prepare");

        // Background off-rank preparation + zero-copy DP-EP consumption.
        let hits_before = world.batch_prep().dp_ep_hits();
        pre_prepare_dp_ep_batch_lane(&env, &world, "POST", path, body, headers);
        let (mut async_conn, _async_client) = pair();
        let async_lane = prepare_batch_lane(&mut serving, &mut async_conn, headers, body, path)
            .expect("async prepare hit");
        assert_eq!(
            world.batch_prep().dp_ep_hits(),
            hits_before + 1,
            "route {path} must consume background-prepared entry"
        );

        assert_eq!(
            async_lane.input.ids, local.input.ids,
            "ids mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.session_boundary, local.input.session_boundary,
            "session_boundary mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.exact_end_ok, local.input.exact_end_ok,
            "exact_end_ok mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.shared_head, local.input.shared_head,
            "shared_head mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.budget, local.input.budget,
            "budget mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.sampling, local.input.sampling,
            "sampling mismatch on {path}"
        );
        assert_eq!(
            async_lane.input.native.as_ref().map(|n| &n.schemas),
            local.input.native.as_ref().map(|n| &n.schemas),
            "native schemas mismatch on {path}"
        );
    }
}

#[test]
fn dp_ep_async_continuation_inherits_trace_tools_without_caching_delta_bytes() {
    const PATH: &str = "/v1/chat/completions";
    const HEADERS: &str =
        "X-Ember-Request-Stamp: 1.c003\r\nX-Ember-Continuation-Clock-Ms: 3600099\r\n";
    const EXPIRED: &str =
        "X-Ember-Request-Stamp: 1.c004\r\nX-Ember-Continuation-Clock-Ms: 3600100\r\n";
    let world = make_dp_ep_world();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let mut delta = agent_conformance::trace_bodies("real-01").remove(0);
    let expected = chat_input(&serving, &serving.tokenizer, &delta, PATH).unwrap();
    let tools = delta
        .as_object_mut()
        .unwrap()
        .shift_remove("tools")
        .unwrap();
    let prefix: Vec<_> = delta["messages"]
        .as_array_mut()
        .unwrap()
        .drain(..2)
        .collect();
    serving.cache_now_override = Some(100);
    let created = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({"messages":prefix,"tools":tools,"ttl_secs":3600}))
            .unwrap(),
        "",
    );
    assert!(created.starts_with("HTTP/1.1 201 Created"), "{created}");
    delta["continuation_id"] = response_body(&created)["id"].clone();
    let body = serde_json::to_vec(&delta).unwrap();
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
    let before = serving.raw_body_cache.stats();
    pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &body, HEADERS);
    let (mut conn, _client) = pair();
    let lane = prepare_batch_lane(&mut serving, &mut conn, HEADERS, &body, PATH).unwrap();
    assert_eq!(world.batch_prep().dp_ep_hits(), 1);
    assert_eq!(lane.input.ids, expected.ids);
    assert_eq!(lane.req["tools"], tools);
    assert_eq!(lane.input.session_boundary, expected.session_boundary);
    assert_eq!(serving.raw_body_cache.stats(), before);

    // Same delta and rank, new stamp: the worker's local uptime cannot
    // extend the anchor lifetime or turn the prior result into a cache hit.
    pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &body, EXPIRED);
    let (mut conn, _client) = pair();
    assert!(prepare_batch_lane(&mut serving, &mut conn, EXPIRED, &body, PATH).is_none());
    assert_eq!(world.batch_prep().dp_ep_hits(), 1);
    assert_eq!(serving.raw_body_cache.stats(), before);
}

#[test]
fn dp_ep_async_prep_respects_auth_files_context_dead_and_refusals() {
    let world = make_dp_ep_world();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    serving.api_keys = Some(Arc::new(crate::serve::api_keys::ApiKeys::from_plain(
        "test-token",
    )));
    let context_dead = Arc::new(AtomicBool::new(false));
    let env = serving.batch_prep_env(Arc::clone(&context_dead));
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}]}"#;

    // 1. Unauthorized request must not populate cache and still fails 401 locally.
    let bad_headers = "X-Ember-Request-Stamp: 1.b001\r\nAuthorization: Bearer wrong\r\n";
    pre_prepare_dp_ep_batch_lane(
        &env,
        &world,
        "POST",
        "/v1/chat/completions",
        body,
        bad_headers,
    );
    let (mut conn, mut client) = pair();
    assert!(prepare_batch_lane(
        &mut serving,
        &mut conn,
        bad_headers,
        body,
        "/v1/chat/completions",
    )
    .is_none());
    drop(conn);
    let reply = drain_socket(&mut client);
    assert!(
        reply.starts_with("HTTP/1.1 401"),
        "unexpected auth reply: {reply}"
    );
    assert_eq!(world.batch_prep().dp_ep_hits(), 0);

    // 2. context_dead skips background prep and still returns 503 locally.
    context_dead.store(true, Ordering::Release);
    serving.context_dead = true;
    let ok_headers = "X-Ember-Request-Stamp: 1.b002\r\nAuthorization: Bearer test-token\r\n";
    pre_prepare_dp_ep_batch_lane(
        &env,
        &world,
        "POST",
        "/v1/chat/completions",
        body,
        ok_headers,
    );
    let (mut conn, mut client) = pair();
    assert!(prepare_batch_lane(
        &mut serving,
        &mut conn,
        ok_headers,
        body,
        "/v1/chat/completions",
    )
    .is_none());
    drop(conn);
    let reply = drain_socket(&mut client);
    assert!(
        reply.starts_with("HTTP/1.1 503"),
        "unexpected dead reply: {reply}"
    );
    assert_eq!(world.batch_prep().dp_ep_hits(), 0);

    // 3. Invalid JSON drops guard Uncached and local path writes exact 400.
    context_dead.store(false, Ordering::Release);
    serving.context_dead = false;
    let bad_json_headers = "X-Ember-Request-Stamp: 1.b003\r\nAuthorization: Bearer test-token\r\n";
    pre_prepare_dp_ep_batch_lane(
        &env,
        &world,
        "POST",
        "/v1/chat/completions",
        b"{not-json",
        bad_json_headers,
    );
    let (mut conn, mut client) = pair();
    assert!(prepare_batch_lane(
        &mut serving,
        &mut conn,
        bad_json_headers,
        b"{not-json",
        "/v1/chat/completions",
    )
    .is_none());
    drop(conn);
    let reply = drain_socket(&mut client);
    assert!(
        reply.starts_with("HTTP/1.1 400"),
        "unexpected 400 reply: {reply}"
    );
    assert_eq!(world.batch_prep().dp_ep_hits(), 0);

    // 4. Non-empty Files API store bypasses Messages pre-prep cleanly.
    let upload_headers = "Content-Type: multipart/form-data; boundary=BOUND\r\n";
    let upload_body = b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--BOUND--\r\n";
    let _ = crate::serve::files::upload(&serving.files, upload_body, upload_headers, "scope")
        .expect("upload file");
    let msg_headers = "X-Ember-Request-Stamp: 1.b004\r\nAuthorization: Bearer test-token\r\nanthropic-version: 2023-06-01\r\n";
    let msg_body =
        br#"{"model":"deepseek-v4.1","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
    pre_prepare_dp_ep_batch_lane(&env, &world, "POST", "/v1/messages", msg_body, msg_headers);
    let (mut conn, _client) = pair();
    assert!(prepare_batch_lane(
        &mut serving,
        &mut conn,
        msg_headers,
        msg_body,
        "/v1/messages"
    )
    .is_some());
    assert_eq!(world.batch_prep().dp_ep_hits(), 0);

    // 5. make_task filters out barriers, GETs, and unstamped requests.
    let pool = DpEpPrePrepHandle::spawn_with_workers(env, Arc::clone(&world), 16, 1);
    assert!(pool
        .make_task(
            "POST",
            crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH,
            b"",
            "X-Ember-Request-Stamp: 1.b005\r\n",
        )
        .is_none());
    assert!(pool
        .make_task("GET", "/v1/chat/completions", body, ok_headers)
        .is_none());
    assert!(pool
        .make_task("POST", "/v1/chat/completions", body, "")
        .is_none());
    assert!(pool
        .make_task("POST", "/v1/chat/completions", body, ok_headers)
        .is_some());
}

#[test]
fn dp_ep_worker_pool_prepares_recorded_agent_turns_off_rank_before_admission() {
    let world = make_dp_ep_world();
    let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
    let pool = DpEpPrePrepHandle::spawn_with_workers(env, Arc::clone(&world), 64, 2);

    let traces = ["real-01", "real-03", "real-05", "real-09"];
    let rows: Vec<_> = traces
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let body = serde_json::to_vec(&agent_conformance::trace_bodies(id)[0]).expect("body");
            let headers = format!("X-Ember-Request-Stamp: 2.c{i:03x}\r\n");
            (headers, body)
        })
        .collect();

    for (headers, body) in &rows {
        let task = pool
            .make_task("POST", "/v1/chat/completions", body, headers)
            .expect("eligible task");
        pool.submit(task);
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut lanes = Vec::with_capacity(rows.len());
    for (headers, body) in &rows {
        let (mut conn, _client) = pair();
        let lane = prepare_batch_lane(
            &mut serving,
            &mut conn,
            headers,
            body,
            "/v1/chat/completions",
        )
        .expect("admitted lane");
        assert!(Instant::now() < deadline);
        lanes.push(lane);
    }
    drop(pool);
    for (i, lane) in lanes.iter().enumerate() {
        let expected = chat_input(
            &serving,
            &serving.tokenizer,
            &agent_conformance::trace_bodies(traces[i])[0],
            "/v1/chat/completions",
        )
        .expect("expected input");
        assert_eq!(lane.input.ids, expected.ids);
        assert_eq!(lane.input.session_boundary, expected.session_boundary);
    }
}

#[test]
fn dp_ep_inline_fallback_respects_keep_batch_payload_and_matches_async() {
    const PATH: &str = "/v1/chat/completions";
    let turns = agent_conformance::trace_bodies("real-01");
    let body0 = serde_json::to_vec(&turns[0]).unwrap();
    let body1 = serde_json::to_vec(&turns[1]).unwrap();
    let mut controls1 = turns[1].clone();
    controls1.as_object_mut().unwrap().shift_remove("messages");

    // 1. keep_batch_payload = false: inline DP-EP fallback populates RawChatPrefixCache,
    //    compacts `lane.req`, and matches off-rank async pre-prep bit-for-bit.
    let world = make_dp_ep_world();
    let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = false;
    let (mut conn, _client) = pair();
    let lane0 = prepare_batch_lane(
        &mut serving,
        &mut conn,
        "X-Ember-Request-Stamp: 9.1\r\n",
        &body0,
        PATH,
    )
    .expect("inline turn 0");
    assert!(lane0.req.get("messages").is_none());
    assert!(serving.raw_body_cache.stats().0 >= 1);
    let lane1_inline = prepare_batch_lane(
        &mut serving,
        &mut conn,
        "X-Ember-Request-Stamp: 9.2\r\n",
        &body1,
        PATH,
    )
    .expect("inline turn 1");
    assert_eq!(lane1_inline.req.as_ref(), &controls1);

    // 2. keep_batch_payload = true: inline DP-EP fallback retains full `"messages"`.
    let mut world_keep = make_dp_ep_world();
    Arc::get_mut(&mut world_keep).unwrap().keep_batch_payload = true;
    let (mut serving_keep, _) = exact_continue_ladder::boot_for(true, true, true);
    serving_keep.world = true;
    serving_keep.test_world = Some(Arc::clone(&world_keep));
    serving_keep.prompt_tokens = world_keep.prompt_tokens();
    serving_keep.dp_ep_pre_prep_active = false;
    let lane1_keep = prepare_batch_lane(
        &mut serving_keep,
        &mut conn,
        "X-Ember-Request-Stamp: 9.3\r\n",
        &body1,
        PATH,
    )
    .expect("keep_payload turn 1");
    assert_eq!(lane1_keep.req.as_ref(), &turns[1]);
    assert_eq!(lane1_keep.input.ids, lane1_inline.input.ids);
    assert_eq!(
        lane1_keep.input.session_boundary,
        lane1_inline.input.session_boundary
    );
}

/// CPU-only release A/B receipt comparing DP-EP GPU-rank-thread admission cost
/// (`prepare_batch_lane`) with inline prep vs off-rank background preparation
/// on recorded DeepSeek V4.1 agent turns (zero device involvement).
#[test]
#[ignore = "release CPU A/B receipt for DP-EP off-rank request preparation"]
fn dp_ep_async_prep_cpu_receipt() {
    const PATH: &str = "/v1/chat/completions";
    let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
    serving.world = true;
    let (mut conn, _client) = pair();

    for (trace, turn) in [("real-01", 1), ("real-34", 3), ("real-06-k", 12)] {
        let turns = agent_conformance::trace_bodies(trace);
        let prev = serde_json::to_vec(&turns[turn - 1]).expect("prev");
        let next = serde_json::to_vec(&turns[turn]).expect("next");

        let mut baseline_us = Vec::new();
        let mut async_consume_us = Vec::new();
        let mut baseline_digest = None;
        let mut async_digest = None;
        let mut base_allocs = (0u64, 0u64);
        let mut async_allocs = (0u64, 0u64);

        for pass in 0..8 {
            // Baseline: inline DP-EP prepare_batch_lane (no background pre-prep).
            let world = make_dp_ep_world();
            serving.test_world = Some(Arc::clone(&world));
            serving.prompt_tokens = world.prompt_tokens();
            serving.dp_ep_pre_prep_active = false;
            let seed_hdr = format!("X-Ember-Request-Stamp: 1.{:x}\r\n", pass * 4);
            let _ = prepare_batch_lane(&mut serving, &mut conn, &seed_hdr, &prev, PATH)
                .expect("seed baseline");
            let next_hdr = format!("X-Ember-Request-Stamp: 1.{:x}\r\n", pass * 4 + 1);
            let lane = if pass == 0 {
                let (counts, lane) = alloc_probe::count_allocations(|| {
                    prepare_batch_lane(&mut serving, &mut conn, &next_hdr, &next, PATH)
                        .expect("baseline lane")
                });
                base_allocs = (counts.allocations, counts.bytes);
                lane
            } else {
                let t0 = Instant::now();
                let lane = prepare_batch_lane(&mut serving, &mut conn, &next_hdr, &next, PATH)
                    .expect("baseline lane");
                baseline_us.push(t0.elapsed().as_micros());
                lane
            };
            if pass == 0 {
                let mut h = Sha256::new();
                h.update(lane.input.session_boundary.to_le_bytes());
                for id in lane.input.ids.iter() {
                    h.update(id.to_le_bytes());
                }
                baseline_digest = Some(hex::encode(h.finalize()));
            }

            // Off-rank DP-EP pre-prep: worker prepares during GPU step shadow,
            // rank thread consumes zero-copy via `prepare_batch_lane`.
            let world = make_dp_ep_world();
            serving.test_world = Some(Arc::clone(&world));
            serving.prompt_tokens = world.prompt_tokens();
            serving.dp_ep_pre_prep_active = true;
            let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
            pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &prev, &seed_hdr);
            let _ = prepare_batch_lane(&mut serving, &mut conn, &seed_hdr, &prev, PATH)
                .expect("seed async");
            pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &next, &next_hdr);
            let lane = if pass == 0 {
                let (counts, lane) = alloc_probe::count_allocations(|| {
                    prepare_batch_lane(&mut serving, &mut conn, &next_hdr, &next, PATH)
                        .expect("async hit lane")
                });
                async_allocs = (counts.allocations, counts.bytes);
                lane
            } else {
                let t0 = Instant::now();
                let lane = prepare_batch_lane(&mut serving, &mut conn, &next_hdr, &next, PATH)
                    .expect("async hit lane");
                async_consume_us.push(t0.elapsed().as_micros());
                lane
            };
            assert_eq!(world.batch_prep().dp_ep_hits(), 2);
            if pass == 0 {
                let mut h = Sha256::new();
                h.update(lane.input.session_boundary.to_le_bytes());
                for id in lane.input.ids.iter() {
                    h.update(id.to_le_bytes());
                }
                async_digest = Some(hex::encode(h.finalize()));
            }
        }
        assert_eq!(baseline_digest, async_digest, "digest mismatch on {trace}");
        baseline_us.sort_unstable();
        async_consume_us.sort_unstable();
        println!(
            "dp_ep_async_prep_receipt {trace} turn={turn} body_bytes={} \
             baseline_median_us={} async_rank_median_us={} \
             baseline_allocs={} baseline_bytes={} async_allocs={} async_bytes={} \
             digest={}",
            next.len(),
            baseline_us[baseline_us.len() / 2],
            async_consume_us[async_consume_us.len() / 2],
            base_allocs.0,
            base_allocs.1,
            async_allocs.0,
            async_allocs.1,
            baseline_digest.unwrap(),
        );
    }

    // 32-turn DP-EP burst (half of C256 per rank): baseline serial inline vs
    // 2 background workers per rank feeding `prepare_batch_lane`.
    let sessions: Vec<_> = (1..=64)
        .filter_map(|n| {
            let mut turns = agent_conformance::trace_bodies(&format!("real-{n:02}")).into_iter();
            serde_json::to_vec(&turns.next()?).ok()
        })
        .take(32)
        .collect();
    assert_eq!(sessions.len(), 32);

    let mut burst_base_us = Vec::new();
    let mut burst_async_rank_us = Vec::new();
    let mut burst_base_digest = None;
    let mut burst_async_digest = None;
    for pass in 0..6 {
        let world = make_dp_ep_world();
        serving.test_world = Some(Arc::clone(&world));
        serving.prompt_tokens = world.prompt_tokens();
        serving.dp_ep_pre_prep_active = false;
        let t0 = Instant::now();
        let mut h = Sha256::new();
        for (i, body) in sessions.iter().enumerate() {
            let hdr = format!("X-Ember-Request-Stamp: 5.{:x}\r\n", pass * 64 + i);
            let lane =
                prepare_batch_lane(&mut serving, &mut conn, &hdr, body, PATH).expect("base burst");
            h.update(lane.input.session_boundary.to_le_bytes());
            for id in lane.input.ids.iter() {
                h.update(id.to_le_bytes());
            }
        }
        let elapsed = t0.elapsed().as_micros();
        if pass == 0 {
            burst_base_digest = Some(hex::encode(h.finalize()));
        } else {
            burst_base_us.push(elapsed);
        }

        let world = make_dp_ep_world();
        serving.test_world = Some(Arc::clone(&world));
        serving.prompt_tokens = world.prompt_tokens();
        serving.dp_ep_pre_prep_active = true;
        let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
        let pool = DpEpPrePrepHandle::spawn_with_workers(env, Arc::clone(&world), 64, 2);
        let t0 = Instant::now();
        for (i, body) in sessions.iter().enumerate() {
            let hdr = format!("X-Ember-Request-Stamp: 6.{:x}\r\n", pass * 64 + i);
            let task = pool.make_task("POST", PATH, body, &hdr).expect("task");
            pool.submit(task);
        }
        drop(pool);
        // Rank thread immediately begins consuming 0..32 concurrently with the
        // 2 background workers (3 cooperating threads on 1 rank, zero duplicate work).
        let mut h = Sha256::new();
        for (i, body) in sessions.iter().enumerate() {
            let hdr = format!("X-Ember-Request-Stamp: 6.{:x}\r\n", pass * 64 + i);
            let lane =
                prepare_batch_lane(&mut serving, &mut conn, &hdr, body, PATH).expect("async burst");
            h.update(lane.input.session_boundary.to_le_bytes());
            for id in lane.input.ids.iter() {
                h.update(id.to_le_bytes());
            }
        }
        let elapsed = t0.elapsed().as_micros();
        if pass == 0 {
            burst_async_digest = Some(hex::encode(h.finalize()));
        } else {
            burst_async_rank_us.push(elapsed);
        }
    }
    assert_eq!(burst_base_digest, burst_async_digest);
    burst_base_us.sort_unstable();
    burst_async_rank_us.sort_unstable();
    println!(
        "dp_ep_async_prep_burst32 baseline_serial_median_us={} \
         async_2workers_plus_rank_median_us={} digest={}",
        burst_base_us[burst_base_us.len() / 2],
        burst_async_rank_us[burst_async_rank_us.len() / 2],
        burst_base_digest.unwrap(),
    );
}

#[test]
fn dp_ep_cold_preamble_flight_coalesces_concurrent_shared_storm_and_matches_serial_bit_for_bit() {
    const PATH: &str = "/v1/chat/completions";
    let base_turn = agent_conformance::trace_bodies("real-01")[0].clone();
    // Build 16 distinct cold Turn-0 siblings sharing the exact real-01 system
    // preamble and tools, differing only in the final user turn.
    let siblings: Vec<Vec<u8>> = (0..16usize)
        .map(|i| {
            let mut body = base_turn.clone();
            let msgs = body
                .get_mut("messages")
                .and_then(|v| v.as_array_mut())
                .expect("messages array");
            if let Some(last) = msgs.last_mut().and_then(|v| v.as_object_mut()) {
                last.insert(
                    "content".to_string(),
                    serde_json::Value::String(format!("Cold storm sibling task #{i:02}")),
                );
            }
            serde_json::to_vec(&body).unwrap()
        })
        .collect();

    // Reference serial baseline (cold boot, inline prep).
    let (mut ref_serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let ref_world = make_dp_ep_world();
    ref_serving.world = true;
    ref_serving.test_world = Some(Arc::clone(&ref_world));
    ref_serving.prompt_tokens = ref_world.prompt_tokens();
    ref_serving.dp_ep_pre_prep_active = false;
    let (mut conn, _client) = pair();
    let expected_ids: Vec<Vec<u32>> = siblings
        .iter()
        .enumerate()
        .map(|(i, body)| {
            let hdr = format!("X-Ember-Request-Stamp: 7.{i:x}\r\n");
            let lane = prepare_batch_lane(&mut ref_serving, &mut conn, &hdr, body, PATH)
                .expect("serial sibling");
            lane.input.ids.as_ref().clone()
        })
        .collect();

    // Concurrent 4-worker cold arrival storm sharing one preamble: workers
    // coalesce behind one leader instead of stampeding full JSON + DSML + BPE.
    let (mut storm_serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let storm_world = make_dp_ep_world();
    storm_serving.world = true;
    storm_serving.test_world = Some(Arc::clone(&storm_world));
    storm_serving.prompt_tokens = storm_world.prompt_tokens();
    storm_serving.dp_ep_pre_prep_active = true;
    let env = Arc::new(storm_serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for worker in 0..4usize {
        let env = Arc::clone(&env);
        let world = Arc::clone(&storm_world);
        let barrier = Arc::clone(&barrier);
        let batch: Vec<(usize, Vec<u8>)> = siblings
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 4 == worker)
            .map(|(i, b)| (i, b.clone()))
            .collect();
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for (i, body) in batch {
                let hdr = format!("X-Ember-Request-Stamp: 8.{i:x}\r\n");
                pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &body, &hdr);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Every pre-prepared sibling must be published and bit-identical to serial.
    for (i, body) in siblings.iter().enumerate() {
        let hdr = format!("X-Ember-Request-Stamp: 8.{i:x}\r\n");
        let lane = prepare_batch_lane(&mut storm_serving, &mut conn, &hdr, body, PATH)
            .expect("coalesced sibling");
        assert_eq!(
            lane.input.ids.as_ref(),
            &expected_ids[i],
            "coalesced cold sibling {i} must match serial tokenization bit-for-bit"
        );
    }
    let stats = storm_serving.prompt_tokens.lock().unwrap().stats();
    assert!(
        stats.misses <= 2,
        "4-worker cold storm with single-flight coalescing must avoid 4x redundant full encodes (misses={})",
        stats.misses
    );
    assert!(
        stats.render_hits >= 14,
        "followers must reuse the leader's rendered shared system prefix (render_hits={})",
        stats.render_hits
    );
}

#[test]
#[ignore = "off-card CPU cold-storm & continuous-churn microbenchmark"]
fn bench_dp_ep_cold_storm_and_shared_system_churn_ab() {
    const PATH: &str = "/v1/chat/completions";
    let base_turn = agent_conformance::trace_bodies("real-01")[0].clone();
    let base_sys = base_turn["messages"][0]["content"]
        .as_str()
        .expect("system prompt string")
        .to_owned();

    // 1. Cold arrival storm: 64 siblings sharing the real-01 system prompt + tools
    //    prepared by 4 concurrent DP-EP background workers.
    let storm_n = 64usize;
    let siblings: Vec<Vec<u8>> = (0..storm_n)
        .map(|i| {
            let mut body = base_turn.clone();
            let msgs = body
                .get_mut("messages")
                .and_then(|v| v.as_array_mut())
                .expect("messages array");
            if let Some(last) = msgs.last_mut().and_then(|v| v.as_object_mut()) {
                last.insert(
                    "content".to_string(),
                    serde_json::Value::String(format!("Cold storm benchmark sibling #{i:03}")),
                );
            }
            serde_json::to_vec(&body).unwrap()
        })
        .collect();

    let mut storm_ms_runs = Vec::new();
    let mut last_misses = 0u64;
    let mut last_render_hits = 0u64;
    for pass in 0..5usize {
        let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
        let world = make_dp_ep_world();
        serving.world = true;
        serving.test_world = Some(Arc::clone(&world));
        serving.prompt_tokens = world.prompt_tokens();
        serving.dp_ep_pre_prep_active = true;
        let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let t0 = Instant::now();
        let mut handles = Vec::new();
        for worker in 0..4usize {
            let env = Arc::clone(&env);
            let world = Arc::clone(&world);
            let barrier = Arc::clone(&barrier);
            let batch: Vec<(usize, Vec<u8>)> = siblings
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 4 == worker)
                .map(|(i, b)| (i, b.clone()))
                .collect();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for (i, body) in batch {
                    let hdr = format!("X-Ember-Request-Stamp: 9.{:x}\r\n", pass * 128 + i);
                    pre_prepare_dp_ep_batch_lane(&env, &world, "POST", PATH, &body, &hdr);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stats = serving.prompt_tokens.lock().unwrap().stats();
        last_misses = stats.misses;
        last_render_hits = stats.render_hits;
        if pass > 0 {
            storm_ms_runs.push(elapsed_ms);
        }
    }
    storm_ms_runs.sort_by(f64::total_cmp);
    let storm_median_ms = storm_ms_runs[storm_ms_runs.len() / 2];
    println!(
        "EMBER_BENCH_COLD_STORM64 workers=4 median_wall_ms={storm_median_ms:.2} \
         us_per_req={:.1} prompt_cache_misses={last_misses} render_hits={last_render_hits}",
        (storm_median_ms * 1e3) / storm_n as f64,
    );

    // 2. Continuous cold-arrival churn (`--cold-churn-scope full` shape):
    //    Seed warm real-01 shared system preamble (1 reuse), flood 32 unique
    //    salted cold-churn Turn-0 prompts, then measure 32 returning warm Turn-0
    //    siblings hitting the zero-DOM `raw_body_cache` + `PromptTokenCache`.
    let make_body = |sys: &str, user: &str| {
        let mut body = base_turn.clone();
        let msgs = body["messages"].as_array_mut().unwrap();
        msgs[0]["content"] = serde_json::Value::String(sys.to_owned());
        if let Some(last) = msgs.last_mut().and_then(|v| v.as_object_mut()) {
            last.insert(
                "content".to_string(),
                serde_json::Value::String(user.to_owned()),
            );
        }
        serde_json::to_vec(&body).unwrap()
    };
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let world = make_dp_ep_world();
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    let (mut conn, _client) = pair();
    for i in 0..2usize {
        let body = make_body(&base_sys, &format!("Warm seed #{i}"));
        let hdr = format!("X-Ember-Request-Stamp: a.{i:x}\r\n");
        let _ = prepare_batch_lane(&mut serving, &mut conn, &hdr, &body, PATH).unwrap();
    }
    for i in 0..32usize {
        let cold_sys = format!("[cold-churn-full-{i:04}]\n{base_sys}");
        let body = make_body(&cold_sys, &format!("Cold churn arrival #{i}"));
        let hdr = format!("X-Ember-Request-Stamp: b.{i:x}\r\n");
        let _ = prepare_batch_lane(&mut serving, &mut conn, &hdr, &body, PATH).unwrap();
    }
    let stats_before = serving.prompt_tokens.lock().unwrap().stats();
    let mut raw_hits = 0usize;
    let t_warm = Instant::now();
    for i in 0..32usize {
        let body = make_body(&base_sys, &format!("Warm sibling after flood #{i}"));
        if matches!(
            super::super::raw_body_cache::admit_chat_raw_bytes_shared(
                &serving,
                &serving.tokenizer,
                "",
                &body,
                PATH,
                false,
            ),
            super::super::raw_body_cache::RawAdmitShared::Admitted { .. }
        ) {
            raw_hits += 1;
        }
    }
    let warm_us_per_req = (t_warm.elapsed().as_secs_f64() * 1e6) / 32.0;
    let stats_after = serving.prompt_tokens.lock().unwrap().stats();
    let warm_render_hits = stats_after.render_hits - stats_before.render_hits;
    let warm_misses = stats_after.misses - stats_before.misses;
    println!(
        "EMBER_BENCH_CHURN32 raw_shared_hits={raw_hits}/32 prompt_render_hits={warm_render_hits}/32 \
         prompt_misses={warm_misses} us_per_warm_req={warm_us_per_req:.1}"
    );
    assert_eq!(raw_hits, 32);
    assert_eq!(warm_misses, 0);
}

#[test]
fn cold_preamble_flight_distinguishes_leader_ready_from_timeout_and_cancel() {
    use super::super::dp_ep_prep::{ColdPreambleFlight, ColdPreambleRole};

    let flight = ColdPreambleFlight::default();
    let dead = AtomicBool::new(false);
    let key = (777, 888);

    // 1. Leader completes before follower cap -> follower gets `FollowerReady`.
    //    Synchronize via the follower's post-registration `waiter.done` hook so
    //    `drop(leader)` can never race ahead of `enter_with_cap` under CPU load.
    let leader = match flight.enter_with_cap(key, &dead, Duration::from_millis(500)) {
        ColdPreambleRole::Leader(l) => l,
        _ => panic!("first caller must become leader"),
    };
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let ready_role = std::thread::scope(|s| {
        let h = s.spawn(|| {
            matches!(
                flight.enter_with_cap_with_hook(key, &dead, Duration::from_secs(15), || {
                    let _ = waiting_tx.send(());
                }),
                ColdPreambleRole::FollowerReady
            )
        });
        waiting_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("follower must register on in-flight leader before release");
        drop(leader);
        h.join().unwrap()
    });
    assert!(
        ready_role,
        "follower must receive FollowerReady when leader finishes"
    );

    // 2. Leader does not finish before cap -> follower gets `FollowerTimedOut`.
    let leader2 = match flight.enter_with_cap(key, &dead, Duration::from_millis(500)) {
        ColdPreambleRole::Leader(l) => l,
        _ => panic!("next caller after drop must become leader"),
    };
    let timed_out = matches!(
        flight.enter_with_cap(key, &dead, Duration::from_millis(15)),
        ColdPreambleRole::FollowerTimedOut
    );
    assert!(
        timed_out,
        "follower hitting wait cap must receive FollowerTimedOut without retrying raw cache"
    );

    // 3. Context cancellation wakes follower with `FollowerTimedOut`.
    dead.store(true, std::sync::atomic::Ordering::Release);
    let canceled = matches!(
        flight.enter_with_cap(key, &dead, Duration::from_millis(500)),
        ColdPreambleRole::FollowerTimedOut
    );
    assert!(
        canceled,
        "context_dead must end follower wait with FollowerTimedOut immediately"
    );
    drop(leader2);
}

#[test]
fn dp_ep_prep_follower_timeout_skips_second_raw_admit_and_completes_fallback() {
    use super::super::dp_ep_prep::{
        pre_prepare_dp_ep_batch_lane_with_flight, reset_test_admit_chat_raw_calls,
        test_admit_chat_raw_calls, ColdPreambleFlight, ColdPreambleRole,
    };

    const PATH: &str = "/v1/chat/completions";
    let body = serde_json::to_vec(&agent_conformance::trace_bodies("real-01")[0])
        .expect("trace chat body");
    let preamble_key = super::super::raw_body_cache::cold_chat_preamble_key(&body)
        .expect("real-01 prompt must produce a >=512 B cold preamble key");

    let make_fresh = || {
        let world = make_dp_ep_world();
        let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
        serving.world = true;
        serving.test_world = Some(Arc::clone(&world));
        serving.prompt_tokens = world.prompt_tokens();
        serving.dp_ep_pre_prep_active = true;
        let dead = Arc::new(AtomicBool::new(false));
        let env = serving.batch_prep_env(Arc::clone(&dead));
        (world, serving, dead, env)
    };

    // 1. FollowerTimedOut (live request): must NOT retry `admit_chat_raw_bytes_shared`
    //    (exactly 1 call from the initial fast-prep check), and must fall through to
    //    full parse/tokenize and publish the prepared lane into `world.batch_prep()`.
    {
        let (world, mut serving, dead, env) = make_fresh();
        let flight = ColdPreambleFlight::default();
        let leader = match flight.enter_with_cap_with_hook(
            (env.prompt_cache_id, preamble_key),
            &dead,
            Duration::from_secs(5),
            || {},
        ) {
            ColdPreambleRole::Leader(l) => l,
            _ => panic!("must acquire leader guard"),
        };

        let hdr = "X-Ember-Request-Stamp: 7.f001\r\n";
        reset_test_admit_chat_raw_calls();
        pre_prepare_dp_ep_batch_lane_with_flight(
            &env,
            &world,
            "POST",
            PATH,
            &body,
            hdr,
            &flight,
            Duration::from_millis(15),
            || {},
        );
        assert_eq!(
            test_admit_chat_raw_calls(),
            1,
            "FollowerTimedOut must not issue a redundant second admit_chat_raw_bytes_shared scan"
        );
        drop(leader);

        let hits_before = world.batch_prep().dp_ep_hits();
        let (mut conn, _client) = pair();
        let lane = prepare_batch_lane(&mut serving, &mut conn, hdr, &body, PATH)
            .expect("fallback preparation after FollowerTimedOut must still publish");
        assert!(!lane.input.ids.is_empty());
        assert_eq!(world.batch_prep().dp_ep_hits(), hits_before + 1);
    }

    // 2. FollowerTimedOut via `context_dead` cancellation: exits immediately with
    //    exactly 1 `admit_chat_raw_bytes_shared` call and skips full fallback prep.
    {
        let (world, mut serving, dead, env) = make_fresh();
        let flight = ColdPreambleFlight::default();
        let leader = match flight.enter_with_cap_with_hook(
            (env.prompt_cache_id, preamble_key),
            &dead,
            Duration::from_secs(5),
            || {},
        ) {
            ColdPreambleRole::Leader(l) => l,
            _ => panic!("must acquire leader guard"),
        };

        let hdr = "X-Ember-Request-Stamp: 7.f002\r\n";
        let dead_for_hook = Arc::clone(&dead);
        reset_test_admit_chat_raw_calls();
        pre_prepare_dp_ep_batch_lane_with_flight(
            &env,
            &world,
            "POST",
            PATH,
            &body,
            hdr,
            &flight,
            Duration::from_secs(15),
            move || {
                dead_for_hook.store(true, Ordering::Release);
            },
        );
        assert_eq!(
            test_admit_chat_raw_calls(),
            1,
            "canceled FollowerTimedOut must not retry admit_chat_raw_bytes_shared"
        );
        drop(leader);

        // Local prepare_batch_lane must see 0 background-prep hits because the
        // canceled FollowerTimedOut returned early without publishing.
        let hits_before = world.batch_prep().dp_ep_hits();
        let (mut conn, _client) = pair();
        let lane = prepare_batch_lane(&mut serving, &mut conn, hdr, &body, PATH)
            .expect("local fallback succeeds when background prep returned early");
        assert!(!lane.input.ids.is_empty());
        assert_eq!(
            world.batch_prep().dp_ep_hits(),
            hits_before,
            "canceled FollowerTimedOut must return early without publishing to batch_prep"
        );
    }

    // 3. Control (`FollowerReady`): releasing the leader after registration wakes the
    //    follower into the `FollowerReady` arm, which DOES invoke `admit_chat_raw_bytes_shared`
    //    a second time (confirming the counter distinguishes `FollowerReady` vs `FollowerTimedOut`).
    {
        let (world, _serving, dead, env) = make_fresh();
        let flight = ColdPreambleFlight::default();
        let leader = match flight.enter_with_cap_with_hook(
            (env.prompt_cache_id, preamble_key),
            &dead,
            Duration::from_secs(5),
            || {},
        ) {
            ColdPreambleRole::Leader(l) => l,
            _ => panic!("must acquire leader guard"),
        };

        let hdr = "X-Ember-Request-Stamp: 7.f003\r\n";
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let calls = std::thread::scope(|s| {
            let h = s.spawn(|| {
                reset_test_admit_chat_raw_calls();
                pre_prepare_dp_ep_batch_lane_with_flight(
                    &env,
                    &world,
                    "POST",
                    PATH,
                    &body,
                    hdr,
                    &flight,
                    Duration::from_secs(15),
                    || {
                        let _ = waiting_tx.send(());
                    },
                );
                test_admit_chat_raw_calls()
            });
            waiting_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("follower must register on in-flight leader");
            drop(leader);
            h.join().unwrap()
        });
        assert_eq!(
            calls, 2,
            "FollowerReady must retry admit_chat_raw_bytes_shared once after leader finishes"
        );
    }
}

#[test]
fn dp_ep_front_claim_inflight_and_worker_precomputes_local_chain() {
    let world = make_dp_ep_world();
    let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    assert!(serving.session_cache);
    assert!(serving.prefix_boot.is_some());

    let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
    let pool = DpEpPrePrepHandle::spawn_with_workers(env, Arc::clone(&world), 16, 1);

    let body = serde_json::to_vec(&agent_conformance::trace_bodies("real-01")[0]).expect("body");
    let hdr_cancel = "X-Ember-Request-Stamp: 8.c001\r\n";
    let hdr_live = "X-Ember-Request-Stamp: 8.c002\r\n";
    let path = "/v1/chat/completions";

    // 1. `claim_inflight` reserves `Entry::InFlight` BEFORE `submit`, and
    //    `cancel` removes it cleanly without leaving a tombstone.
    let mut task_cancel = pool
        .make_task("POST", path, &body, hdr_cancel)
        .expect("task_cancel");
    let key_cancel = (
        RequestStamp::from_headers(hdr_cancel)
            .witness_key()
            .unwrap(),
        path.to_string(),
    );
    pool.claim_inflight(&mut task_cancel);
    assert!(matches!(
        world
            .batch_prep()
            .try_consume_prepared(key_cancel.clone(), true),
        crate::rank_group::TryConsumePrepared::InFlight
    ));
    task_cancel.cancel();

    // 2. Claiming before submit guarantees `Entry::InFlight` is visible before
    //    the worker wakes, and the worker attaches `precomputed_local_chain`.
    let mut task_live = pool
        .make_task("POST", path, &body, hdr_live)
        .expect("task_live");
    let key_live = (
        RequestStamp::from_headers(hdr_live).witness_key().unwrap(),
        path.to_string(),
    );
    pool.claim_inflight(&mut task_live);
    assert!(matches!(
        world.batch_prep().try_consume_prepared(key_live, true),
        crate::rank_group::TryConsumePrepared::InFlight
    ));
    pool.submit(task_live);

    let (mut conn, _client) = pair();
    let lane = prepare_batch_lane(&mut serving, &mut conn, hdr_live, &body, path)
        .expect("worker must publish prepared lane");
    let chain = lane
        .precomputed_local_chain
        .as_ref()
        .expect("background worker must attach precomputed_local_chain when session_cache is on");
    let page_tokens = serving.page_tokens.max(1);
    let boot = serving.prefix_boot.as_ref().expect("boot");
    let render = prefix_render(lane.input.reasoning_expected, &serving.render);
    let expected_domain = boot
        .key_with_salt(Vec::new(), render, lane.input.cache_salt)
        .domain_digest();
    assert_eq!(chain.block_tokens(), page_tokens);
    assert_eq!(chain.domain(), expected_domain);
    assert_eq!(chain.tokens(), lane.input.ids.len());
}

#[test]
fn dp_ep_pre_prep_refuses_inverted_exact_schema_bounds_across_surfaces() {
    let world = make_dp_ep_world();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    serving.dp_ep_pre_prep_active = true;
    let words = serving.tokenizer.id_bound().div_ceil(32);
    let eng = ember_core::grammar::GrammarEngine::from_tokenizer(&serving.tokenizer, &[1], words)
        .expect("dsv41 grammar engine");
    let mut masks = crate::serve::mtp::packed_mask::PackedMasks::new(
        crate::packed_mask_contract::Layout {
            drafts_va: 0x1000_0000,
            mask_va: 0x2000_0000,
            batch: 4,
            depth: 1,
            width: 2,
            words,
        },
        Arc::clone(&serving.tokenizer),
    )
    .expect("packed masks");
    masks.attach_grammar_engine(eng);
    serving.packed_masks = Some(masks);
    serving.mtp_catalog = Some(crate::serve::tests::mtp_seam_catalog());
    serving.mtp = true;
    serving.contract = true;

    // Seed a continuation so we also cover continuation-delta chat schema bounds.
    let scope = crate::serve::files::scope("");
    let created = serving
        .continuations
        .create_or_append(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "prior turn"}]
            }),
            None,
            &scope,
            "",
            0,
            |_, _, _, _, _| crate::serve::continuations::PinBasis {
                token_count: 0,
                pin_keys: Vec::new(),
            },
        )
        .expect("create continuation");
    let cont_id = created["id"].as_str().expect("continuation id").to_string();

    let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));

    let bad_messages_body = br#"{"model":"deepseek-v4.1","max_tokens":32,"messages":[{"role":"user","content":"return json"}],"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}}}"#;
    let bad_responses_tools_body = br#"{"model":"deepseek-v4.1","max_output_tokens":32,"input":"call calc","tools":[{"type":"function","name":"calc","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}]}"#;
    let bad_cont_rf_body = format!(
        "{{\"model\":\"deepseek-v4.1\",\"continuation_id\":\"{cont_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"delta json\"}}],\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"s\",\"schema\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"number\",\"minimum\":1000000000000000000001,\"maximum\":1000000000000000000000}}}}}}}}}},\"max_tokens\":32}}"
    );
    let bad_cont_tools_body = format!(
        "{{\"model\":\"deepseek-v4.1\",\"continuation_id\":\"{cont_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"delta\"}}],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"calc\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"number\",\"minimum\":1000000000000000000001,\"maximum\":1000000000000000000000}}}}}}}}}}],\"max_tokens\":32}}"
    );

    let cases: [(&str, &str, &[u8]); 4] = [
        (
            "/v1/messages",
            "X-Ember-Request-Stamp: 9.b001\r\nanthropic-version: 2023-06-01\r\n",
            bad_messages_body.as_slice(),
        ),
        (
            "/v1/responses",
            "X-Ember-Request-Stamp: 9.b002\r\n",
            bad_responses_tools_body.as_slice(),
        ),
        (
            "/v1/chat/completions",
            "X-Ember-Request-Stamp: 9.b003\r\n",
            bad_cont_rf_body.as_bytes(),
        ),
        (
            "/v1/chat/completions",
            "X-Ember-Request-Stamp: 9.b004\r\n",
            bad_cont_tools_body.as_bytes(),
        ),
    ];

    for (path, hdr, body) in cases {
        pre_prepare_dp_ep_batch_lane(&env, &world, "POST", path, body, hdr);
        let key = (
            RequestStamp::from_headers(hdr).witness_key().unwrap(),
            path.to_string(),
        );
        assert!(
            !matches!(
                world.batch_prep().try_consume_prepared(key, false),
                crate::rank_group::TryConsumePrepared::Ready(_)
            ),
            "{path}: DP-EP pre-prep must not publish a request with inverted exact schema bounds"
        );

        let (mut conn, mut client) = pair();
        assert!(
            prepare_batch_lane(&mut serving, &mut conn, hdr, body, path).is_none(),
            "{path}: prepare_batch_lane must refuse inverted exact schema bounds"
        );
        drop(conn);
        let reply = drain_socket(&mut client);
        assert!(
            reply.contains("400 Bad Request") && reply.contains("#/properties/x/minimum"),
            "{path}: expected 400 preserving JSON pointer detail, got: {reply}"
        );
        if path != "/v1/messages" {
            assert!(
                reply.contains("unsupported_schema"),
                "{path}: expected unsupported_schema code, got: {reply}"
            );
        }
    }

    assert_eq!(
        serving.raw_body_cache.protocol_stats(),
        (0, 0, 0),
        "DP-EP pre-prep must not cache rejected Messages or Responses bodies"
    );
}
