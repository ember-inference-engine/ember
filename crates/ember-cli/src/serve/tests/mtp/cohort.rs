//! Dense/cohort pricing, demoted sidecars and state blocks, moved out of mtp.rs.
use super::*;

/// B2 of the #442 review: the continuous-admission joiner must be priced
/// at `lives.len() + 1`, not `lives.len().max(1) + 1`. A joiner that finds
/// the wave drained is one lane, so the plan-installed leader tables (a
/// measured dense window plus the official prior) may put it on the
/// speculative ladder; the `.max(1)` form priced it at cohort two and
/// forced `MultiLane`/dense before any table was read. The world here has
/// drained (a join announced while the rank was live, then withdrawn), and
/// the real boundary admits the announced lane.
#[test]
fn a_lone_joiner_in_a_drained_world_is_priced_at_cohort_one() {
    use std::sync::Arc;

    use crate::launch_plan::StepPlan;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    // The previous step's plan installed the leader's measured tables; its
    // `planned_prefill_slots` is empty, so the joiner derives its arm here.
    serving.current_plan = Some(Arc::new(StepPlan {
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        step: 4,
        costs: Some(Arc::new(serving.mtp_costs.clone())),
        acceptance: Some(serving.mtp_acceptance),
        ..StepPlan::default()
    }));
    let world = Arc::new(crate::continuous::WorldAdmission::with_timeout(
        1,
        std::time::Duration::from_secs(10),
    ));
    world
        .announce_initial(1, 1, &[false])
        .expect("initial wave announced");
    world.enter_wave(0, 1).expect("the rank enters");
    world.set_live(0, 1);
    // The front forms the join while every rank advertises a live lane;
    // the lane then finishes before this boundary, leaving the world
    // drained with one announced joiner.
    assert!(
        world.announce_join(2, 1, &[false]),
        "a one-lane join is announced while the rank is live"
    );
    world.set_live(0, 0);
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8
    }))
    .expect("request body");
    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body,
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    }]);
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut 0u64,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("one boundary with one joining lane");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1, "the lone joiner is admitted");
    assert_eq!(
        serving.join_cohorts,
        vec![1],
        "an empty wave prices the lone joiner at cohort one"
    );
    // The consequence the pre-fix cohort 2 could not have: at cohort one
    // the plan-installed tables (a measured dense window plus the official
    // prior) choose the speculative prefill; at cohort two `arm()` returns
    // `MultiLane` before reading a table.
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative),
        "the lone joiner may prefill through the MTP ladder"
    );
    assert_eq!(
        serving.mtp_speculation_arm(2, 1),
        (SpecArm::Dense, ArmReason::MultiLane),
        "a two-lane cohort is dense before any table is read"
    );
}

/// Review 351 blockers 1 and 3: one boundary that admits two joiners must
/// reserve the first lane's physical slot, page window, snapshot row and
/// state row before the second lane picks its own. The real
/// `continuous_boundary` runs the real admission and stage path; only the
/// package prefill is skipped, because this is a CPU replay with no
/// device.
///
/// The decode readback then receives the fail-closed `-1` publication for
/// one lane. That lane is failed with `sampling_no_publication` and the
/// typed SSE frame behind its committed header, while its sibling commits
/// the next token and finishes normally. The pre-fix readback returned
/// `Err` here and `decode_or_abandon` closed both lanes and the world.
#[test]
fn a_no_token_step_fails_only_its_lane_and_the_cohort_continues() {
    use std::collections::BTreeSet;

    let world = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        1,
        std::time::Duration::from_secs(10),
    ));
    world
        .announce_initial(1, 1, &[false])
        .expect("initial wave announced");
    world
        .enter_wave(0, 1)
        .expect("rank enters the initial wave");
    world.set_live(0, 1);
    assert!(
        world.announce_join(2, 2, &[false, false]),
        "a two-lane join is announced while the rank runs"
    );

    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    // The package fact that turns a missing publication into the
    // fail-closed error instead of a grammar completion.
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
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

    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let (lane0_server, lane0_client) = pair();
    let (lane1_server, lane1_client) = pair();
    let (held_server, _held_client) = pair();
    let join_job = |server: NetConn, lane: usize| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.clone(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane,
            lanes: 2,
        }),
        wave_checked: true,
        permit: None,
    };
    let mut held = std::collections::VecDeque::from([
        join_job(lane0_server, 0),
        join_job(lane1_server, 1),
        Job {
            stream: held_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                body,
                String::new(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        },
    ]);
    let mut lives: Vec<Live> = Vec::new();
    let mut joining: Vec<Live> = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            &mut held,
            &mut lives,
            &mut joining,
            &mut deferred,
            &ctx,
            &mut 0u64,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("one boundary with two joiners");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(
        admitted_here, 2,
        "both joiners are admitted in one decision"
    );
    assert!(
        joining.is_empty(),
        "the CPU replay prefill leaves no ladder"
    );
    assert_eq!(lives.len(), 2, "both admitted lanes stay live");

    let slots: BTreeSet<i64> = lives.iter().map(|lane| lane.slot).collect();
    assert_eq!(slots.len(), 2, "physical slots are distinct: {slots:?}");
    let states: BTreeSet<i64> = lives.iter().map(|lane| lane.state_slot).collect();
    assert_eq!(states.len(), 2, "state rows are distinct: {states:?}");
    assert!(
        lives.iter().all(|lane| lane.state_slot == 1 + lane.slot),
        "a state row follows its lane's physical slot: {:?}",
        lives
            .iter()
            .map(|lane| (lane.slot, lane.state_slot))
            .collect::<Vec<_>>()
    );
    let snapshots: BTreeSet<i64> = lives.iter().map(|lane| lane.resume.snapshot_slot).collect();
    assert_eq!(
        snapshots.len(),
        2,
        "snapshot rows are distinct: {snapshots:?}"
    );
    let mut windows: Vec<(i64, i64)> = lives
        .iter()
        .map(|lane| {
            (
                lane.resume.page_base,
                lane.resume.page_base + lane.pages.len() as i64,
            )
        })
        .collect();
    windows.sort_unstable();
    assert!(
        windows[0].1 <= windows[1].0,
        "page windows do not overlap: {windows:?}"
    );
    assert_eq!(
        serving.reserved_snapshots, snapshots,
        "each lane holds its own snapshot reservation"
    );

    // The real publication seam: one lane publishes the sampler's `-1`
    // sentinel with no grammar to complete it. The lane is failed on its
    // own socket; its sibling's publication still commits and the cohort
    // keeps decoding. Before this, the same readback returned `Err` and the
    // whole wave was abandoned.
    let mut finish_error = None;
    let done = serving
        .commit_dense_publications(&mut lives, &[7, -1], &[false, false], None, &[true, true])
        .expect("a missing publication fails only its lane");
    assert_eq!(done.len(), 1, "only the no-publication lane finished");
    assert_eq!(
        lives.len(),
        1,
        "the sibling lane is still live and decodable"
    );
    let failed = done.into_iter().next().expect("the failed lane");
    let failure = failed
        .failure
        .as_ref()
        .expect("the no-publication lane carries a typed failure");
    assert!(
        failure
            .to_string()
            .contains("decode step published no token"),
        "{failure:#}"
    );
    assert!(
        failure.downcast_ref::<SamplingNoPublication>().is_some(),
        "the failure is typed so the client frame names it: {failure:#}"
    );
    assert!(
        serving.finish_lane(failed, &mut finish_error).is_none(),
        "no pending world fact"
    );
    // `first_error` makes the batch return `BatchFailure::Lane`: the
    // request-level cause is propagated, but the wave is not abandoned.
    assert!(
        finish_error
            .as_ref()
            .is_some_and(|error| error.downcast_ref::<SamplingNoPublication>().is_some()),
        "the lane's typed error is the batch's lane error"
    );

    // The sibling continues: its next step publishes normally, and the
    // lane is still live.
    let buffer = lives.as_ptr();
    let done = serving
        .commit_dense_publications(&mut lives, &[8], &[false], None, &[true])
        .expect("the sibling still decodes");
    assert!(done.is_empty(), "the sibling is not finished");
    assert_eq!(lives.as_ptr(), buffer, "no survivor buffer replacement");
    assert_eq!(lives[0].pending, 8, "the sibling's own token is its input");
    assert_eq!(lives[0].out.last().copied(), Some(8));
    let mut survivor = lives.pop().expect("the sibling");
    survivor.done = true;
    assert!(
        serving.finish_lane(survivor, &mut finish_error).is_none(),
        "no pending world fact"
    );
    assert!(
        finish_error.is_some(),
        "the earlier lane failure remains the one lane-level cause"
    );

    assert!(
        serving.reserved_snapshots.is_empty(),
        "both finished lanes release their snapshot rows"
    );
    let reply = read_reply(lane1_client);
    // A lane that never published a byte still has a status line, so the
    // failure is a typed 500. A lane whose first delta went out keeps its
    // committed 200 and gets the typed terminal frame behind it.
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (head, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let payload: serde_json::Value = if head.starts_with("HTTP/1.1 200") {
        let frame = body
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("a typed terminal frame");
        serde_json::from_str(frame).expect("JSON error frame")
    } else {
        assert!(head.starts_with("HTTP/1.1 500"), "{reply:?}");
        serde_json::from_str(body).expect("JSON error body")
    };
    assert_eq!(
        payload["error"]["code"], "sampling_no_publication",
        "the empty-200 path names the cause: {payload}"
    );
    assert!(
        payload["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("published no token")),
        "{payload}"
    );

    let reply = read_reply(lane0_client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK"),
        "the sibling's stream completed: {reply:?}"
    );
    assert!(
        reply.contains("[DONE]"),
        "the surviving lane keeps its success tail: {reply:?}"
    );
}

/// Review 351 blocker 2: a streaming joiner whose prefill fails after
/// `begin_sse` buffered the header must publish a typed terminal frame
/// behind that header, not an empty `200` stream. The deferred connection
/// is released exactly as the continuous boundary's refusal path does.
#[test]
fn a_deferred_stream_failure_writes_the_typed_frame_behind_the_sse_header() {
    let (conn, client) = pair();
    let mut conn = NetConn::new_deferred(conn.stream);
    conn.begin_sse().expect("buffer the SSE header");
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    note_streaming_lane_failure(
        &mut conn,
        &mut metrics,
        &anyhow::anyhow!("prefill launch prefill128 failed"),
        &mut context_dead,
    );
    conn.release_deferred();
    drop(conn);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a started stream never gets a second status line: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frame = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a typed terminal frame");
    let payload: serde_json::Value = serde_json::from_str(frame).expect("JSON error frame");
    assert_eq!(payload["error"]["code"], "internal_error");
    assert_eq!(payload["error"]["type"], "server_error");
    assert_eq!(metrics.errors, 1, "the failure is counted once");
}

/// A replacement takes the lowest freed physical slot and a fresh request
/// starts at that slot's page stride, not at slot 0's. Survivors keeping
/// their slots is pinned separately by
/// `hole_wave_fallback_reads_compact_pending_row`.
#[test]
fn a_replacement_lane_uses_the_freed_slots_page_stride() {
    let used: Vec<bool> = (0..3).map(|slot| slot != 1).collect();
    let slot = free_lane_slot(&used).expect("slot 1 is free between live slots 0 and 2");
    assert_eq!(slot, 1, "the hole is taken, not appended");
    assert_eq!(
        free_lane_slot(&[true, true, true]),
        None,
        "a full slot table admits no replacement"
    );
    let stride = pages_per_request_for(16_384, 4, Some(8_208));
    assert_eq!(stride, 2_052, "the declared span is capped by the backing");
    assert_eq!(
        slot as i64 * stride,
        2_052,
        "a fresh lane's page base is its own stride, disjoint from its siblings"
    );
}

#[test]
fn spec_batch_width_lifts_a_narrow_dense_decode_cap() {
    // gb202 declares a 16-row speculative batch even if its dense decode
    // walk were narrower. The MTP lanes never launch the dense graph, so
    // the dense width must not cap the serving wave.
    assert_eq!(
        batch_cap_with_spec(16, Some(1), Some(16), 8),
        8,
        "the operator's request stays the cap"
    );
    assert_eq!(batch_cap_with_spec(16, Some(1), Some(16), 32), 16);
    assert_eq!(
        batch_cap_with_spec(4, Some(16), Some(16), 32),
        4,
        "the package's request slots still cap"
    );
    // No MTP catalog: exact old behavior.
    assert_eq!(batch_cap_with_spec(16, Some(4), None, 8), 4);
    assert_eq!(batch_cap_with_spec(16, None, None, 8), 8);
    assert_eq!(batch_cap_with_spec(16, Some(0), Some(1), 0), 1);
}

#[test]
fn mtp_boot_keeps_the_chat_shaped_routes_batchable() {
    assert!(batchable_chat_request(true, "POST", "/v1/chat/completions"));
    assert!(
        batchable_chat_request(true, "POST", "/v1/chat/completions?trace=1"),
        "a query string is the same chat endpoint"
    );
    assert!(
        !batchable_chat_request(true, "GET", "/v1/chat/completions"),
        "a read never joins a decode wave"
    );
    // The Anthropic and Responses surfaces normalize into the same internal
    // chat request, so they share the wave, the ladder and the cache.
    assert!(batchable_chat_request(true, "POST", "/v1/messages"));
    assert!(batchable_chat_request(true, "POST", "/v1/responses"));
    assert!(
        batchable_chat_request(true, "POST", "/v1/messages?beta=1"),
        "a query string is the same Messages endpoint"
    );
    // The DeepSeek alias is the same route under an extra prefix: it is a
    // lane too, or the surface chat-demo speaks would be the one uncached,
    // serialized spelling.
    assert!(batchable_chat_request(
        true,
        "POST",
        "/anthropic/v1/messages"
    ));
    // The single-path routes keep their own wire rules: a literal
    // completions prompt is not a rendered chat turn, and an Ollama reply is
    // NDJSON, not the wave's SSE shapes.
    for path in [
        "/v1/completions",
        "/api/chat",
        "/api/generate",
        "/v1/messages/count_tokens",
        "/anthropic/v1/messages/count_tokens",
    ] {
        assert!(
            !batchable_chat_request(true, "POST", path),
            "{path} is not a lane"
        );
    }
    assert!(!batchable_chat_request(
        false,
        "POST",
        "/v1/chat/completions"
    ));
    assert!(!batchable_chat_request(false, "POST", "/v1/messages"));
    assert_eq!(
        BatchShape::from_path("/v1/messages?x=1"),
        Some(BatchShape::Messages)
    );
    assert_eq!(
        BatchShape::from_path("/v1/responses"),
        Some(BatchShape::Responses)
    );
    assert_eq!(BatchShape::from_path("/v1/completions"), None);
}

/// The route's own handler owns the Anthropic version gate: a row whose
/// header it would refuse is not a lane, and a legal row is. Chat and
/// Responses rows carry no such gate, and the DeepSeek alias accepts an
/// absent header (its one relaxation) while still refusing a wrong one.
#[test]
fn the_version_gate_parks_a_messages_row_the_handler_would_refuse() {
    let ok = "X-Ember-Request-Stamp: 1.abcdef\r\nanthropic-version: 2023-06-01\r\n";
    let missing = "X-Ember-Request-Stamp: 1.abcdef\r\n";
    let wrong = "anthropic-version: 1999-01-01\r\n";
    let native = "/v1/messages";
    let alias = "/anthropic/v1/messages";
    assert!(!batch_lane_refusal(BatchShape::Messages, native, ok));
    assert!(!batch_lane_refusal(BatchShape::Messages, alias, ok));
    assert!(batch_lane_refusal(BatchShape::Messages, native, missing));
    assert!(
        !batch_lane_refusal(BatchShape::Messages, alias, missing),
        "the alias serves a request with no version header"
    );
    assert!(batch_lane_refusal(BatchShape::Messages, native, wrong));
    assert!(batch_lane_refusal(BatchShape::Messages, alias, wrong));
    assert!(!batch_lane_refusal(BatchShape::Chat, native, missing));
    assert!(!batch_lane_refusal(BatchShape::Responses, native, missing));
}

/// The spec arm is a per-step property, not a lane property: only a lone
/// sidecar lane runs it.
///
/// The recorded C16 shape (`david/ember#609` comment 27049, run 1's
/// measurement round): `decode16` launched with **15** lanes, slot 0 absent,
/// and 194 one-lane spec rounds ran inside the round, at 22.12 ms per
/// 15-lane dense step against 17.34 ms in the 16-lane round. The lane at
/// slot 0 was admitted alone at cohort one, took the arm, and every joiner
/// (priced at `lives.len() + 1`) ran dense. The step router and the dense
/// prefetch fact both read this predicate, so the two cannot disagree.
#[test]
fn only_a_lone_lane_runs_the_speculative_arm() {
    // The C1 shape: one lane, one sidecar, the arm the one-lane price held.
    let mut lone = vec![test_live(pair().0)];
    lone[0].mtp = Some(mtp_test_sidecar());
    assert!(wave_runs_spec(&lone), "a lane serving alone keeps its arm");

    // The recorded C16 shape: slot 0 carries the sidecar, slots 1..16 are
    // dense joiners. The wave runs dense. The predicate does not mutate:
    // the dense step drops the sidecar and rebases the committed position
    // (`demote_dense_wave`, pinned by the two tests below).
    let mut wave: Vec<Live> = (0..16)
        .map(|slot| {
            let mut lane = test_live(pair().0);
            lane.slot = slot as i64;
            lane
        })
        .collect();
    wave[0].mtp = Some(mtp_test_sidecar());
    wave[0].mtp_launches = 3;
    assert!(
        !wave_runs_spec(&wave),
        "one lane may not speculate while 15 others are dense"
    );

    // A dense-only wave never runs the arm, whatever its width.
    let dense: Vec<Live> = (0..8).map(|_| test_live(pair().0)).collect();
    assert!(!wave_runs_spec(&dense));
    assert!(!wave_runs_spec::<Live>(&[]));
}

/// A sidecar lane that meets a second lane resumes on the dense arm at the
/// absolute position its rounds committed.
///
/// The dense stager writes `consumed = ids.len() + steps + extra`, and a
/// speculative lane's `steps` counts **rounds**, not tokens
/// (`apply_mtp_outcome`). Demotion therefore rebases `steps` from the
/// sidecar's own `consumed`, drops the sidecar the dense commits never
/// advance, and keeps the lane dense for the rest of the request — no
/// re-promotion when the joiners finish.
///
/// Fails before the fix: the sidecar stayed on the lane, `steps` stayed at
/// its round count (1 for three committed tokens), and the lone lane took
/// the speculative arm back when the joiner left.
#[test]
fn a_demoted_sidecar_lane_resumes_at_its_committed_position_and_stays_dense() {
    let mut serving = replay_serving(false, &[], false);
    // The CPU replay has no device. Remove the decode graphs so the dense
    // entry refuses before a launch, after the arm decision this test
    // pins; production reaches the same demotion on the same path.
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    let (spec, _device, _plan) = mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12)]);
    let sidecar = spec.mtp.as_ref().expect("the fixture installs a sidecar");
    let committed = sidecar.lane.consumed;
    let text = sidecar.lane.text.clone();
    let pending = sidecar.lane.pending;
    assert_eq!(spec.steps, 1, "a speculative lane's steps count rounds");
    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![1].into();
    joiner.budget = 1;
    joiner.pending = 0;
    joiner.streaming = false;
    let mut wave = vec![spec, joiner];
    assert!(!wave_runs_spec(&wave), "the wave has a dense joiner");

    let refused = serving.decode_dense_wave(&mut wave, 0, true);
    assert!(
        refused.is_err(),
        "the replay has no decode graph to launch after the decision"
    );
    let lane = wave
        .iter()
        .find(|lane| lane.slot == 0)
        .expect("the lane survives the refused launch");
    assert!(
        lane.mtp.is_none(),
        "the sidecar is dropped, not left behind the dense steps"
    );
    assert_eq!(
        lane.ids.len() + lane.steps as usize,
        committed,
        "the dense stager's consumed is the sidecar's absolute position"
    );
    assert_eq!(
        lane.steps, 3,
        "steps is rebased from rounds to the committed tokens"
    );
    assert_eq!(lane.out, text, "the published prefix is unchanged");
    assert_eq!(
        lane.pending,
        pending.map(i64::from).unwrap_or(-1),
        "the dense step feeds the sidecar's pending token"
    );
    assert_eq!(
        lane.state_arm,
        StateArm::Speculative,
        "the cache row is still the speculative prefill's"
    );
    wave.retain(|lane| lane.slot == 0);
    assert!(
        !wave_runs_spec(&wave),
        "a demoted lane is never promoted again when its joiners finish"
    );
}

/// A demoted lane's whole answer equals a pure-dense run's over the same
/// tokens.
///
/// The lane is advanced through one speculative round, meets a dense
/// joiner, and runs the mixed wave's first dense step — the step whose
/// commits never advance the sidecar. The joiner then finishes. The step
/// router is `wave_runs_spec`, the production predicate, and each dense
/// step runs the production `commit_dense_publications`. A lane the old
/// per-step rule re-promoted would resume the stale sidecar here:
/// `apply_mtp_outcome` would replace the published text with the sidecar's
/// prefix, erasing the dense token, and the answer would diverge from the
/// dense control.
///
/// Fails before the fix: `wave_runs_spec` stays true after the joiner
/// leaves, three speculative rounds run, and the answer loses the mixed
/// step's token — so both the round count and the token stream differ from
/// the dense control.
#[test]
fn a_demoted_lane_serves_the_pure_dense_token_stream() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    let (spec, mut device, plan) = mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12)]);
    let sidecar = spec.mtp.as_ref().expect("the fixture installs a sidecar");
    let limits = sidecar.limits.clone();
    let committed = sidecar.lane.consumed;
    let text = sidecar.lane.text.clone();
    let pending = sidecar.lane.pending;
    // The pure-dense control: the same prompt and admission token, with
    // three dense steps that produced the speculative round's vector.
    let mut dense = test_live(pair().0);
    dense.ids = spec.ids.clone();
    dense.budget = spec.budget;
    dense.out = text;
    dense.pending = pending.map(i64::from).unwrap_or(-1);
    dense.steps = u32::try_from(committed - spec.ids.len()).expect("three committed tokens");
    dense.generated = committed - spec.ids.len() + 1;
    dense.streaming = false;
    let mut reference = vec![dense];

    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![1].into();
    joiner.budget = 1;
    joiner.pending = 0;
    joiner.streaming = false;
    let mut wave = vec![spec, joiner];
    let refused = serving.decode_dense_wave(&mut wave, 0, true);
    assert!(refused.is_err(), "the replay has no decode graph to launch");

    // The mixed wave's one dense step. On the old path the sidecar is not
    // advanced here; on the fix the lane was demoted before the step.
    let mixed = [20i64, 0];
    let done = serving
        .commit_dense_publications(&mut wave, &mixed, &[false, false], None, &[true, true])
        .expect("the mixed dense step commits");
    assert_eq!(done.len(), 1, "the joiner spends its one-token budget");
    assert_eq!(done[0].slot, 1);
    wave.retain(|lane| lane.slot == 0);
    let first = serving
        .commit_dense_publications(&mut reference, &[mixed[0]], &[false], None, &[true])
        .expect("the dense control's mixed step commits");
    assert!(first.is_empty());

    let tokens = [21i64, 22, 23];
    let tokenizer = wire_tokenizer();
    let mut metrics = Metrics::default();
    let mut spec_rounds = 0;
    for (step, token) in tokens.iter().enumerate() {
        if wave_runs_spec(&wave) {
            spec_rounds += 1;
            let graph = plan.named.graph;
            let record = device.round(&graph, &limits, &[], 0, *token as u32);
            let outcome = wave[0]
                .mtp
                .as_mut()
                .expect("a re-promoted lane still has its sidecar")
                .commit(&graph, graph.width, &record, *token)
                .expect("the stale lane resumes its round");
            apply_mtp_outcome(
                &mut wave[0],
                &outcome,
                &tokenizer,
                &mut metrics,
                step as i64 + 1,
                &plan.named.name,
            )
            .expect("the resumed round publishes");
        } else {
            let done = serving
                .commit_dense_publications(&mut wave, &[*token], &[false], None, &[true])
                .expect("the demoted lane's dense step commits");
            assert!(done.is_empty(), "the budget leaves the lane live");
        }
        let done = serving
            .commit_dense_publications(&mut reference, &[*token], &[false], None, &[true])
            .expect("the dense control commits");
        assert!(done.is_empty(), "the budget leaves the control live");
    }
    assert_eq!(
        wave[0].out, reference[0].out,
        "the whole answer is the pure-dense answer"
    );
    assert_eq!(
        spec_rounds, 0,
        "a demoted lane never returns to the speculative arm"
    );
    assert_eq!(wave[0].pending, reference[0].pending);
    assert_eq!(wave[0].steps, reference[0].steps);
    assert_eq!(wave[0].generated, reference[0].generated);
}

/// The recorded C16 wave plans its dense successor prefetch.
///
/// Fails before the fix: `DenseLookaheadFacts::mtp_lane` was true for *any*
/// sidecar lane, so the mixed wave refused the successor and fell back to
/// inline Engram gathers for the rest of the cell — the recorded round's
/// prefetch share fell from 482/517 to 294/516. The fix reads the step's arm
/// ([`wave_runs_spec`]), so a dense wave plans the successor even when a
/// sibling lane carries a sidecar.
#[test]
fn a_spec_lane_inside_a_sixteen_lane_wave_plans_the_dense_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..16i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1].into();
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    lanes[0].mtp = Some(mtp_test_sidecar());
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode16"),
        None,
        "the wave runs dense, so its successor is prefetchable"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode16"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(&*prefetch.graph, "decode16");
    assert_eq!(prefetch.slots, (0..16).collect::<Vec<_>>());
    assert_eq!(
        plan.arm,
        Some(crate::mtp_serve::SpecArm::Dense),
        "the wave's arm is dense, not the sidecar lane's"
    );
}

/// Dense state rows are numbered one-based: every wave keeps `1 + slot`
/// (the measured-correct path, #272). The signed package's prefill stage
/// does not accept state row 0, so there is no zero-based arm (docs/174).
/// A per-lane wave is one-based too: its `decode1` launch has compact row
/// 0, so a zero-based value would make the concat writer and the attention
/// reader disagree.
#[test]
fn dense_state_rows_are_one_based_on_every_wave() {
    let mut serving = replay_serving(false, &[1], false);
    serving.decode_wave = DecodeWave::Serial;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    serving.decode_wave = DecodeWave::Batched;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    // The per-lane arm keeps the producer contract `slot + 1`: a per-lane
    // `decode1` has no compact sibling row to absorb a zero-based value.
    serving.decode_wave = DecodeWave::PerLane;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    assert_eq!(serving.live_state_slot(31), 32);
}

/// Review 373 blocker 1: on an ABI-6 boot every lane is numbered
/// `1 + slot * execution_rows` — the speculative lane at slot 0 and the
/// dense joiner at slot 1 included. The joiner's init reset therefore lands
/// at row 9, outside the slot-0 speculative block (rows 1..=8); before the
/// fix it wrote row 2, inside that block.
#[test]
fn abi6_speculative_lane_and_dense_joiner_own_disjoint_state_blocks() {
    const EXECUTION_ROWS: i64 = 8;
    let mut serving = replay_serving(false, &[1], false);
    serving.mtp = true;
    serving.max_batch = 2;
    // Boot assigns this from the ABI-6 catalogue's `execution_rows`.
    serving.state_block_rows = EXECUTION_ROWS;

    let spec_row = serving.live_state_slot(0);
    let dense_row = serving.live_state_slot(1);
    assert_eq!(spec_row, 1, "slot 0's block starts at row 1");
    assert_eq!(
        dense_row, 9,
        "slot 1 is numbered 1 + slot * execution_rows, not 1 + slot"
    );
    let spec_block = spec_row..spec_row + EXECUTION_ROWS;
    let dense_block = dense_row..dense_row + EXECUTION_ROWS;
    assert!(
        spec_block.end <= dense_block.start,
        "slot 0's speculative block {spec_block:?} overlaps the dense joiner's \
             {dense_block:?}"
    );

    // One batch staging assignment numbers both lanes. A lane prefilled
    // speculatively still carries its sidecar at batch staging, the dense
    // joiner has none; both take the stride.
    let mut spec = test_live(pair().0);
    spec.slot = 0;
    spec.mtp = Some(mtp_test_sidecar());
    let mut dense = test_live(pair().0);
    dense.slot = 1;
    dense.resume.page_base = 1;
    let mut lanes = [spec, dense];
    serving
        .stage_batch(&mut lanes)
        .expect("the mixed cohort stages");
    assert_eq!(lanes[0].state_slot, spec_row);
    assert_eq!(lanes[1].state_slot, dense_row);

    // Init: the lane's own placement is the reset destination, and it is
    // not inside the live speculative block.
    assert_eq!(lanes[1].state_slot, dense_row);
    assert!(
        !spec_block.contains(&lanes[1].state_slot),
        "the dense init names row {} inside the speculative block {:?}",
        lanes[1].state_slot,
        spec_block
    );

    // Snapshot: the boot ring and the reserved rows start above both blocks,
    // exactly as the `--mtp` boot lays them out.
    let rows = cache_state_rows_for(true, 2, 256, 0, false, Some(EXECUTION_ROWS as u64))
        .expect("the ABI-6 geometry")
        .expect("a contract snapshot geometry");
    assert_eq!(rows.execution, 17, "two eight-row blocks end at row 16");
    let boot = boot_cache(false, 16, 16, 256, 2, Some(EXECUTION_ROWS as u64))
        .expect("the ABI-6 snapshot ring");
    assert_eq!(boot.slot_lo, 17);
    assert!(
        boot.slot_lo as i64 >= dense_block.end,
        "the snapshot ring starts inside a live block: {}",
        boot.slot_lo
    );
}

/// The init launch's state command is what its own contract declares.
///
/// The DSV41 mini's `init1` binds the four state-transfer rows, not
/// `request_state_rows`, and declares the hybrid live-row source
/// (`LIVE_STATE_ROW`). This drives the real `contract_stage::ladder`
/// against the payload-2 fixture and reads the staged words from the launch
/// frame. There is no post-staging state override: the contract is the
/// only writer of the command block
/// (`ignition/preparation/contract.py:50-57`,
/// `helios/src/model/packing.rs:770-783`).
#[test]
fn the_init_contract_is_the_only_state_command_writer() {
    use crate::contract_stage::{ladder, PackageContracts, Placement};
    use ember_core::stage::Sampling;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/abi5-payload2-state-rows.safetensors"
    );
    let path = std::path::Path::new(path);
    let package = ember_core::Package::open(path).expect("state-rows fixture opens");
    let meta = package.metadata().expect("state-rows fixture metadata");
    let dir = meta.directory().expect("state-rows fixture directory");
    let plan = ember_core::LoadPlan::build(&dir).expect("state-rows fixture plan");
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    let contracts = PackageContracts::load_signed(path, &meta).expect("contracts");

    // The adapter preserves the payload's real 2-D pool: a zero-offset
    // `continuations` reference still resolves to `Device{0}`, and its
    // capacity and shape are the package's own.
    let pool = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "state_pool")
        .expect("state_pool scheduler row");
    assert_eq!(pool.capacity, 135 * 512);
    assert_eq!(pool.shape, vec![135, 512]);
    assert_eq!(plan.state_pool_bytes, 135 * 512);
    assert_eq!(crate::session::state_pool_bytes(&plan), 135 * 512);

    let init = contracts
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "init1")
        .expect("init1 contract");
    assert!(
        !init
            .inputs
            .iter()
            .any(|input| input.name == "request_state_rows"),
        "the fixture pins the mini shape: init1 binds only the transfer rows"
    );

    let sampling = Sampling::default();
    let word = |frame: &ember_core::Frame, name: &str| -> i64 {
        frame
            .find(0, name)
            .unwrap_or_else(|| panic!("{name} is staged"))
            .int64s()
            .unwrap_or_else(|| panic!("{name} is an integer row"))[0]
    };
    for (slot, state_slot) in [(0, 1), (3, 4)] {
        let (frame, _) = ladder(
            &contracts,
            &plan,
            &["init1"],
            &[],
            None,
            1,
            &sampling,
            &[],
            &[],
            Placement {
                slot,
                state_slot,
                ..Placement::default()
            },
        )
        .expect("init frame");
        assert_eq!(word(&frame, "state_request_slots"), slot);
        assert_eq!(
            word(&frame, "state_source_slots"),
            state_slot,
            "the fixture contract declares LIVE_STATE_ROW; the contract decides, \
                 and no post-staging override rewrites it"
        );
        assert_eq!(word(&frame, "state_destination_slots"), state_slot);
        assert_eq!(word(&frame, "state_expected_consumed"), 0);
        assert!(
            frame.find(0, "state_operation").is_none() && frame.find(0, "state_num_ops").is_none(),
            "init1 does not bind the optional operation/count words"
        );
        assert!(
            frame.find(0, "request_state_rows").is_none(),
            "init1 does not bind the live-row block"
        );
    }

    // The package's own prefill binding stages the row in column 0 at the
    // lane's slot, so the block the runtime assigned and the block the
    // package reads agree.
    let (prefill, _) = ladder(
        &contracts,
        &plan,
        &["prefill64"],
        &[],
        None,
        1,
        &sampling,
        &[],
        &[],
        Placement {
            slot: 3,
            state_slot: 4,
            ..Placement::default()
        },
    )
    .expect("prefill frame");
    assert_eq!(word(&prefill, "request_state_rows"), 4);
}

#[test]
fn a_wave_sequence_advances_past_every_admission_or_round() {
    // A fresh boot has submission=0 while the MTP prefill's last record is
    // sequence N; the first wave must not replay N.
    assert_eq!(next_wave_sequence(0, Some(5)), 6);
    assert_eq!(next_wave_sequence(0, None), 1);
    // A later shared counter is already ahead of a lane admitted after it.
    assert_eq!(next_wave_sequence(9, Some(5)), 10);
    assert_eq!(next_wave_sequence(9, None), 10);
    // The value is strictly greater than both inputs.
    assert!(next_wave_sequence(9, Some(9)) > 9);
}

#[test]
fn mtp_stream_holds_back_a_stop_prefix_and_flushes_it_at_finish() {
    let tokenizer = wire_tokenizer();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.req = serde_json::json!({"stop": [" there"]}).into();
    live.out = vec![1];
    live.mtp = Some(mtp_test_sidecar());
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2, "the visible prefix is streamed");

    // A completed stop cuts the visible text and never sends the stop.
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2, "the completed stop cuts at its first byte");

    // A suffix that is still a proper prefix of a stop is held, then
    // released at finalisation because it never became a match.
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.req = serde_json::json!({"stop": [" there?"]}).into();
    live.out = vec![1];
    live.mtp = Some(mtp_test_sidecar());
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2);
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(
        live.sent, 2,
        "a suffix that could still become a stop must not be sent"
    );
    flush_mtp_stream(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 8, "the unmatched held suffix is flushed");
}
