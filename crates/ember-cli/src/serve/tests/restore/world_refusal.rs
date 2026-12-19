//! Mid-wave refusals, untagged cohorts, lane routes and staggered joins, moved out of restore.rs.
use super::*;

/// Every client-visible lane reply route goes through the sink's choke
/// point. A lane holding a rank-local fact publishes **nothing** - not a
/// chat delta, not a final body, not a completion delta/choice or its
/// usage, not a typed terminal error - until the step plan releases it.
/// The route registry in `serve::lane_sink` names the variants; this test
/// drives each production caller.
#[test]
fn every_lane_reply_route_waits_for_the_plan() {
    let (tokenizer, _) = replay_tokenizer();

    // ChatDelta: stream_delta is the only chat content writer.
    {
        let (conn, mut client) = pair();
        let mut lane = test_live(conn);
        lane.out = text_tokens(&tokenizer, "A");
        lane.sink.hold(LaneFact::RestoreRefused);
        stream_delta(&mut lane, &tokenizer, true).expect("a held lane is not a failure");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        stream_delta(&mut lane, &tokenizer, true).expect("the plan releases the lane");
        let published = read_until_contains(&mut client, "data: ");
        assert!(
            published.contains("data: "),
            "the released lane publishes its delta: {published:?}"
        );
    }

    // ChatFinal: the buffered body and the streamed tail are the same
    // finalizer route; a held lane is returned, not finished.
    {
        let (conn, mut client) = pair();
        let mut serving = replay_serving(false, &[], false);
        let mut lane = test_live(conn);
        lane.streaming = false;
        lane.out = text_tokens(&tokenizer, "A");
        lane.stopped = true;
        lane.sink.hold(LaneFact::RestoreRefused);
        let mut first_error = None;
        let mut lane = serving
            .finish_lane(lane, &mut first_error)
            .expect("a held lane is not finished");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        assert!(
            serving.finish_lane(lane, &mut first_error).is_none(),
            "the release lets the finalizer answer"
        );
        let reply = read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply:?}");
        assert!(reply.contains("\"choices\""), "{reply:?}");
    }

    // Terminal: a started stream's typed error frame and an unstarted
    // lane's error body both wait for the plan.
    {
        let (conn, mut client) = pair();
        let mut lane = test_live(conn);
        let mut metrics = Metrics::default();
        let mut dead = false;
        lane.sink.hold(LaneFact::CheckpointRefused);
        note_streaming_lane_failure_to(
            &mut lane,
            &mut metrics,
            &anyhow::anyhow!("refused"),
            &mut dead,
        );
        assert_no_bytes(&mut client);
        assert_eq!(metrics.errors, 0, "a held lane is not counted as failed");
        lane.sink.release(LaneFact::CheckpointRefused);
        note_streaming_lane_failure_to(
            &mut lane,
            &mut metrics,
            &anyhow::anyhow!("refused"),
            &mut dead,
        );
        assert_eq!(metrics.errors, 1);
        let reply = read_until_contains(&mut client, "HTTP/1.1 500");
        assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
    }

    // CompletionDelta: the choice's streamed text.
    {
        let (conn, mut client) = pair();
        let (plan, group) = completion_test_group(
            &tokenizer,
            serde_json::json!({"prompt": "a", "n": 1, "max_tokens": 4, "stream": true}),
        );
        let mut lane = completion_test_lane(
            conn,
            &group,
            &plan,
            0,
            0,
            "a",
            text_tokens(&tokenizer, "A"),
            true,
            1,
        );
        lane.sink.hold(LaneFact::RestoreRefused);
        stream_completion_delta(&mut lane, &tokenizer, true).expect("a held lane is a no-op");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        stream_completion_delta(&mut lane, &tokenizer, true).expect("the released delta");
        let published = read_until_contains(&mut client, "data: ");
        assert!(published.contains("data: "), "{published:?}");
    }

    // CompletionChoice: the buffered choice body and its usage. A held
    // choice records neither the text nor the generated token.
    {
        let (conn, mut client) = pair();
        let (mut group_conn, _group_client) = pair();
        let (plan, group) = completion_test_group(
            &tokenizer,
            serde_json::json!({"prompt": "a", "n": 1, "max_tokens": 4}),
        );
        let mut lane = completion_test_lane(
            conn,
            &group,
            &plan,
            0,
            0,
            "a",
            text_tokens(&tokenizer, "A"),
            true,
            1,
        );
        lane.sink.hold(LaneFact::RestoreRefused);
        assert!(
            publish_completion_choice(&mut group_conn, &mut lane, &group, "Z".to_string(), "stop",)
                .is_none(),
            "a held choice is not recorded as finished"
        );
        assert_eq!(group.borrow().finished, 0);
        assert_eq!(
            group.borrow().generated[0],
            0,
            "the refused token is not counted in usage"
        );
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        assert!(
            publish_completion_choice(&mut group_conn, &mut lane, &group, "Z".to_string(), "stop",)
                .is_some(),
            "the released choice completes the request"
        );
        drop(lane);
        let body = read_reply(client);
        assert!(body.contains("\"Z\""), "{body:?}");
        assert!(body.contains("completion_tokens"), "{body:?}");
    }
}

/// Review 3181's mid-wave seam: a lane admitted mid-wave runs its whole
/// prefill ladder before the boundary plan. A refused init row read there
/// must hold the finished lane for that plan; answering it at admission
/// gave this rank a local `sampling_no_publication` while its peer was
/// retired `lane_retired` at the next boundary. Two ranks drive the real
/// ladder, decision, adoption seam, plan and retirement; the refused slot
/// retires on both and the terminal frames are identical.
#[test]
fn a_mid_wave_refusal_waits_for_the_boundary_plan() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 12;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let refused = text_tokens(&tokenizer, "Z");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            let refused = refused.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.budget = 8;
                // The mid-wave world path forces `allow_hit = false`, so
                // this is a full miss whose init row is still launched and
                // read back.
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        // A stale init row: another request's generation.
                        // (Status 3 is the restore-only device refusal; an
                        // init is refused by the row's facts.)
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The first suffix rung publishes nothing (the
                    // fail-closed return); the second publishes a token
                    // from the other request's state. Neither may reach
                    // this client, and both rungs still run.
                    script.prefill_publications.push((
                        2,
                        LANE,
                        refused.clone(),
                        i64::from(*refused.last().expect("a published token")),
                    ));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving.prefill_step(&mut lane).expect("the ladder runs");
                    launches += 1;
                    assert!(launches <= 3, "rank {rank}: the ladder did not finish");
                }
                assert_eq!(
                    launches, 3,
                    "rank {rank}: every rank runs the same three rungs"
                );
                assert_eq!(
                    lane.holds_world_fact(),
                    rank == REFUSING,
                    "rank {rank}: only the rank that read the refused row is held"
                );
                if rank == REFUSING {
                    assert!(lane.done, "the suffix's fail-closed return ends it");
                } else {
                    assert!(!lane.done, "the peer's valid suffix keeps it live");
                }

                // The exact mid-wave seam: adopt, never answer.
                let mut lives = Vec::new();
                let mut first_error = None;
                serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                assert_eq!(lives.len(), 1);
                assert!(
                    first_error.is_none(),
                    "rank {rank}: adoption answers nothing"
                );
                // The peer's valid suffix is already published; the
                // refusing rank published no data frame at all.
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                // The boundary report carries the refusal and the plan
                // retires the slot on both ranks.
                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply:?}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
    assert!(
        terminal_frame(refusing_reply).contains("\"type\":\"server_error\""),
        "the terminal frame is the typed server error: {refusing_reply:?}"
    );
}

/// Review 3192's seam, round 4: a mid-wave lane that read a refused state
/// and then failed a later rung must keep its fact.
///
/// Rank 1 reads a stale `init1` row, so the lane holds
/// [`LaneFact::RestoreRefused`]; the next rung's device-side build fails
/// (injected, the reviewer's "a later rung returns an error" case). The
/// production mid-wave branch adopts the lane instead of closing its
/// socket. The boundary plan retires the slot as `RestoreRefused` on both
/// ranks and both write the same terminal frame: no silent close and no
/// `Lost` retirement.
#[test]
fn a_mid_wave_rung_error_after_a_refusal_is_held_for_the_boundary_plan() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 13;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.sink.set_slot(LANE);
                lane.budget = 8;
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The rung after the refusal never launches: the
                    // injected device-side build error. A held lane must
                    // be adopted, not dropped with the fact.
                    script.prefill_errors.push((1, LANE));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut lives = Vec::new();
                let mut first_error = None;
                match serving.prepare_live(&mut lane, RANKS) {
                    Ok(()) => {
                        assert_eq!(rank, PEER, "rank {rank}: the peer ladder runs");
                        serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                    }
                    Err(e) => {
                        assert_eq!(rank, REFUSING, "rank {rank}: only the refused lane fails");
                        assert!(
                            lane.holds_world_fact(),
                            "rank {rank}: the failed lane still holds its fact"
                        );
                        // The production mid-wave seam: adopt or answer.
                        serving.settle_mid_wave_prepare_error(
                            lane,
                            e,
                            &mut lives,
                            &mut first_error,
                        );
                    }
                }
                assert_eq!(lives.len(), 1, "rank {rank}: the lane was adopted");
                assert!(
                    first_error.is_none(),
                    "rank {rank}: adoption answers nothing"
                );
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane, not Lost"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply:?}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames (a silent close on the refusing rank)"
    );
}

/// The reviewer's concrete grammar path: the refused state publishes a
/// token the request's grammar rejects. That is an error in the rung's
/// publication tail, not a `lane.failure` settlement. The refusing rank
/// must record it and keep running every rung its peer runs (the launch
/// gate pairs them), then let the boundary plan's world refusal answer.
#[test]
fn a_refused_mid_wave_grammar_error_keeps_the_ladder_lockstep() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 14;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.sink.set_slot(LANE);
                lane.budget = 8;
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    let engine = ember_core::grammar::GrammarEngine::from_tokenizer_json(
                        TOKENIZER.as_bytes(),
                        2,
                        1,
                    )
                    .expect("fixture tokenizer");
                    lane.grammar = Some(
                        crate::grammar_serve::GrammarLane::new(
                            &engine,
                            serde_json::json!({"type": "object"}),
                        )
                        .expect("an object grammar admits its first token"),
                    );
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The refused state's suffix publishes `}` first; the
                    // object grammar rejects it. This is the exact error
                    // review 3192 injected.
                    script.prefill_publications.push((1, LANE, vec![1], 1));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut lives = Vec::new();
                let mut first_error = None;
                if let Err(e) = serving.prepare_live(&mut lane, RANKS) {
                    // Spend the fact before failing so the assertion, not
                    // the drop guard, is the test's reported panic.
                    lane.sink.release_all();
                    panic!("rank {rank}: the ladder must finish: {e:#}");
                }
                assert!(
                    lane.prefill.is_none(),
                    "rank {rank}: every rung ran despite the grammar error"
                );
                if rank == REFUSING {
                    assert!(lane.holds_world_fact());
                    assert!(
                        lane.failure.is_some(),
                        "rank {rank}: the grammar error is the lane's local failure"
                    );
                } else {
                    assert!(lane.failure.is_none(), "rank {rank}: the peer is clean");
                }
                serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                assert_eq!(lives.len(), 1);
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world refusal wins over the grammar error"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                let error = first_error.expect("the retirement is a lane failure");
                assert!(
                    format!("{error:#}").contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), format!("{error:#}")));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(peer_error, refusing_error);
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the grammar-rejected state was published: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
}

/// Review 3180's route: a buffered multi-choice completion group has no
/// step plan, so it must not run in a cross-rank world. Both ranks refuse
/// before the header with the same typed body: no choice bytes and no
/// usage can carry a state a peer would retire.
#[test]
fn a_multi_choice_group_refuses_in_a_multi_rank_world() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4});
    let mut replies = Vec::new();
    for rank in 0..2 {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        serving.test_world = Some(Arc::clone(&world));
        let plan = completion_plan(&tokenizer, &body).expect("a valid group");
        let (mut conn, client) = pair();
        serving
            .run_completion_group(&mut conn, plan, "")
            .expect("the refusal is answered");
        drop(conn);
        replies.push(read_reply(client));
    }
    assert_eq!(
        replies[0], replies[1],
        "both ranks answer the same typed refusal"
    );
    assert!(
        replies[0].contains("multi-rank world"),
        "the refusal names the reason: {:?}",
        replies[0]
    );
    assert!(
        !replies[0].contains("\"choices\""),
        "no completion choice body: {:?}",
        replies[0]
    );
    assert!(
        !replies[0].contains("\"usage\""),
        "no usage counts a refused state: {:?}",
        replies[0]
    );
}

/// A pending refusal belongs to the lane that read it. If that lane leaves
/// before the plan and its physical slot is reused, the new request must
/// not be retired by the old refusal. At `0f57fbf5` the pending set held a
/// bare slot, so the new lane was answered `WorldRestoreRefused`; the fact
/// is now a field of the lane, so it cannot outlive it.
#[test]
fn a_reused_slot_does_not_inherit_a_refused_lanes_retirement() {
    use crate::contract_stage::kind;

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 11;
    let (conn, lane_client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 4;
    lane.resume = transfer_resume(128, 4);
    serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &transfer_report("restore1", 7, None),
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("the refusal is a lane decision");
    assert!(
        lane.sink.holds(LaneFact::RestoreRefused),
        "the refusal is the lane's own fact"
    );
    // A fact-owning lane cannot leave before its plan; the wave abort is
    // the only pre-plan disposal authority and it spends the fact. The
    // answer is the rank-independent world refusal.
    let mut lives = vec![lane];
    serving.abandon_wave_and_clear(
        &mut lives,
        std::iter::empty(),
        Vec::new(),
        &anyhow::anyhow!("reset"),
        false,
        false,
    );
    drop(lives);
    let reply = read_reply(lane_client);
    assert!(
        reply.starts_with("HTTP/1.1 500"),
        "the aborted refused lane is answered, not closed silently: {reply:?}"
    );
    assert!(
        reply.contains("server_error"),
        "the abort answers the lane's typed failure: {reply:?}"
    );

    let (conn, _client) = pair();
    let mut next = test_live(conn);
    next.slot = 4;
    next.resume = transfer_resume(0, 4);
    let report = serving.plan_report(
        std::slice::from_ref(&next),
        &[],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert!(
        report.restore_refused.is_empty(),
        "a reused slot must not inherit the old lane's refusal"
    );
    let plan = crate::launch_plan::plan_step(&[report]);
    assert!(
        !plan.retires(4),
        "the new request at the reused slot keeps running"
    );
}

/// #464, failing before the fix: a wave that ends while its last plan named
/// a successor launch returned from `handle_batch` with the record still
/// `Some`. The graph stayed on the serving stream, its event, Engram ticket
/// and host staging frame crossed into the next wave, and the next wave's
/// first boundary paid a wasted drain — no readback, no commit, no prefetch.
/// The launch must be consumed by the wave that issued it.
#[test]
fn a_wave_that_ends_does_not_leave_its_successor_in_flight() {
    use std::sync::atomic::Ordering;

    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let waits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut serving = replay_serving(false, &[], false);
    serving.generation = 30;
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    let (_tx, work) = std::sync::mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(Vec::new(), &work, &mut queue, None)
        .expect("an empty wave serves");
    assert!(
        serving.dense_inflight.is_none(),
        "the successor launch must not cross the wave boundary"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the wave end waits the launch's completion event exactly once"
    );
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        1,
        "the drained record destroys its event"
    );
}

/// #464, failing before the fix: a cohort no front tagged entered the world
/// launch gate (`vote`, generation `u64::MAX`, ordinal n+1) while the peers
/// were still in the tagged wave at entry n. The gate cannot pair the two,
/// so the entry parks until the deadline and poisons the gate. The world
/// therefore refuses it before any rendezvous, on every boot (the CPU replay
/// has no device, so the decision must be visible without one).
#[test]
fn an_untagged_cohort_is_refused_before_any_world_rendezvous() {
    use crate::launch_plan::UNTAGGED_GENERATION;

    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_millis(400),
    )
    .expect("a four-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = UNTAGGED_GENERATION;

    let refusal = UntaggedCohort { degree: 4 };
    let error = serving
        .vote_wave(BatchFingerprint::new(0, &[]))
        .expect_err("an untagged vote is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    let error = serving
        .launch(0, "decode1")
        .expect_err("an untagged launch is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    let keys_before = serving.plan_seq;
    let error = serving
        .submit_step_plan(&[], &[], 0, true, &std::collections::BTreeSet::new())
        .expect_err("an untagged plan round is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    assert_eq!(
        serving.plan_seq, keys_before,
        "the refusal happens before the ordered plan key is consumed"
    );

    // A tagged cohort in the same world still takes its round: the refusal
    // is about the tag, not about serving.
    serving.generation = 30;
    serving
        .vote_wave(BatchFingerprint::new(0, &[]))
        .expect("a tagged cohort votes");
    assert!(!world.gate().is_aborted(), "the world is untouched");
}

/// #464, the split itself, as a witness: the log's two states cannot share
/// a barrier. Ranks 0 and 2 left wave 30 and waited at the untagged vote
/// (`wave u64::MAX entry 5203 'vote'`); ranks 1 and 3 were still in the
/// wave, whose last entry was its `decode1` (`wave 30 entry 5202`). The gate
/// names exactly that table and poisons itself. `untagged_cohort_in_world`
/// is the refusal that keeps the product from ever producing the entry.
#[test]
fn an_untagged_gate_entry_cannot_pair_with_a_tagged_wave() {
    use crate::launch_plan::UNTAGGED_GENERATION;
    use ember_cuda::{BatchFingerprint as Fingerprint, LaunchIdentity};

    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_secs(30),
    )
    .expect("a four-rank test world");
    let gate = world.gate();
    let wave_shape = Fingerprint::new_with_slots(1, &[1], &[0]);
    // All four ranks execute the wave's last planned decode. Every rank has
    // to arrive for the barrier to release, as on the builder.
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let gate = Arc::clone(&gate);
            scope.spawn(move || {
                gate.wait(rank, LaunchIdentity::new(30, 5202, "decode1"), wave_shape)
                    .expect("the wave's decode is one planned launch");
            });
        }
    });
    // Wait for rank 0's vote to actually be parked, then let rank 2 enter
    // the same vote with an already-expired deadline. The other two ranks
    // are still in the tagged wave.
    let vote = LaunchIdentity::new(UNTAGGED_GENERATION, 5203, "vote");
    let shape = Fingerprint::new(0, &[]);
    let texts = std::thread::scope(|scope| {
        let first = scope.spawn(|| gate.wait(0, vote, shape).expect_err("missing peers"));
        wait_for_state("rank 0's untagged vote", || gate.last_entered()[0] == Some(vote));
        let second = gate
            .wait_within(2, vote, shape, Duration::ZERO)
            .expect_err("only two ranks reached the vote");
        [first.join().expect("rank 0").to_string(), second.to_string()]
    });
    assert!(
        texts
            .iter()
            .any(|text| text.contains("only 2 of 4 ranks reached the launch barrier")),
        "the replay's line names two arrived ranks: {texts:?}"
    );
    for text in texts.iter() {
        for leaver in [0usize, 2] {
            // The identity prints the reserved generation numerically; the
            // builder's report abbreviates it as `u64::MAX`.
            assert!(
                text.contains(&format!(
                    "rank {leaver} at wave {} entry 5203 'vote'",
                    UNTAGGED_GENERATION
                )),
                "{text}"
            );
        }
        for stayer in [1usize, 3] {
            assert!(
                text.contains(&format!("rank {stayer} at wave 30 entry 5202 'decode1'")),
                "{text}"
            );
        }
    }
    assert!(gate.is_aborted(), "the un-pairable entry poisons the gate");
    assert_eq!(
        world.abort_reason(),
        None,
        "the gate, not the world, names it"
    );
    assert!(
        untagged_cohort_in_world(4, UNTAGGED_GENERATION),
        "the refusal covers the untagged cohort"
    );
    assert!(
        !untagged_cohort_in_world(4, 30),
        "a tagged wave generation is allowed"
    );
    assert!(
        !untagged_cohort_in_world(1, UNTAGGED_GENERATION),
        "a one-rank world has nothing to pair with"
    );
}

/// #464 review 3262, blocker 1: the dispatch seam refuses the untagged rows
/// that would `begin_wave(UNTAGGED_WAVE)` — the generation routes, POST only —
/// and serves every other route on the rank. The world front writes its
/// `/internal/record` witness, `/v1/models`, `/`, `/metrics` and `/health`
/// reads to these ports untagged between cohorts; refusing one of them is a
/// world abort, not a 400 (`a_two_rank_world_serves_the_fronts_reads_between_waves`
/// in `world_proxy` drives the front against this predicate).
#[test]
fn the_untagged_refusal_covers_only_the_generation_routes() {
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        // The DeepSeek spelling names the same launch: `canonical_route`
        // maps it onto `/v1/messages`, and the world front decides whether
        // to stamp and wave from this same predicate.
        "/anthropic/v1/messages",
        "/api/chat",
        "/api/generate",
    ] {
        assert!(refuses_untagged(4, "POST", path), "POST {path}");
        assert!(
            refuses_untagged(4, "POST", &format!("{path}?trace=1")),
            "POST {path} with a query"
        );
        assert!(
            !refuses_untagged(4, "GET", path),
            "GET {path} launches nothing"
        );
        assert!(
            !refuses_untagged(1, "POST", path),
            "a one-rank world has no peer to pair with"
        );
    }
    for (method, path) in [
        ("GET", "/internal/record"),
        ("GET", "/internal/lane"),
        ("GET", "/metrics"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/ember"),
        ("GET", "/models"),
        ("GET", "/anthropic/v1/models"),
        ("GET", "/health"),
        ("GET", "/v1/responses"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/anthropic/v1/messages/count_tokens"),
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
        ("POST", "/no-such-route"),
    ] {
        assert!(!refuses_untagged(4, method, path), "{method} {path}");
    }
}

/// The world front's join witness: `/internal/lane` returns the record a
/// finished front-stamped lane left, and 404 for a stamp this rank never
/// finished. The reply is a digest, never the token ids.
#[test]
fn the_internal_lane_route_serves_a_finished_lanes_record() {
    let mut serving = replay_serving(false, &[], false);
    let digest = lane_witness_digest(&[11, 22], 33, 3);
    serving.lane_witness.record(
        "1.abcdef".to_string(),
        LaneWitnessRecord {
            digest: digest.clone(),
            tokens: 2,
            usage: 3,
            exact: true,
            ambiguous: false,
        },
    );
    let reply = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamp=1.abcdef",
        Vec::new(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["tokens"], 2);
    assert_eq!(body["usage"], 3);
    assert_eq!(body["exact"], true);
    assert_eq!(body["digest"], digest);
    assert!(
        body.get("token_ids").is_none() && body.get("tokens").is_some(),
        "the record exposes a count and a digest, not ids: {body}"
    );
    let missing = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamp=2.abcdef",
        Vec::new(),
        "",
    );
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
}

/// Two lanes sharing a front stamp cannot be attributed, so neither record
/// is a witness. The digest changes with the token ids, the terminal id and
/// the usage count, and an inexact record is never served as exact.
#[test]
fn the_lane_witness_record_is_sensitive_and_unambiguous() {
    let digest = lane_witness_digest(&[1, 2], 3, 4);
    assert_eq!(digest, lane_witness_digest(&[1, 2], 3, 4));
    assert_ne!(digest, lane_witness_digest(&[1, 3], 3, 4), "token id");
    assert_ne!(digest, lane_witness_digest(&[1, 2], 4, 4), "terminal id");
    assert_ne!(digest, lane_witness_digest(&[1, 2], 3, 5), "usage");
    assert_ne!(
        digest,
        lane_witness_digest(&[1, 2, 4], 3, 4),
        "a longer sequence"
    );
    let table = LaneWitnessTable::default();
    table.record(
        "stamp".to_string(),
        LaneWitnessRecord {
            digest: digest.clone(),
            tokens: 2,
            usage: 4,
            exact: true,
            ambiguous: false,
        },
    );
    assert_eq!(table.lookup("stamp").map(|r| r.tokens), Some(2));
    table.record(
        "stamp".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[9], 3, 2),
            tokens: 1,
            usage: 2,
            exact: true,
            ambiguous: false,
        },
    );
    assert!(
        table.lookup("stamp").is_none(),
        "two lanes on one stamp are ambiguous"
    );
}

/// The cohort witness covers exactly the stamps the front listed: a lane
/// that finishes later (a live join) adds a record but leaves the cohort
/// digest unchanged, a different cohort row changes it, and an incomplete,
/// ambiguous or inexact cohort is never reported as a usable witness.
#[test]
fn the_internal_lane_route_serves_a_cohort_witness() {
    let mut serving = replay_serving(false, &[], false);
    for (stamp, digest, tokens, usage, exact) in [
        (
            "1.abcdef",
            lane_witness_digest(&[11, 22], 33, 3),
            2,
            3,
            true,
        ),
        ("2.abcdef", lane_witness_digest(&[44], -1, 1), 1, 1, true),
        ("4.abcdef", lane_witness_digest(&[55], -1, 2), 1, 2, false),
    ] {
        serving.lane_witness.record(
            stamp.to_string(),
            LaneWitnessRecord {
                digest,
                tokens,
                usage,
                exact,
                ambiguous: false,
            },
        );
    }
    let cohort = || ["1.abcdef", "2.abcdef"];
    let expected = cohort_witness_digest(&serving.lane_witness, &cohort())
        .expect("both cohort records exist")
        .0;
    let reply = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["lanes"], 2);
    assert_eq!(body["exact"], true);
    assert_eq!(body["digest"], expected);

    // A lane that finished after the cohort must not advance its digest:
    // the witness is the cohort's own records, not the moving table.
    serving.lane_witness.record(
        "3.abcdef".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[7], -1, 1),
            tokens: 1,
            usage: 1,
            exact: true,
            ambiguous: false,
        },
    );
    let later = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert_eq!(
        response_body(&later)["digest"],
        expected,
        "a later lane record must not change the cohort witness"
    );
    assert_ne!(
        cohort_witness_digest(&serving.lane_witness, &["1.abcdef", "2.abcdef", "3.abcdef"])
            .unwrap()
            .0,
        expected,
        "the record set, not only its rows, is part of the digest"
    );
    assert_ne!(
        cohort_witness_digest(&serving.lane_witness, &["2.abcdef", "1.abcdef"])
            .unwrap()
            .0,
        expected,
        "the lane order is part of the digest"
    );

    let missing = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,9.abcdef",
        Vec::new(),
        "",
    );
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");

    let inexact = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,4.abcdef",
        Vec::new(),
        "",
    );
    assert!(inexact.starts_with("HTTP/1.1 200 OK"), "{inexact}");
    let inexact = response_body(&inexact);
    assert_eq!(inexact["lanes"], 2);
    assert_eq!(
        inexact["exact"], false,
        "an inexact record must not be served as an exact witness"
    );

    serving.lane_witness.record(
        "1.abcdef".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[9], -1, 1),
            tokens: 1,
            usage: 1,
            exact: true,
            ambiguous: false,
        },
    );
    let ambiguous = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert!(
        ambiguous.starts_with("HTTP/1.1 404"),
        "two lanes on one stamp cannot witness: {ambiguous}"
    );
}

/// The finalizer records a front-stamped lane's committed ids before the
/// reply is rendered; a direct client has no front stamp and no record.
#[test]
fn a_finished_front_stamped_lane_records_its_committed_tokens() {
    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.out = vec![11, 22];
    lane.generated = 3;
    lane.pending = 33;
    lane.stamp = RequestStamp::parse("X-Ember-Request-Stamp: 1.abcdef\n").expect("a front stamp");
    assert!(serving.finish_lane(lane, &mut None).is_none());
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let record = serving
        .lane_witness
        .lookup("1.abcdef")
        .expect("the finished lane's record");
    assert_eq!(record.tokens, 2);
    assert_eq!(record.usage, 3);
    assert!(
        record.exact,
        "no suppressed terminal under the default policy"
    );
    assert_eq!(record.digest, lane_witness_digest(&[11, 22], 33, 3));

    let (conn, client) = pair();
    let mut direct = test_live(conn);
    direct.streaming = false;
    direct.out = vec![11, 22];
    direct.generated = 3;
    direct.pending = 33;
    assert!(serving.finish_lane(direct, &mut None).is_none());
    let _ = read_reply(client);
    assert_eq!(
        serving.lane_witness.recorded(),
        1,
        "a direct client's lane is not recorded"
    );

    let mut minimum = test_live(pair().0);
    minimum.streaming = false;
    minimum.eos = EosPolicy::new(false, 2);
    minimum.stamp =
        RequestStamp::parse("X-Ember-Request-Stamp: 2.abcdef\n").expect("a front stamp");
    assert!(serving.finish_lane(minimum, &mut None).is_none());
    let inexact = serving
        .lane_witness
        .lookup("2.abcdef")
        .expect("a suppressed-terminal lane still records a weaker witness");
    assert!(!inexact.exact, "min_tokens makes the digest inexact");
}

/// The step-0 report is the one that carries the wave's restore
/// reservations; every later report leaves the field empty. The plan's
/// admission decision uses the physical slot as its key, which is the same
/// key `apply_wave_restore` reads and survives the retirement of a gone
/// sibling.
#[test]
fn the_step_zero_report_carries_the_wave_restore_reservations() {
    use crate::launch_plan::LaneKey;

    let mut serving = replay_serving(false, &[], false);
    serving.generation = 9;
    let mut lives = Vec::new();
    for (slot, prefix) in [(0i64, 128usize), (1, 0)] {
        let mut lane = test_live(pair().0);
        lane.slot = slot;
        lane.resume = transfer_resume(prefix, 4);
        lives.push(lane);
    }
    let step0 = serving.plan_report(&lives, &[], 0, true, &std::collections::BTreeSet::new());
    assert_eq!(
        step0.admission.hits.get(&LaneKey::new(9, 0)),
        Some(&Some(128)),
        "the step-0 report carries the reserved hit by physical slot"
    );
    assert_eq!(
        step0.admission.hits.get(&LaneKey::new(9, 1)),
        Some(&None),
        "a lane that reserved no prefix reports the miss"
    );
    let later = serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(
        later.admission.hits.is_empty(),
        "only the step-0 plan decides the wave restore"
    );
}

/// The step-0 plan is submitted **after** the streams start: a client that
/// already hung up is known before the report, so the plan retires the lane
/// on every rank before any rank stages its prefill. At `0f57fbf5` the
/// report was built first (the lane was still live) and only
/// `start_batch_streams` later marked it gone, which left the gone rank
/// skipping a ladder its peers ran.
#[test]
fn the_step_zero_plan_is_submitted_after_the_client_state_is_known() {
    use crate::launch_plan::RetireReason;

    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    close_client(&conn, client);
    let mut lane = test_live(conn);
    lane.slot = 0;
    let mut lives = vec![lane];
    let plan = serving
        .submit_wave_step_zero(&mut lives)
        .expect("the wave's step-0 plan");
    assert!(lives[0].gone, "the wave start marks the lane gone");
    assert_eq!(
        plan.retire.get(&0),
        Some(&RetireReason::Client),
        "the plan retires the gone lane on every rank"
    );
    assert!(!plan.launches_lane(0));
}

/// The acceptance replay's shape at the serving plan seam: four ranks hold
/// a decoding cohort, a join arrives at a boundary, and one rank is late
/// while its peers already reached the next step round. There is one plan
/// stream, so the peers wait for that rank's own progress and the
/// late rank finds the same step key — no admission board and no
/// `PlanTimeout`.
///
/// The pre-fix sequence is the one reproduced at baseline `78bdd546`: the
/// late rank skipped the joiner's admission round (a `gone` lane or the
/// drained fast path) and entered the step round while its peers waited on
/// the admission board. Both sides answered `PlanTimeout` after the bound.
#[test]
fn a_staggered_join_with_a_late_rank_plans_without_a_timeout() {
    const RANKS: usize = 4;
    const STEPS: u64 = 6;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_millis(750),
    )
    .expect("a four-rank test world");
    let start = std::time::Instant::now();
    world.test_step_board().set_test_time(start);
    let plans = Arc::new(std::sync::Mutex::new(vec![Vec::new(); RANKS]));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let plans = Arc::clone(&plans);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = 41;
                let mut lives = Vec::new();
                for slot in 0..2i64 {
                    let (conn, _client) = pair();
                    let mut lane = test_live(conn);
                    lane.slot = slot;
                    lane.resume = transfer_resume(0, 0);
                    lives.push(lane);
                }
                // Step 0: the cohort's decode plan.
                serving
                    .submit_step_plan(&lives, &[], 0, true, &std::collections::BTreeSet::new())
                    .unwrap_or_else(|error| panic!("rank {rank} step 0: {error:#}"));
                let mut seen = Vec::new();
                for step in 1..=STEPS {
                    // A join at step 3: one ready lane arrives at the
                    // boundary on every rank.
                    let mut joining = Vec::new();
                    if step == 3 {
                        let (conn, _client) = pair();
                        let mut lane = test_live(conn);
                        lane.slot = 2;
                        lane.resume = transfer_resume(0, 0);
                        joining.push(lane);
                    }
                    // All three peers have submitted the next step while the
                    // last rank is still doing local work on the same wave.
                    if rank == 3 && step == 2 {
                        let key = serving.plan_seq + 1;
                        let board = world.test_step_board();
                        board.wait_for_arrivals(key, RANKS - 1);
                        board.wait_for_progress_sample(key, start);
                        // The missing rank works for twice the stall bound;
                        // every prefill heartbeat must renew its window.
                        for rung in 1..=3 {
                            world.progress(rank);
                            let now = start + Duration::from_millis(rung * 500);
                            board.set_test_time(now);
                            board.wait_for_progress_sample(key, now);
                        }
                    }
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            step,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .unwrap_or_else(|error| panic!("rank {rank} step {step}: {error:#}"));
                    assert!(
                        plan.lanes.contains(&0) && plan.lanes.contains(&1),
                        "rank {rank} step {step}: the cohort launched: {:?}",
                        plan.lanes
                    );
                    if step == 3 {
                        assert!(
                            plan.lanes.contains(&2),
                            "rank {rank}: the join was adopted at its boundary"
                        );
                    }
                    seen.push((step, plan.lanes.clone()));
                    // The join decodes from the next boundary on every rank.
                    if step == 3 {
                        lives.append(&mut joining);
                    }
                }
                plans.lock().unwrap()[rank] = seen;
            });
        }
    });
    let plans = plans.lock().unwrap();
    for rank in 1..RANKS {
        assert_eq!(
            plans[rank], plans[0],
            "rank {rank} executed a different ordered plan stream"
        );
    }
    assert_eq!(plans[0].len(), STEPS as usize);
    assert_eq!(
        world.abort_reason(),
        None,
        "no plan round timed out or aborted the world"
    );
}
