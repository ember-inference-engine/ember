//! Admitting a join: the admission prefetch rungs, the prepared
//! off-boundary proposal and the board that commits it.
use super::*;

/// The coordinator's cap must bound actual admission work, not merely the
/// number of prefills the later step plan launches. Unselected requests keep
/// their original slot in the FIFO and their original first-token clock.
#[test]
fn busy_join_limit_leaves_the_unadmitted_tail_held_with_its_arrival_stamps() {
    const LANES: usize = 21;
    let mut serving = join_restore_serving(16);
    serving.max_batch = 32;
    serving.slot_hi = 64;
    serving.kv_pool = Some(ember_core::PagePool::new(512));
    let (body, _) = join_prompt(16);
    let world = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world.announce_initial(1, 1, &[false]).unwrap();
    world.enter_wave(0, 1).unwrap();
    world.set_live(0, 1);
    assert!(world.announce_join(2, LANES, &[]));

    let (incumbent, client) = pair();
    let mut clients = vec![client];
    let mut lives = vec![test_live(incumbent)];
    let mut joining = Vec::new();
    let mut held = std::collections::VecDeque::new();
    let first = std::time::Instant::now() - Duration::from_millis(LANES as u64);
    let stamp = |lane: usize| first + Duration::from_millis(lane as u64);
    for lane in 0..LANES {
        let (server, client) = pair();
        clients.push(client);
        held.push_back(Job {
            stream: server.stream,
            request: Some(("POST".into(), "/v1/chat/completions".into(), body.clone(), String::new())),
            enqueued_at: stamp(lane),
            wave: Some(WaveTag { id: 2, lane, lanes: LANES }),
            wave_checked: true,
            permit: None,
        });
    }
    let ctx = WaveAdmissionContext { admission: &world, rank: 0, wave: 1 };
    let mut deferred = DeferredWave::default();
    let mut settled = 0;
    for (step, count) in [15, 3, 3].into_iter().enumerate() {
        world.set_live(0, lives.len() + joining.len());
        let mut admitted = 0;
        let mut oldest = None;
        let mut error = None;
        let mut generation = step as u64;
        serving
            .continuous_boundary(
                &mut held, &mut lives, &mut joining, &mut deferred, &ctx,
                &mut generation, &mut admitted, &mut oldest, &mut error,
            )
            .unwrap();
        assert!(error.is_none(), "{error:#?}");
        assert_eq!(admitted, count, "step {step}");
        assert_eq!(oldest, Some(stamp(settled)));
        settled += admitted;
        assert_eq!(held.len(), LANES - settled);
        for (lane, job) in (settled..LANES).zip(&held) {
            assert_eq!(job.wave.unwrap().lane, lane);
            assert_eq!(job.enqueued_at, stamp(lane));
        }
    }
    assert_eq!(world.pending_joins(), 0);
    assert_eq!(lives.len(), LANES + 1);
}

/// The admission prefetch names the first rung whose graph consumes Engram
/// rows, not the ladder's first report. Both ladders open with `init` (or
/// `restore` on a hit), which stages no rows; selecting report 0 would hash an
/// empty window and leave the first prefill on the captured mailbox handshake.
#[test]
fn the_admission_prefetch_names_the_first_prefill_rung() {
    let consumes = |graph: &str| graph == "prefill64";
    let reports = vec![
        window_report("init1", 0, 0, 1),
        window_report("prefill64", 0, 64, 2),
        window_report("prefill64", 64, 128, 3),
    ];
    assert_eq!(Serving::first_engram_rung(&reports, consumes), Some(1));
    assert_eq!(
        Serving::first_engram_rung(&reports[..1], consumes),
        None,
        "an init-only ladder has no window to prefetch"
    );
    assert_eq!(
        Serving::first_engram_rung(
            &[
                window_report("init1", 0, 0, 1),
                window_report("snapshot1", 0, 0, 2),
            ],
            consumes
        ),
        None,
        "a state-transfer tail has no consuming window"
    );
}

/// A staged admission arm survives the ladder's non-consuming first rung.
///
/// The `init` launch stages no frame; if it took the arm, the guard would drop
/// and abort window 0's delivery before its prefill even launched. A consuming
/// launch takes the arm, and an arm for another graph/sequence is released
/// there rather than left at the FIFO head.
#[test]
fn a_non_consuming_rung_leaves_the_admission_arm_for_the_first_prefill() {
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let mut prearmed = Some(PrearmedEngram::Staged {
        graph: "prefill64".to_string(),
        sequence: 7,
        guard: delivery.arm_for_test("prefill64"),
    });
    assert!(
        Serving::take_prearmed_engram(&mut prearmed, false, "init1", 1).is_none(),
        "init must launch without taking window 0's frame"
    );
    assert!(prearmed.is_some(), "init must not drop window 0's frame");
    let taken = Serving::take_prearmed_engram(&mut prearmed, true, "prefill64", 7)
        .expect("the first prefill takes its admission arm");
    assert!(taken.names("prefill64", 7));
    assert!(prearmed.is_none());

    let mut stale = Some(PrearmedEngram::Staged {
        graph: "prefill64".to_string(),
        sequence: 7,
        guard: delivery.arm_for_test("prefill64"),
    });
    assert!(
        Serving::take_prearmed_engram(&mut stale, true, "prefill64", 8).is_none(),
        "a consuming rung does not launch another rung's frame"
    );
    assert!(
        stale.is_none(),
        "a stale arm must be released, not left at the FIFO head"
    );
}

/// A speculative lane reports the ladder it actually ran.
///
/// Every `--mtp` turn printed `prefill_us 0` (`docs/559`): `prefill_step`
/// returned straight into `mtp_prefill_step`, and only the dense branch
/// started `per_request.prefill_started` and wrote `per_request.prefill_us`
/// when the ladder emptied. The stamp is what lets a receipt separate a
/// speculative prefill from its queue.
#[test]
fn an_mtp_lane_reports_the_prefill_ladder_it_ran() {
    let mut serving = replay_serving(false, &[], false);
    // The synthetic admission the scripted rungs stand in for still passes
    // the product vocabulary gate.
    serving.contracts.model.vocabulary = 248_320;
    let mut lane = test_live(pair().0);
    lane.slot = 3;
    lane.streaming = false;
    lane.budget = 4;
    lane.mtp_prefill = Some(Box::new(mtp_chunked_ladder(64, 0, 3, 1, 0, 64, 2)));
    assert!(lane.per_request.prefill_started.is_none());
    let started = std::time::Instant::now();
    let _clock = sample_clock::install(started, Duration::ZERO);
    serving
        .prefill_step(&mut lane)
        .expect("the first rung launches");
    assert_eq!(
        lane.per_request.prefill_started, Some(started),
        "the ladder's clock starts at its first rung"
    );
    assert_eq!(
        lane.per_request.prefill_us, 0,
        "one rung of two is not the ladder's end"
    );
    let _finish_clock = sample_clock::install(started + Duration::from_millis(5), Duration::ZERO);
    serving
        .prefill_step(&mut lane)
        .expect("the second rung completes the ladder");
    assert!(
        lane.mtp_prefill.is_none(),
        "the ladder installed its sidecar"
    );
    assert!(lane.per_request.prefill_measured);
    assert_eq!(
        lane.per_request.prefill_us, 5_000,
        "the line reports the whole ladder, including the inter-rung gap"
    );
    assert!(lane.failure.is_none(), "{:#?}", lane.failure);
}

/// A speculative join advances one rung per boundary with decode steps in
/// between, so its successor is not the immediately following Engram
/// launch. `prefill_joiner_turns` clears the MTP ladder's `whole_ladder`
/// exactly as it clears the dense one; arming across the decode steps would
/// hand the package's single staging frame to the wrong launch
/// (`docs/492` §7).
#[test]
fn a_chunk_stepped_mtp_join_clears_the_lookahead_before_its_rung() {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.vocabulary = 248_320;
    let mut joiner = test_live(pair().0);
    joiner.slot = 3;
    joiner.streaming = false;
    joiner.budget = 4;
    joiner.mtp_prefill = Some(Box::new(mtp_chunked_ladder(64, 0, 3, 1, 0, 64, 2)));
    assert!(
        joiner.mtp_prefill.as_ref().expect("staged").whole_ladder,
        "a freshly staged ladder is whole-ladder eligible"
    );
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(3, 0, 32)], Vec::new(), false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect("the planned turn launches");
    assert_eq!(joining.len(), 1, "one rung is left");
    let state = joining[0]
        .mtp_prefill
        .as_ref()
        .expect("the second rung is staged");
    assert_eq!(state.next, 1, "the turn advanced exactly one rung");
    assert!(
        !state.whole_ladder,
        "the chunk-stepped path clears the staged lookahead form"
    );
    assert!(
        state.prearmed.is_none(),
        "a scripted replay has no delivery, so the deferred arm cannot start here"
    );
    assert_eq!(
        crate::engram_delivery::prefill_lookahead_arm(state.whole_ladder),
        crate::engram_delivery::PrefillLookahead::Deferred,
        "a chunk-stepped ladder takes the deferred arm, not the staged one"
    );
}

/// Four ranks run the same chunk-stepped continuous join with a decoding
/// lane live: `whole_ladder == false` selects the deferred lookahead form.
/// Every rank clears `whole_ladder` before the rung; a scripted replay has no
/// delivery, so no host buffer is actually armed here, and every rank
/// publishes the same joined-lane tokens: rank agreement is unchanged.
#[test]
fn four_ranks_a_chunk_stepped_join_takes_the_deferred_arm_and_its_tokens() {
    const RANKS: usize = 4;
    let run = || -> Vec<(i64, Vec<u32>)> {
        let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let results = std::sync::Arc::clone(&results);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.rank = rank;
                    {
                        let script = serving.scripted.as_mut().expect("a replay serving");
                        script.prefill_publications.push((0, 1, vec![11], 11));
                        script.prefill_publications.push((1, 1, vec![12], 12));
                    }
                    let mut joiner = test_live(pair().0);
                    joiner.slot = 1;
                    joiner.streaming = false;
                    joiner.budget = 10;
                    joiner.prefill = Some(Box::new(pending_two_rung_ladder()));
                    let mut decode = test_live(pair().0);
                    decode.slot = 2;
                    decode.streaming = false;
                    decode.budget = 10;
                    let mut joining = vec![joiner];
                    let mut lives = vec![decode];
                    for (index, (start, end)) in
                        [(0usize, 64usize), (64, 128)].into_iter().enumerate()
                    {
                        let plan = work_plan(vec![planned_turn(1, start, end)], Vec::new(), false);
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
                            .expect("the plan turn launches");
                        if index == 0 {
                            let state = joining[0]
                                .prefill
                                .as_ref()
                                .expect("the second rung is staged");
                            assert!(
                                state.prearmed.is_none(),
                                "rank {rank}: a scripted replay has no delivery to arm"
                            );
                            assert_eq!(
                                crate::engram_delivery::prefill_lookahead_arm(
                                    state.whole_ladder
                                ),
                                crate::engram_delivery::PrefillLookahead::Deferred,
                                "rank {rank}: the chunk-stepped join takes the deferred arm"
                            );
                        }
                    }
                    let lane = lives
                        .iter()
                        .find(|lane| lane.slot == 1)
                        .expect("the joined lane completed into the live set");
                    assert!(lane.failure.is_none(), "rank {rank}: {:#?}", lane.failure);
                    results.lock().unwrap().push((lane.slot, lane.out.clone()));
                });
            }
        });
        let mut out = results.lock().unwrap().clone();
        out.sort_by_key(|(slot, _)| *slot);
        out
    };
    let out = run();
    assert_eq!(out.len(), RANKS);
    for (slot, tokens) in &out {
        assert_eq!(*slot, 1, "every rank ran the same physical lane");
        assert_eq!(
            tokens.as_slice(),
            &[11, 12],
            "the joined ladder published its own tokens"
        );
    }
}

/// The lookahead arm is taken on a whole-ladder run: four ranks each stage
/// the same two-rung ladder that runs to completion in one call,
/// `whole_ladder` stays true through it, and every rank arms the next rung.
/// The scripted tokens agree across the ranks.
///
/// A CPU replay has no CUDA delivery to copy rows, so the arm's device
/// half is pinned by the `engram_delivery` tests and by the GPU confirm in
/// `docs/564`; this test pins the decision the boot takes and rank
/// agreement on the published tokens.
#[test]
fn four_ranks_take_the_default_lookahead_on_a_whole_ladder() {
    const RANKS: usize = 4;
    let results = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let results = std::sync::Arc::clone(&results);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.rank = rank;
                {
                    let script = serving.scripted.as_mut().expect("a replay serving");
                    script.prefill_publications.push((0, 1, vec![11], 11));
                    script.prefill_publications.push((1, 1, vec![12], 12));
                }
                let mut lane = test_live(pair().0);
                lane.slot = 1;
                lane.streaming = false;
                lane.budget = 10;
                let state = pending_two_rung_ladder();
                assert!(state.whole_ladder, "rank {rank}: the ladder is whole");
                assert_eq!(
                    crate::engram_delivery::prefill_lookahead_arm(state.whole_ladder),
                    crate::engram_delivery::PrefillLookahead::Staged,
                    "rank {rank}: a whole ladder takes the staged arm"
                );
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving
                        .prefill_step(&mut lane)
                        .expect("the ladder runs without a device");
                    launches += 1;
                    assert!(
                        launches <= 2,
                        "rank {rank}: the ladder did not consume its rungs"
                    );
                }
                assert_eq!(launches, 2, "rank {rank}: both rungs launched");
                assert!(lane.failure.is_none(), "rank {rank}: {:#?}", lane.failure);
                results.lock().unwrap().push((lane.slot, lane.out.clone()));
            });
        }
    });
    let mut out = results.lock().unwrap().clone();
    out.sort_by_key(|(slot, _)| *slot);
    assert_eq!(out.len(), RANKS);
    for (slot, tokens) in &out {
        assert_eq!(*slot, 1, "every rank ran the same physical lane");
        assert_eq!(
            tokens.as_slice(),
            &[11, 12],
            "the whole ladder published its own tokens"
        );
    }
}

/// Four ranks stage one plan and execute its turns in the plan's order: a
/// 40 k-resident hit's suffix launches on the first boundary, the 400 k
/// giant is skipped there and takes the plan's turn on the next boundary.
/// The interesting property is not the policy (the pure planner tests
/// cover it) but that the plan is the launch list: every rank's
/// executed-turn trace and its resulting live set are identical, and no
/// rank derives a turn from its own cost table or cursor.
#[test]
fn four_ranks_execute_the_same_planned_prefill_turns() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let results: std::sync::Arc<
        std::sync::Mutex<Vec<(crate::launch_plan::StepPlan, Vec<i64>, Vec<i64>)>>,
    > = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let results = std::sync::Arc::clone(&results);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(world);
                serving.generation = GENERATION;
                let mut joining = Vec::new();
                for (slot, prompt_len, prefix_len, start, end) in [
                    (1i64, 45_000usize, 40_000usize, 40_000usize, 40_512usize),
                    (2i64, 400_000, 0, 0, 2_048),
                ] {
                    let mut lane = test_live(pair().0);
                    lane.slot = slot;
                    lane.streaming = false;
                    lane.ids = vec![7; prompt_len].into();
                    lane.resume.prefix_len = prefix_len;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(start, end)));
                    joining.push(lane);
                }
                let mut lives = vec![{
                    let mut lane = test_live(pair().0);
                    lane.slot = 3;
                    lane.streaming = false;
                    lane
                }];
                let pool = std::collections::BTreeSet::new();
                let mut first_error = None;

                let first = serving
                    .submit_step_plan(&lives, &joining, 1, false, &pool)
                    .expect("the first plan");
                let work = first.work.as_ref().expect("a prefill decision");
                assert_eq!(work.prefill.len(), 1, "only the hit fits the budget");
                assert_eq!(work.prefill[0].slot, 1);
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                    .expect("the hit's turn launches");
                assert_eq!(serving.prefill_turns, vec![1]);
                let mut live_slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                live_slots.sort_unstable();
                assert_eq!(live_slots, vec![1, 3]);
                assert_eq!(joining.len(), 1, "the giant is still prefilling");

                let second = serving
                    .submit_step_plan(&lives, &joining, 4, false, &pool)
                    .expect("the second plan");
                let work = second.work.as_ref().expect("a prefill decision");
                assert_eq!(work.prefill[0].slot, 2, "the giant's turn");
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                    .expect("the giant's turn launches");
                assert_eq!(serving.prefill_turns, vec![1, 2]);
                let mut live_slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                live_slots.sort_unstable();
                assert_eq!(live_slots, vec![1, 2, 3]);
                results.lock().unwrap().push((
                    (*second).clone(),
                    serving.prefill_turns.clone(),
                    live_slots,
                ));
            });
        }
    });
    let results = results.lock().unwrap();
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.0, results[0].0, "every rank receives the same plan");
        assert_eq!(row.1, results[0].1, "every rank launches the same turns");
        assert_eq!(row.2, results[0].2, "the same lanes go live");
    }
    assert_eq!(results[0].1, vec![1, 2]);
    assert_eq!(world.abort_reason(), None);
}

/// The off-boundary admission is a proposal: the next boundary's board
/// names the key, and only then is the staged lane committed. The reserved
/// slot is the lane's, and the synchronous admission path did not run.
#[test]
fn a_prepared_join_is_committed_only_when_the_board_names_it() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let slot = pre_admit_join(&mut serving, &body);
    assert_eq!(serving.metrics.session_admission_misses, 1);

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the prepared commit");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(serving.prepared_joins.is_empty(), "the proposal committed");
    assert_eq!(lives.len() + joining.len(), 1);
    let lane = lives
        .first()
        .or_else(|| joining.first())
        .expect("the committed lane");
    assert_eq!(lane.slot, slot, "the reserved slot is the lane's");
}

/// A proposal whose reserved slot is taken by a synchronous admission is
/// not a decision: the boundary drops it and admits the same request
/// through the ordinary path with a different slot.
#[test]
fn a_prepared_join_whose_slot_was_taken_falls_back_to_synchronous_admission() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let reserved = pre_admit_join(&mut serving, &body);

    // A live lane took the prepared slot between the two boundaries.
    let (server, _client) = pair();
    let mut squatter = test_live(server);
    squatter.slot = reserved;
    let mut lives = vec![squatter];

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the fallback admission");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(serving.prepared_joins.is_empty());
    assert_eq!(
        lives.len() + joining.len(),
        2,
        "the squatter and the fallback lane"
    );
    let join = lives
        .iter()
        .chain(joining.iter())
        .find(|lane| lane.slot != reserved)
        .expect("the fallback lane took another slot");
    assert_ne!(
        join.slot, reserved,
        "the proposal did not reuse a taken slot"
    );
}

/// A proposal's prebuilt first rung is copied into its physical slot's
/// rows (`page_tables` and `request_state_rows` at `slot * row`; a partial
/// `row_slot_ids` row in the shared compact row). The slot is not reserved,
/// so a lane admitted into it between the proposal and the commit stages
/// its own rows there; when it has left again, the slot is free and next
/// again, so the commit's "is the slot free and next" checks pass and the
/// stale rung would launch against that lane's rows.
///
/// The commit compares the slot's admission epoch with the one the
/// proposal's own admission was issued: a changed epoch discards the rung
/// and admits the request through the same synchronous path the taken-slot
/// case uses, so every rank still admits the lane the board named.
#[test]
fn a_prepared_join_whose_slot_was_reused_falls_back_to_synchronous_admission() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let reserved = pre_admit_join(&mut serving, &body);
    let proposal_generation = match &serving.prepared_joins[0].outcome {
        PreparedOutcome::Lane(lane) => lane.resume.generation,
        _ => panic!("a pooled proposal stages a lane"),
    };

    // A second lane is admitted into the proposal's slot and finishes
    // before the commit. It stages its own page table and state row at
    // `slot * row`, which is what the proposal copied at prebuild.
    let (server, _client) = pair();
    let attempt = serving
        .admit_one_attempt(
            server.stream,
            "POST",
            "/v1/chat/completions",
            &body,
            "",
            reserved as usize,
            &mut [],
            RefusalReply::Deferred,
            true,
            false,
            None,
        )
        .expect("the second lane admits");
    let AdmissionAttempt::Lane(mut squatter) = attempt else {
        panic!("the second lane must be admitted into the proposal's slot");
    };
    assert_eq!(squatter.slot, reserved, "the squatter took the slot");
    assert!(
        squatter.resume.generation > proposal_generation,
        "the reuse advances the slot's admission epoch"
    );
    serving.prefix_abandon(
        squatter.prefix_ticket.take(),
        squatter.resume.prefix_slot,
        squatter.resume.snapshot_slot,
    );
    serving.release_lane_pages(&mut squatter);
    drop(squatter);
    assert!(
        free_slot_for_lanes(&[], serving.max_batch) == Some(reserved as usize),
        "the slot is free and next again: only the epoch remembers the reuse"
    );

    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the join is announced"
    );

    let mut held = std::collections::VecDeque::new();
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the fallback admission");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1);
    assert!(
        serving.prepared_joins.is_empty(),
        "the stale rung is dropped"
    );
    assert_eq!(lives.len() + joining.len(), 1, "the fallback lane");
    let join = lives
        .first()
        .or_else(|| joining.first())
        .expect("the admitted lane");
    assert_eq!(join.slot, reserved, "the slot is free, so it is picked");
    assert!(
        join.resume.generation > proposal_generation,
        "the lane is a fresh admission, not the prebuilt proposal"
    );
}

/// A client that disconnects after its lane was prepared leaves a canceled
/// proposal behind. The stale-boundary seam must return that proposal's
/// prefix ticket, cache pin and snapshot row through the same release a
/// canceled held job uses; dropping the lane leaks all three (review 3537,
/// blocker 1).
#[test]
fn a_canceled_prepared_join_releases_its_prefix_and_snapshot() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let world = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    world.enter_wave(0, 1).expect("rank enters");
    world.set_live(0, 1);
    assert!(world.announce_join(2, 1, &[false]), "the join is announced");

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
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &world);
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    let (snapshot_slot, prefix_slot) = match &serving.prepared_joins[0].outcome {
        PreparedOutcome::Lane(lane) => (lane.resume.snapshot_slot, lane.resume.prefix_slot),
        _ => panic!("a pooled proposal stages a lane"),
    };
    assert!(
        serving.reserved_snapshots.contains(&snapshot_slot),
        "the proposal reserved its snapshot row"
    );

    // The client disconnects while the lane waits: the board records the
    // cancellation but deliberately records no refusal.
    let key = crate::continuous::LaneKey::new(2, 0);
    world.cancel(key);
    assert!(world.is_canceled(key));
    assert!(
        world.refusal(key).is_none(),
        "a cancellation is not a refusal"
    );

    // A lagging rank reaches the boundary at an old step: the world has
    // consumed generation 5, so step 0 is stale.
    let local = std::collections::BTreeSet::new();
    world
        .boundary(0, 5, serving.max_batch, &local, Default::default())
        .expect("the world advances");
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the stale boundary");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert!(
        serving.prepared_joins.is_empty(),
        "the canceled proposal is released"
    );
    assert!(
        !serving.reserved_snapshots.contains(&snapshot_slot),
        "its snapshot row returns"
    );
    assert!(
        !serving
            .cached
            .iter()
            .any(|entry| entry.slot == prefix_slot && entry.in_use),
        "its prefix pin returns"
    );
    assert!(held.is_empty(), "no answer is queued for a gone client");
}

/// A buffered cohort's refused prepared join must answer that lane on its
/// own socket. A prepared lane's connection is deferred, and the stale
/// boundary's refusal was only written into that buffer: the socket then
/// closed with zero bytes, so the front read an empty rank answer for a
/// lane it did not record as canceled. Every retired proposal answers with
/// a status instead, and the sibling lane of the same refused cohort is
/// answered once on its own socket (review 3641, blocker 1).
#[test]
fn a_refused_prepared_join_answers_its_lane_in_a_buffered_cohort() {
    const PAGE: usize = 16;
    // A buffered (non-streaming) chat cohort: `stream: false` is the
    // default framing, and it is the shape whose lane answer is a whole
    // HTTP response rather than an SSE stream.
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello ".repeat(24)}],
        "max_tokens": 8,
        "stream": false
    }))
    .expect("request body");
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let world = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    world
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    world.enter_wave(0, 1).expect("rank enters");
    world.set_live(0, 1);
    assert!(
        world.announce_join(2, 2, &[false, false]),
        "a two-lane join is announced"
    );

    // Lane 0 is prepared off the boundary; lane 1 stays in the held queue.
    // Both clients stay bound: the assertion is the bytes each receives.
    let (server0, client0) = pair();
    let (server1, client1) = pair();
    let job = |stream, lane: usize| Job {
        stream,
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
    let mut held = std::collections::VecDeque::from([job(server0.stream, 0)]);
    held.push_back(job(server1.stream, 1));
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &world);
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    assert_eq!(
        serving.prepared_joins[0].key,
        crate::continuous::LaneKey::new(2, 0),
        "lane 0 is the prepared proposal"
    );
    assert_eq!(held.len(), 1, "lane 1 is still held");
    assert_eq!(held[0].wave.expect("a wave tag").lane, 1);

    // The world moves past generation 5 without naming the join, so the
    // boundary at step 0 is stale and settles the announced cohort with a
    // typed refusal for every ready lane.
    let local = std::collections::BTreeSet::new();
    world
        .boundary(0, 5, serving.max_batch, &local, Default::default())
        .expect("the world advances");
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the stale boundary");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 0, "a refused cohort admits nothing");
    assert!(serving.prepared_joins.is_empty(), "the proposal is retired");
    assert!(held.is_empty(), "the refused held lane is answered");
    assert!(
        world
            .refusal(crate::continuous::LaneKey::new(2, 0))
            .is_some_and(|reason| reason.contains("admission boundary moved past this join")),
        "the world recorded a typed refusal for the prepared lane"
    );
    assert!(
        world.aborted_reason().is_none(),
        "one refused lane must not end the world"
    );
    assert_eq!(
        serving.metrics.errors, 2,
        "each refused lane is answered exactly once"
    );
    for (client, label) in [(client0, "prepared"), (client1, "held")] {
        let reply = read_reply(client);
        assert_eq!(
            reply.matches("HTTP/1.1").count(),
            1,
            "{label}: one status line, not a silent close and not two replies: {reply:?}"
        );
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 500"),
            "{label}: the refusal is on the wire: {reply:?}"
        );
        assert_eq!(
            json_body(&reply)["error"]["code"],
            "internal_error",
            "{label}: the typed failure body"
        );
    }
}

/// A prepared first rung is launched at a later plan, after other launches
/// have selected their own completion frame and submission sequence. The
/// two reserved words must therefore be copied at the launch, not at
/// prebuild: a stale `frame_index` makes the graph publish the init/restore
/// row into a frame the host is not reading, and the state-transfer read
/// then finds a row no request wrote (`generation 0 is not positive`,
/// #570). A write that spans a whole shared buffer is the same class —
/// `live_rows`, the one-lane submission arrays and the command rows — while
/// a partial write into a lane-scoped buffer stays prebuilt.
#[test]
fn a_prepared_first_rung_defers_launch_wide_words_to_its_launch() {
    let buffer = |name: &str, capacity: u64| ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: "int64".to_string(),
        shape: Vec::new(),
        device: None,
        offset: None,
        arena_selector: None,
    };
    let plan = ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 32,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            // Deliberately larger than the selector write: the name rule,
            // not the whole-buffer rule, must defer these two.
            buffer("frame_index", 8),
            buffer("submission_sequence", 16),
            buffer("live_rows", 4),
            buffer("state_command", 64),
            buffer("sampling_grammar_mask", 64),
            buffer("prompt_tokens", 64),
            buffer("page_tables", 64),
            buffer("row_slot_ids", 64),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    let write = |name: &str, len: usize| ember_core::frame::FrameWrite {
        launch: 0,
        buffer: name.to_string(),
        offset: 0,
        alloc: None,
        data: None,
        len,
        addr: 0,
        synchronous: false,
        stream: None,
    };
    for (name, len) in [
        ("frame_index", 4),
        ("submission_sequence", 8),
        ("live_rows", 4),
        ("state_command", 8),
        ("sampling_grammar_mask", 8),
        ("row_slot_ids", 64),
    ] {
        assert!(
            prebuild_defers(&plan, &write(name, len)),
            "{name} must be copied at the launch, not at prebuild"
        );
    }
    for (name, len) in [
        ("prompt_tokens", 8),
        ("page_tables", 8),
        ("row_slot_ids", 8),
    ] {
        assert!(
            !prebuild_defers(&plan, &write(name, len)),
            "{name} is a partial lane row and safe to copy at prebuild"
        );
    }
}

/// A proposal the board never names is returned to the held queue before
/// its page lease or snapshot row can pin a later wave.
#[test]
fn a_prepared_join_that_never_commits_is_requeued_after_its_age() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    let _slot = pre_admit_join(&mut serving, &body);
    assert_eq!(serving.prepared_joins.len(), 1);
    let mut held = std::collections::VecDeque::new();
    serving.expire_prepared_joins(&mut held, 7);
    assert_eq!(serving.prepared_joins.len(), 1, "young proposals stay");
    serving.expire_prepared_joins(&mut held, 8);
    assert!(
        serving.prepared_joins.is_empty(),
        "the eighth boundary ages the proposal out"
    );
    assert_eq!(held.len(), 1, "the original request is held again");
    assert_eq!(held[0].wave.expect("the wave tag").id, 2);
}

/// Four ranks prepare the same join off the boundary. The board is still
/// the admission: every rank commits the proposal it holds, every plan is
/// identical, and no rank's preparation changes the lane set.
#[test]
fn four_ranks_commit_the_same_prepared_join() {
    const RANKS: usize = 4;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.max_batch = 3;
                    serving.kv_pool = Some(ember_core::PagePool::new(256));
                    serving.join_preadmit = true;
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = 2;
                    let slot = pre_admit_join(&mut serving, &body);
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    ready.wait();
                    ready.wait();
                    let mut held = std::collections::VecDeque::new();
                    let mut lives = Vec::new();
                    let mut joining = Vec::new();
                    let mut deferred = DeferredWave::default();
                    let ctx = WaveAdmissionContext {
                        admission: &admission,
                        rank,
                        wave: 2,
                    };
                    let mut step = 0u64;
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
                            &mut step,
                            &mut admitted_here,
                            &mut oldest_admitted,
                            &mut first_error,
                        )
                        .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(admitted_here, 1, "rank {rank}: one join");
                    assert!(serving.prepared_joins.is_empty(), "rank {rank}");
                    assert_eq!(
                        lives.len() + joining.len(),
                        1,
                        "rank {rank}: the prepared lane"
                    );
                    let lane = lives
                        .first()
                        .or_else(|| joining.first())
                        .expect("the prepared lane");
                    assert_eq!(lane.slot, slot, "rank {rank}: its own slot");
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the boundary plan");
                    (rank, (*plan).clone(), lane.slot)
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.1, results[0].1, "rank {}: the same plan", row.0);
        assert_eq!(
            row.2, results[0].2,
            "rank {}: the same prepared slot",
            row.0
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// One rank prepares the join and its peers admit it synchronously at the
/// boundary. Preparation is rank-local; membership is not. The four plans
/// and lane sets still agree.
#[test]
fn one_ranks_preparation_does_not_change_the_worlds_join() {
    const RANKS: usize = 4;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.max_batch = 3;
                    serving.kv_pool = Some(ember_core::PagePool::new(256));
                    serving.join_preadmit = true;
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = 2;
                    let prepared_slot = (rank == 0).then(|| pre_admit_join(&mut serving, &body));
                    let (server, _client) = pair();
                    let mut held = std::collections::VecDeque::from([Job {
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
                            lane: 0,
                            lanes: 1,
                        }),
                        wave_checked: true,
                        permit: None,
                    }]);
                    if rank == 0 {
                        held.clear();
                    }
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    ready.wait();
                    ready.wait();
                    let mut lives = Vec::new();
                    let mut joining = Vec::new();
                    let mut deferred = DeferredWave::default();
                    let ctx = WaveAdmissionContext {
                        admission: &admission,
                        rank,
                        wave: 2,
                    };
                    let mut step = 0u64;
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
                            &mut step,
                            &mut admitted_here,
                            &mut oldest_admitted,
                            &mut first_error,
                        )
                        .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(admitted_here, 1, "rank {rank}: one join");
                    assert!(serving.prepared_joins.is_empty(), "rank {rank}");
                    assert_eq!(lives.len() + joining.len(), 1, "rank {rank}: one lane");
                    let lane = lives
                        .first()
                        .or_else(|| joining.first())
                        .expect("the admitted lane");
                    if let Some(slot) = prepared_slot {
                        assert_eq!(lane.slot, slot, "rank 0 commits its proposal");
                    }
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the boundary plan");
                    (rank, (*plan).clone(), lane.slot)
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for row in results.iter().skip(1) {
        assert_eq!(row.1, results[0].1, "rank {}: the same plan", row.0);
        assert_eq!(row.2, results[0].2, "rank {}: the same slot", row.0);
    }
    assert_eq!(plan_world.abort_reason(), None);
}
