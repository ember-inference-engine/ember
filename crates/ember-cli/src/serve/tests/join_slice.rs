//! A joiner's slice on the serving path: several consecutive rungs of one
//! ladder in one boundary (`Serving::prefill_joiner_turns`).
use super::join::{planned_turn, work_plan};
use super::*;

/// One 64-token rung over `[start, start + 64)` that samples nothing, so a
/// CPU replay advances it without device work.
fn rung(start: usize, sequence: i64) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        bytes: 64,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: start,
        prompt_end: start + 64,
        frame: 0,
        sequence,
        boundary: None,
    }
}

/// A stored ladder of two rungs, `[0, 64)` and `[64, 128)`.
fn two_rung_ladder() -> PrefillState {
    let mut state = pending_prefill_ladder(0, 64);
    state.reports.push(rung(64, 2));
    state
}

/// A joining lane on `slot` that staged [`two_rung_ladder`].
fn joiner(slot: i64) -> Live {
    let mut lane = test_live(pair().0);
    lane.slot = slot;
    lane.streaming = false;
    lane.ids = vec![7; 128].into();
    lane.prefill = Some(Box::new(two_rung_ladder()));
    lane
}

fn slots(lanes: &[Live]) -> Vec<i64> {
    let mut slots: Vec<i64> = lanes.iter().map(|lane| lane.slot).collect();
    slots.sort_unstable();
    slots
}

/// A plan that orders both rungs of one ladder launches both in this boundary.
/// The lane then waits in `joining`: the slice ran behind the plan that
/// ordered it, so only the next plan can say the world agrees the ladder
/// ended. That plan's `ready` adopts it.
#[test]
fn a_sliced_ladder_runs_in_one_boundary_and_is_adopted_by_the_next_plan() {
    let mut serving = replay_serving(false, &[], false);
    let mut joining = vec![joiner(3)];
    let mut lives = vec![test_live(pair().0)];
    let mut first_error = None;
    let slice = work_plan(
        vec![planned_turn(3, 0, 64), planned_turn(3, 64, 128)],
        Vec::new(),
        false,
    );
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &slice, &mut first_error)
        .expect("both planned rungs launch");
    assert_eq!(serving.prefill_turns, vec![3, 3], "two launches, one lane");
    assert_eq!(slots(&joining), vec![3], "the lane waits for the next plan");
    assert!(
        joining[0].prefill.is_none(),
        "the slice finished the ladder"
    );
    assert_eq!(lives.len(), 1, "no lane decodes before the world agrees");

    let ready = work_plan(Vec::new(), vec![3], false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &ready, &mut first_error)
        .expect("the next plan adopts the lane");
    assert!(joining.is_empty());
    assert_eq!(lives.len(), 2, "the sliced lane decodes from this boundary");
    assert_eq!(serving.prefill_turns, vec![3, 3], "no rung launched twice");
    assert!(first_error.is_none(), "{first_error:#?}");
}

/// A slice that does not end the ladder leaves the lane as any rung does:
/// joining, staged at the rung behind the slice, and off the staged lookahead.
#[test]
fn a_slice_that_does_not_end_the_ladder_leaves_the_next_rung_staged() {
    let mut serving = replay_serving(false, &[], false);
    let mut lane = joiner(3);
    lane.prefill
        .as_mut()
        .expect("staged")
        .reports
        .push(rung(128, 3));
    let mut joining = vec![lane];
    let mut lives = vec![test_live(pair().0)];
    let slice = work_plan(
        vec![planned_turn(3, 0, 64), planned_turn(3, 64, 128)],
        Vec::new(),
        false,
    );
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &slice, &mut None)
        .expect("both planned rungs launch");
    let state = joining[0].prefill.as_ref().expect("one rung is left");
    assert_eq!(state.next, 2, "the slice advanced exactly its two rungs");
    assert!(!state.whole_ladder, "a slice is not a whole-ladder run");
    assert_eq!(lives.len(), 1);
}

/// A rank that decides alone can end or re-stage a ladder inside its slice (a
/// refused state transfer). The slice's later turn then names a window the
/// rank no longer stages: the slice ends there, and the next plan prices what
/// is staged now. The lane's first turn is still checked against the plan.
#[test]
fn a_lone_rank_ends_a_slice_whose_ladder_moved() {
    let mut serving = replay_serving(false, &[], false);
    let mut joining = vec![joiner(3)];
    let mut lives = vec![test_live(pair().0)];
    let moved = work_plan(
        vec![planned_turn(3, 0, 64), planned_turn(3, 96, 128)],
        Vec::new(),
        false,
    );
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &moved, &mut None)
        .expect("the slice ends at the rung that moved");
    assert_eq!(serving.prefill_turns, vec![3], "only the staged rung ran");
    let state = joining[0].prefill.as_ref().expect("the ladder is live");
    assert_eq!(state.next, 1);

    let mut serving = replay_serving(false, &[], false);
    let mut joining = vec![joiner(3)];
    let first = work_plan(vec![planned_turn(3, 32, 64)], Vec::new(), false);
    let error = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut None)
        .expect_err("a lane's first turn must be the rung it staged");
    assert!(
        error.to_string().contains("plans prefill window"),
        "{error:#}"
    );
    assert!(serving.prefill_turns.is_empty(), "nothing launched");
}

/// Four ranks plan a two-rung ladder beside one decoding lane. The plan is
/// the slice (both rungs fit the stall), every rank launches the same two
/// turns and keeps the lane joining, and the second plan names it ready on
/// every rank.
#[test]
fn four_ranks_run_the_same_slice_and_adopt_the_lane_on_the_next_plan() {
    const RANKS: usize = 4;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let results = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let results = &results;
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(world);
                serving.generation = 9;
                let mut joining = vec![joiner(1)];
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
                let turns: Vec<(i64, usize, usize)> = work
                    .prefill
                    .iter()
                    .map(|turn| (turn.slot, turn.start, turn.end))
                    .collect();
                assert_eq!(turns, vec![(1, 0, 64), (1, 64, 128)], "{work:?}");
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                    .expect("the slice launches");
                assert_eq!(slots(&joining), vec![1], "the lane waits for the world");
                assert_eq!(slots(&lives), vec![3]);

                let second = serving
                    .submit_step_plan(&lives, &joining, 2, false, &pool)
                    .expect("the second plan");
                let work = second.work.as_ref().expect("a prefill decision");
                assert!(work.prefill.is_empty(), "{work:?}");
                assert_eq!(work.ready, vec![1], "{work:?}");
                serving
                    .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                    .expect("the ready lane is adopted");
                assert!(joining.is_empty());
                assert!(first_error.is_none(), "{first_error:#?}");
                results
                    .lock()
                    .unwrap()
                    .push((serving.prefill_turns.clone(), slots(&lives)));
            });
        }
    });
    let results = results.into_inner().unwrap();
    assert_eq!(results.len(), RANKS);
    for row in &results {
        assert_eq!(row, &(vec![1, 1], vec![1, 3]), "every rank ran the slice");
    }
    assert_eq!(world.abort_reason(), None);
}

/// Across ranks a ladder stays lockstep inside a slice, so a later turn that
/// names a window other than the rung this rank still stages is the same
/// typed failure as a first turn: skipping it here would leave the peers one
/// rung ahead. (A ladder with no rung left is the other case, below.)
#[test]
fn a_world_rank_fails_a_slice_turn_it_did_not_stage() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.test_world = Some(world);
    let mut joining = vec![joiner(3)];
    let mut lives = vec![test_live(pair().0)];
    let moved = work_plan(
        vec![planned_turn(3, 0, 64), planned_turn(3, 96, 128)],
        Vec::new(),
        false,
    );
    let error = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &moved, &mut None)
        .expect_err("a world rank does not end a slice alone");
    assert!(
        error.to_string().contains("plans prefill window"),
        "{error:#}"
    );
}

/// The zero-width checkpoint rung a stored ladder keeps behind its sampling
/// tail (`["init1", "prefill128", "snapshot1"]`).
fn trailing_snapshot(at: usize, sequence: i64) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: "snapshot1".to_string(),
        bytes: 0,
        prompt_end: at,
        boundary: Some(at),
        ..rung(at, sequence)
    }
}

/// [`rung`], sampling: a replay with no scripted publication reads it as the
/// sampler's fail-closed return.
fn silent_tail(start: usize, sequence: i64) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        sample: true,
        ..rung(start, sequence)
    }
}

/// A lane on slot 3 answering on `conn`, staged with `reports`, whose sampler
/// will publish nothing. With a grammar that completes the lane (`stop`);
/// without one it is the lane's own typed failure.
fn silent_lane(conn: NetConn, grammar: bool, reports: Vec<crate::contract_stage::Report>) -> Live {
    let mut lane = if grammar {
        let mut lane = super::native::grammar_prefill_lane();
        lane.sink = LaneSink::new(conn).at_slot(3);
        lane
    } else {
        test_live(conn)
    };
    lane.slot = 3;
    lane.streaming = false;
    lane.pending = -1;
    lane.generated = 0;
    lane.ids = vec![7; reports.last().map_or(0, |report| report.prompt_end)].into();
    let mut state = pending_prefill_ladder(0, 64);
    state.reports = reports;
    lane.prefill = Some(Box::new(state));
    lane
}

/// A replay rank; `world` makes it one of four.
fn rank(world: bool) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    if world {
        serving.world = true;
        serving.test_world = Some(
            crate::rank_group::RankWorld::with_gate_timeout(
                vec![0, 1, 2, 3],
                Duration::from_secs(5),
            )
            .expect("a four-rank test world"),
        );
    }
    serving
}

/// A ladder can end at its sampling rung with the checkpoint rung still
/// planned: the rung completes the lane's grammar, or publishes nothing and
/// fails the lane by name. That is the lane's own outcome on every rank (the
/// drained path stops there too), not a moved window: the slice ends and the
/// sibling behind it keeps its turn. A single-rank boot answers the lane as
/// on a boundary that planned the tail alone. A world rank does not answer a
/// lane-local failure at the seam: the next step plan is the only
/// rank-independent terminal, so the lane waits in `joining` (the grammar
/// completion is not a failure and still answers here). A world rank used to
/// fail the whole boundary here ("plans prefill window [64, 64) but this rank
/// staged None").
#[test]
fn a_ladder_that_ends_inside_its_slice_ends_the_slice_on_every_rank() {
    for world in [false, true] {
        for grammar in [true, false] {
            let case = format!("world={world} grammar={grammar}");
            let mut serving = rank(world);
            let (server, mut client) = pair();
            let ladder = vec![silent_tail(0, 1), trailing_snapshot(64, 2)];
            let mut sibling = joiner(5);
            sibling.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
            let mut joining = vec![silent_lane(server, grammar, ladder), sibling];
            let mut lives = vec![test_live(pair().0)];
            let mut first_error = None;
            let slice = work_plan(
                vec![
                    planned_turn(3, 0, 64),
                    planned_turn(3, 64, 64),
                    planned_turn(5, 0, 64),
                ],
                Vec::new(),
                false,
            );
            serving
                .prefill_joiner_turns(&mut joining, &mut lives, &slice, &mut first_error)
                .unwrap_or_else(|error| panic!("{case}: the boundary survives: {error:#}"));
            assert_eq!(
                serving.prefill_turns,
                vec![3, 5],
                "{case}: the checkpoint rung behind the ended ladder does not launch"
            );
            if world && !grammar {
                // The plan that names the terminal for this lane has not run
                // yet; the seam answers nothing and the sibling keeps its
                // turn.
                assert_eq!(slots(&joining), vec![3], "{case}: the lane waits");
                assert_eq!(slots(&lives), vec![0, 5], "{case}: the sibling decodes");
                assert_no_bytes(&mut client);
                continue;
            }
            assert!(joining.is_empty(), "{case}: {:?}", slots(&joining));
            assert_eq!(slots(&lives), vec![0, 5], "{case}: the sibling decodes");
            let reply = read_reply(client);
            if grammar {
                assert!(reply.starts_with("HTTP/1.1 200"), "{case}: {reply:?}");
                assert_eq!(
                    json_body(&reply)["choices"][0]["finish_reason"],
                    "stop",
                    "{case}"
                );
            } else {
                assert!(reply.starts_with("HTTP/1.1 500"), "{case}: {reply:?}");
                assert_eq!(
                    json_body(&reply)["error"]["code"],
                    "sampling_no_publication",
                    "{case}"
                );
            }
        }
    }
}

/// The same ending behind an earlier rung of the slice: two rungs launched in
/// this boundary, so the lane waits in `joining` as any sliced ladder does and
/// the next plan's `ready` answers it.
#[test]
fn a_world_rank_answers_a_ladder_that_ended_mid_slice_on_the_next_plan() {
    let mut serving = rank(true);
    let (server, client) = pair();
    let ladder = vec![rung(0, 1), silent_tail(64, 2), trailing_snapshot(128, 3)];
    let mut joining = vec![silent_lane(server, true, ladder)];
    let mut lives = vec![test_live(pair().0)];
    let mut first_error = None;
    let slice = work_plan(
        vec![
            planned_turn(3, 0, 64),
            planned_turn(3, 64, 128),
            planned_turn(3, 128, 128),
        ],
        Vec::new(),
        false,
    );
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &slice, &mut first_error)
        .expect("the slice ends at the rung that completed the grammar");
    assert_eq!(serving.prefill_turns, vec![3, 3]);
    assert_eq!(slots(&joining), vec![3], "the lane waits for the next plan");
    assert!(joining[0].prefill.is_none() && joining[0].done);

    let ready = work_plan(Vec::new(), vec![3], false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &ready, &mut first_error)
        .expect("the next plan answers the lane");
    assert!(joining.is_empty());
    assert_eq!(lives.len(), 1, "a completed lane never decodes");
    assert_eq!(
        serving.prefill_turns,
        vec![3, 3],
        "no rung launched after it"
    );
    assert!(first_error.is_none(), "{first_error:#?}");
    let reply = read_reply(client);
    assert_eq!(json_body(&reply)["choices"][0]["finish_reason"], "stop");
}

/// Four ranks plan an MTP joiner's three-rung ladder beside one decoding lane,
/// boundary by boundary, until the lane decodes. Every rank reports the same
/// following rungs, the first plan orders the whole ladder as one slice, the
/// sidecar installs at the first boundary, and the next plan adopts the lane.
/// Every rank runs the same turns.
#[test]
fn four_ranks_slice_an_mtp_join() {
    const RANKS: usize = 4;
    let run = || {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(5),
        )
        .expect("a four-rank test world");
        let results = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let world = Arc::clone(&world);
                let results = &results;
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.contracts.model.vocabulary = 248_320;
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);
                    serving.generation = 9;
                    let mut joiner = test_live(pair().0);
                    joiner.slot = 1;
                    joiner.streaming = false;
                    joiner.budget = 4;
                    joiner.ids = vec![7; 64].into();
                    joiner.mtp_prefill = Some(Box::new(mtp_chunked_ladder(64, 0, 1, 1, 0, 64, 3)));
                    let mut joining = vec![joiner];
                    let mut lives = vec![{
                        let mut lane = test_live(pair().0);
                        lane.slot = 3;
                        lane.streaming = false;
                        lane
                    }];
                    let pool = std::collections::BTreeSet::new();
                    let mut first_error = None;
                    let mut turns = Vec::new();
                    let mut installed = None;
                    let mut boundary = 0;
                    while !joining.is_empty() {
                        boundary += 1;
                        assert!(boundary <= 4, "rank {rank}: the join never landed");
                        let plan = serving
                            .submit_step_plan(&lives, &joining, boundary, false, &pool)
                            .expect("the step plan");
                        let work = plan.work.as_ref().expect("a prefill decision");
                        turns.push(
                            work.prefill
                                .iter()
                                .map(|turn| (turn.start, turn.end))
                                .collect::<Vec<_>>(),
                        );
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                            .expect("the planned turns launch");
                        let staged = joining
                            .iter()
                            .find(|lane| lane.slot == 1)
                            .is_some_and(|lane| lane.mtp_prefill.is_some());
                        if installed.is_none() && !staged {
                            installed = Some(boundary);
                        }
                    }
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(slots(&lives), vec![1, 3], "rank {rank}: the joiner decodes");
                    let lane = lives.iter().find(|lane| lane.slot == 1).expect("joined");
                    assert!(lane.mtp.is_some(), "rank {rank}: the sidecar installed");
                    results.lock().unwrap().push((turns, installed, boundary));
                });
            }
        });
        assert_eq!(world.abort_reason(), None);
        let results = results.into_inner().unwrap();
        assert_eq!(results.len(), RANKS);
        assert!(
            results.iter().all(|row| row == &results[0]),
            "every rank ran the same turns: {results:?}"
        );
        results[0].clone()
    };
    let rungs = [(0, 22), (22, 44), (44, 64)];
    assert_eq!(
        run(),
        (vec![rungs.to_vec(), Vec::new()], Some(1), 2),
        "the ladder is one slice and the next plan adopts the lane"
    );
}

/// A deferred host return deliberately stages no ladder until the all-ready
/// plan promotes it. The boundary's split is the last guard that could route
/// it to the decode set: it must stay a joiner through admission, promotion,
/// restage and a stale resync, because a row with no restored bytes cannot
/// launch.
#[test]
fn a_pending_host_return_splits_into_joining_never_decode() {
    let mut lane = test_live(pair().0);
    lane.slot = 1;
    lane.resume.prefix_len = 128;
    lane.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
    lane.resume.snapshot_slot = HOST_RETURN_PENDING_SLOT;
    lane.host_origin = Some([7; 32]);
    assert!(lane.host_return_pending());
    assert!(lane.prefill.is_none() && lane.mtp_prefill.is_none());
    let mut lives = vec![lane];
    let mut joining = Vec::new();
    Serving::split_joining(&mut lives, &mut joining);
    assert!(lives.is_empty(), "a deferred return entered the decode set");
    assert_eq!(joining.len(), 1);
    assert!(joining[0].host_return_pending());
    assert_eq!(joining[0].resume.prefix_len, 128);

    // A promoted return carries a staged ladder and is still a joiner; so is
    // a restaged miss ladder. Neither is a decode lane before its plan.
    let mut promoted = test_live(pair().0);
    promoted.slot = 2;
    promoted.prefill = Some(Box::new(two_rung_ladder()));
    let restaged = joiner(3);
    let mut lives = vec![promoted, restaged];
    let mut joining = Vec::new();
    Serving::split_joining(&mut lives, &mut joining);
    assert!(lives.is_empty());
    assert_eq!(slots(&joining), vec![2, 3]);
}

#[test]
fn split_joining_fast_paths_preserve_exact_order() {
    let ordered = |lanes: &[Live]| -> Vec<i64> { lanes.iter().map(|lane| lane.slot).collect() };
    let mk_decode = |slot: i64| {
        let mut l = test_live(pair().0);
        l.slot = slot;
        l
    };

    // All-decoding steady state: zero moves, preserves order and existing joiners.
    let mut lives = vec![mk_decode(0), mk_decode(1), mk_decode(2)];
    let mut joining = vec![joiner(9)];
    Serving::split_joining(&mut lives, &mut joining);
    assert_eq!(ordered(&lives), vec![0, 1, 2]);
    assert_eq!(ordered(&joining), vec![9]);

    // Tail-only joiners: drained in order after existing joiners.
    let mut lives = vec![mk_decode(0), mk_decode(1), joiner(2), joiner(3)];
    let mut joining = vec![joiner(9)];
    Serving::split_joining(&mut lives, &mut joining);
    assert_eq!(ordered(&lives), vec![0, 1]);
    assert_eq!(ordered(&joining), vec![9, 2, 3]);

    // Interleaved joiners: both decoding and joining retain exact relative order.
    let mut lives = vec![
        joiner(0),
        mk_decode(1),
        joiner(2),
        mk_decode(3),
        joiner(4),
        mk_decode(5),
    ];
    let mut joining = vec![joiner(9)];
    Serving::split_joining(&mut lives, &mut joining);
    assert_eq!(ordered(&lives), vec![1, 3, 5]);
    assert_eq!(ordered(&joining), vec![9, 0, 2, 4]);
}
