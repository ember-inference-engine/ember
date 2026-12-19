use super::{RankWorld, SpecSampler, MAX_WAVE_FAILURES};
use ember_cuda::{BatchFingerprint, LaunchGateError, LaunchIdentity};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[test]
fn dp_ep_homogeneous_spec_needs_a_world_wide_pending_only_cover() {
    use super::{decide_dp_ep_step, DpEpRankStepReport};

    let rank = |lanes, batch| DpEpRankStepReport {
        spec_lanes: lanes,
        spec_graph: Some(format!("speculative{batch}x4")),
        spec_batch: batch,
        spec_width: 4,
        spec_packed: 4 * batch,
        spec_width_one_graph: Some(format!("speculative{batch}x1")),
        pending_only_batch: batch,
        ..Default::default()
    };
    let mut reports = [rank(2, 2), rank(1, 1), Default::default()];
    let pending = decide_dp_ep_step(&reports);
    assert_eq!(pending.graph, "speculative2x1");
    assert_eq!(pending.local_live_tokens, [2, 1, 0]);

    reports[1].pending_only_batch = 0;
    assert_eq!(decide_dp_ep_step(&reports).graph, "speculative2x4");
    reports[1].pending_only_batch = 1;
    reports[0].spec_lanes = 3;
    assert_eq!(decide_dp_ep_step(&reports).graph, "speculative2x4");
}

#[test]
fn dp_ep_dense_wait_behind_a_width_one_spec_step_is_served_next_step() {
    use super::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};

    // Rank 1 has one ready dense lane that a heterogeneous width-one
    // speculative step left unserved; rank 0 also has spec work. The wait
    // must turn the next world step into the due dense decode, not another
    // speculative step.
    let mut reports = [
        DpEpRankStepReport {
            spec_lanes: 2,
            spec_graph: Some("packed-speculative2x8-drafts7-tokens16".to_string()),
            spec_batch: 2,
            spec_width: 8,
            spec_packed: 16,
            spec_width_one_graph: Some("speculative2x1".to_string()),
            pending_only_batch: 0,
            ..Default::default()
        },
        DpEpRankStepReport {
            decode_lanes: 1,
            decode_graph: Some("decode1".to_string()),
            decode_tokens: 1,
            decode_waited: 1,
            ..Default::default()
        },
        Default::default(),
        Default::default(),
    ];
    let served = decide_dp_ep_step(&reports);
    assert_eq!(served.kind, DpEpStepKind::Decode);
    assert_eq!(served.graph, "decode1");

    reports[1].decode_waited = 0;
    let stalled = decide_dp_ep_step(&reports);
    assert_eq!(stalled.kind, DpEpStepKind::Speculative);
    assert_eq!(stalled.graph, "packed-speculative2x8-drafts7-tokens16");
}

#[test]
fn dp_ep_shared_native_prefills_do_not_serialize_under_the_hetero_budget() {
    use super::{decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind};

    let mut reports = std::array::from_fn::<_, 4, _>(|_| DpEpRankStepReport {
        ep_hetero_recv_tokens: 2048,
        zero_live_encoder_graph: Some("prefill512".into()),
        prefill_candidates: vec![DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            capacity: 2048,
            tokens: 2048,
            native: true,
            complete: false,
        }],
        ..Default::default()
    });
    let full = decide_dp_ep_step(&reports);
    assert_eq!(full.kind, DpEpStepKind::Prefill);
    assert_eq!(full.graph, "prefill2048");
    assert_eq!(full.local_live_tokens, [2048; 4]);

    // With just one owner there is no work to recover. Idle ranks keep
    // their smaller graph rather than padding three more 2048-row rungs.
    for report in &mut reports[1..] {
        report.prefill_candidates.clear();
    }
    let sparse = decide_dp_ep_step(&reports);
    assert_eq!(sparse.kind, DpEpStepKind::HeteroMain);
    assert_eq!(sparse.local_live_tokens, [2048, 0, 0, 0]);
}

#[test]
fn dp_ep_hetero_prefill_runs_fitting_native_rows_on_the_idle_graph() {
    use super::{decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport};

    let row = |width| DpEpPrefillCandidate {
        graph: format!("prefill{width}"),
        capacity: width,
        tokens: width,
        native: true,
        complete: false,
    };
    let mut reports = [4096, 3584, 2048, 2048].map(|width| DpEpRankStepReport {
        continuous: true,
        ep_hetero_recv_tokens: 8192,
        zero_live_encoder_graph: Some("prefill256".into()),
        prefill_candidates: vec![row(width)],
        ..Default::default()
    });
    // The short rows are on separate lanes; neither owner has a packed
    // trigger (e.g. a row at a snapshot boundary).
    for r in &mut reports[2..] {
        r.prefill_candidates.push(row(256));
    }
    let mut closed = reports.clone();
    for r in &mut closed {
        r.continuous = false;
    }
    let idle = decide_dp_ep_step(&closed);
    assert_eq!(idle.local_live_tokens, [4096, 3584, 0, 0]);
    let first = decide_dp_ep_step(&reports);
    assert_eq!(
        first.graph,
        "hetero:prefill4096|prefill3584|prefill256|prefill256"
    );
    assert_eq!(first.graph, idle.graph);
    assert_eq!(first.local_live_tokens, [4096, 3584, 256, 256]);
    let mut pending = reports.clone();
    for (r, action) in pending.iter_mut().zip(&first.per_rank_actions) {
        let DpEpRankAction::Prefill(graph) = action else {
            panic!("expected four live prefill owners, got {action:?}");
        };
        r.prefill_candidates.retain(|c| c.graph != *graph);
    }
    let second = decide_dp_ep_step(&pending);
    assert_eq!(second.local_live_tokens, [0, 0, 2048, 2048]);

    // One token short of serving both short rows. Rank 3 must still
    // participate, on the same graph, but with no live input.
    for r in &mut reports {
        r.ep_hetero_recv_tokens -= 1;
    }
    let limited = decide_dp_ep_step(&reports);
    assert_eq!(limited.graph, first.graph);
    assert_eq!(limited.local_live_tokens, [4096, 3584, 256, 0]);
    assert!(matches!(
        limited.per_rank_actions[3],
        DpEpRankAction::ZeroLive(_)
    ));

    reports[2].prefill_candidates[1].native = false;
    let upcast_only = decide_dp_ep_step(&reports);
    assert_eq!(upcast_only.local_live_tokens, [4096, 3584, 0, 256]);
}

#[test]
fn dp_ep_uniform_dense_graph_keeps_the_homogeneous_gate() {
    use super::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};

    let mut reports = [4, 3, 0, 0].map(|lanes| DpEpRankStepReport {
        decode_lanes: lanes,
        decode_graph: (lanes > 0).then(|| "decode4".to_owned()),
        ..Default::default()
    });
    // One idle rank inherits the winner; the other explicitly names it.
    reports[3].zero_live_full_main_graph = Some("decode4".into());
    let uniform = decide_dp_ep_step(&reports);
    assert_eq!(uniform.kind, DpEpStepKind::Decode);
    assert_eq!(uniform.local_live_tokens, [4, 3, 0, 0]);
    for r in &mut reports {
        r.ep_hetero_recv_tokens = 8;
    }
    assert_eq!(decide_dp_ep_step(&reports), uniform); // includes fingerprint

    reports[2].zero_live_full_main_graph = Some("decode1".into());
    let mixed = decide_dp_ep_step(&reports);
    assert_eq!(mixed.kind, DpEpStepKind::HeteroMain);
    assert_eq!(mixed.graph, "hetero:decode4|decode4|decode1|decode4");
    assert_eq!(mixed.local_live_tokens, uniform.local_live_tokens);
}

// cargo test --release -p ember-cli dp_ep_election_cpu_cost -- --ignored --nocapture
#[test]
#[ignore = "CPU microbenchmark; run in release mode"]
fn dp_ep_election_cpu_cost() {
    use super::{decide_dp_ep_step, DpEpRankStepReport};
    use std::{hint::black_box, time::Instant};

    let scenarios = [("mixed", 0), ("no-cover", 1), ("all-pending", 2)].map(|(name, case)| {
        let reports = [8, 4, 2, 0].map(|lanes| {
            if lanes == 0 {
                return DpEpRankStepReport::default();
            }
            let batch = if case == 1 { lanes.min(4) } else { lanes };
            DpEpRankStepReport {
                spec_lanes: lanes,
                spec_graph: Some(format!("speculative{lanes}x4")),
                spec_batch: lanes,
                spec_width: 4,
                spec_packed: 4 * lanes,
                spec_width_one_graph: Some(format!("speculative{batch}x1")),
                pending_only_batch: if case == 0 && lanes == 2 { 0 } else { batch },
                ..Default::default()
            }
        });
        let expected = if case == 2 {
            "speculative8x1"
        } else {
            "speculative8x4"
        };
        assert_eq!(decide_dp_ep_step(&reports).graph, expected);
        (name, reports)
    });

    const ITERS: u32 = 65_536;
    let mut samples = [[0.0; 9]; 3];
    for round in 0..10 {
        for offset in 0..3 {
            let index = (round + offset) % 3;
            let reports = &scenarios[index].1;
            let start = Instant::now();
            for _ in 0..ITERS {
                black_box(decide_dp_ep_step(black_box(reports)));
            }
            let elapsed = start.elapsed();
            if round > 0 {
                samples[index][round - 1] = elapsed.as_secs_f64() * 1e9 / f64::from(ITERS);
            }
        }
    }
    for ((name, _), mut ns) in scenarios.into_iter().zip(samples) {
        ns.sort_by(f64::total_cmp);
        println!("{name}: {:.1} ns/election (median of 9 batches)", ns[4]);
    }
}

/// Play one rank's gated entries of a wave in order, returning the first
/// refusal.
fn play(
    world: &Arc<RankWorld>,
    rank: usize,
    wave: u64,
    plan: &[(u64, &'static str)],
) -> anyhow::Result<()> {
    let gate = world.gate();
    let one_lane = BatchFingerprint::new(1, &[1]);
    for (entry, graph) in plan {
        gate.wait(rank, LaunchIdentity::new(wave, *entry, graph), one_lane)?;
    }
    Ok(())
}

/// The CPU reproduction of the two wedged boots on `david/ember#360`.
///
/// After `--session-cache on` the maintenance snapshot is a gated launch
/// per lane per step, and whether a rank makes it depends on rank-local
/// cache state (`cache_boundary`, the verified boundary, the row ring). The
/// interleaving: all four ranks vote, prefill the first long request in two
/// chunks, and decode one step; rank 2 then launches `snapshot1` where its
/// peers launch the next `decode1`.
///
/// With the old global arrival counter the four arrivals released that
/// barrier — rank 2 launched a maintenance copy while its peers launched a
/// decode collective that waits for rank 2 — and rank 2 then parked alone
/// at the next barrier for 600 s. With the launch identity the same
/// interleaving is a typed `IdentityMismatch` naming `snapshot1` and
/// `decode1` at the divergent barrier, not a timeout. Both graphs sit at
/// the same entry, so no rank launched it and every rank's ordinal is still
/// aligned: the failure is wave-scoped, the world stays up and the next
/// wave releases.
#[test]
fn a_skipped_maintenance_launch_fails_its_wave_typed_instead_of_parking_the_world() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(30))
        .expect("a four-rank test world");
    let wave = 25;
    let peers: [(u64, &'static str); 6] = [
        (1, "vote"),
        (2, "prefill4096"),
        (3, "prefill4096"),
        (4, "decode1"),
        (5, "decode1"),
        (6, "decode1"),
    ];
    // Rank 2 makes one extra maintenance launch between its first and
    // second decode step.
    let divergent: [(u64, &'static str); 6] = [
        (1, "vote"),
        (2, "prefill4096"),
        (3, "prefill4096"),
        (4, "decode1"),
        (5, "snapshot1"),
        (6, "decode1"),
    ];
    let mut threads = Vec::new();
    for rank in 0..4 {
        let world = Arc::clone(&world);
        let plan = if rank == 2 { divergent } else { peers };
        threads.push(std::thread::spawn(move || play(&world, rank, wave, &plan)));
    }
    let results: Vec<anyhow::Result<()>> = threads
        .into_iter()
        .map(|thread| thread.join().expect("a rank thread"))
        .collect();
    for (rank, result) in results.into_iter().enumerate() {
        let error = result.expect_err("every rank of a desynchronised barrier fails");
        let typed = error
            .downcast::<LaunchGateError>()
            .expect("a gate failure is typed");
        assert!(
            matches!(typed, LaunchGateError::IdentityMismatch { .. }),
            "rank {rank}: {typed:?}"
        );
        let text = typed.to_string();
        assert!(text.contains("'snapshot1'"), "rank {rank}: {text}");
        assert!(text.contains("'decode1'"), "rank {rank}: {text}");
        assert!(typed.wave_scoped(), "rank {rank}: {typed:?}");
    }
    assert!(
        !world.gate().is_aborted(),
        "one failed wave is not a desync"
    );
    assert!(!world.gate().failure_open(), "every rank took the failure");
    assert_eq!(world.abort_reason(), None);
    // Every rank abandoned wave 25 at entry 5; the next wave's first entry
    // is ordinal 6 on every rank and the barrier releases.
    let next: [(u64, &'static str); 1] = [(6, "vote")];
    let threads: Vec<_> = (0..4)
        .map(|rank| {
            let world = Arc::clone(&world);
            std::thread::spawn(move || play(&world, rank, wave + 1, &next))
        })
        .collect();
    for thread in threads {
        thread
            .join()
            .expect("a rank thread")
            .expect("the next wave releases");
    }
}

/// Requirement 2 of the launch-plan ticket at the world seam: one rank is
/// given divergent local state per review bullet and the four real rank
/// threads still execute exactly the same planned launches, through the
/// real launch gate, and the request's lanes finish.
///
/// Divergences: rank 2 cannot take the step-2 checkpoint (a refused
/// snapshot), rank 2's measured table is slower, rank 3 backs 18 fewer
/// pages, and every rank retires the lanes at step 4 (a client event one
/// step later is the same shape: the plan retires on all).
#[test]
fn one_plan_per_step_runs_the_same_launches_on_every_rank() {
    use crate::launch_plan::{CoverGroup, LaneReport, StepReport};
    use crate::mtp_serve::DenseFallbackPolicy;
    use ember_cuda::{BatchFingerprint, LaunchIdentity};
    use std::sync::Mutex;

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("a four-rank test world");
    let sequences = Arc::new(Mutex::new(vec![Vec::new(); 4]));
    let retired = Arc::new(Mutex::new(vec![0usize; 4]));
    let mut threads = Vec::new();
    for rank in 0..4usize {
        let world = Arc::clone(&world);
        let sequences = Arc::clone(&sequences);
        let retired = Arc::clone(&retired);
        threads.push(std::thread::spawn(move || {
            let gate = world.gate();
            let mut ordinal = 0u64;
            let mut launched = Vec::new();
            let mut retired_here = 0usize;
            for step in 0..6u64 {
                let done = step >= 4;
                let mut lanes = crate::launch_plan::SlotMap::new();
                for slot in 0..2i64 {
                    lanes.insert(
                        slot,
                        LaneReport {
                            live: !done,
                            retire: done,
                            lost: false,
                            finished: false,
                            pool_exhausted: false,
                            prefix_len: 0,
                            prefetch: false,
                            arm: None,
                            cut_span: 0,
                        },
                    );
                }
                let mut report = StepReport {
                    generation: 9,
                    step,
                    lanes,
                    ..StepReport::default()
                };
                if !done {
                    report.cover = vec![CoverGroup {
                        slots: vec![0, 1].into(),
                        width: 2,
                    }]
                    .into();
                }
                report.backing_pages = Some(if rank == 3 { 94_045 } else { 94_063 });
                report.costs = Some(Arc::new(if rank == 2 {
                    DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000)
                } else {
                    DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000)
                }));
                let plan = world
                    .plan_step(rank, step + 1, report)
                    .expect("every rank receives the world plan");
                for launch in plan.launches(|_| Some("decode2".to_string())) {
                    gate.wait(
                        rank,
                        LaunchIdentity::new(plan.generation, ordinal, &launch.graph),
                        BatchFingerprint::new_with_slots(
                            launch.slots.len(),
                            &[launch.slots.len()],
                            &launch.slots,
                        ),
                    )
                    .expect("every rank executes the same planned launch");
                    ordinal += 1;
                    launched.push((launch.kind, launch.graph, launch.slots));
                }
                retired_here += plan.retire.len();
            }
            sequences.lock().unwrap()[rank] = launched;
            retired.lock().unwrap()[rank] = retired_here;
        }));
    }
    for thread in threads {
        thread.join().expect("a rank thread");
    }
    assert!(
        !world.gate().is_aborted(),
        "the identity check must not fire"
    );
    let sequences = sequences.lock().unwrap();
    for rank in 1..4 {
        assert_eq!(sequences[rank], sequences[0], "rank {rank}");
    }
    // Steps 0-3 launch one decode each; steps 4-5 retire both lanes and
    // launch nothing. A checkpoint is not a planned launch.
    assert_eq!(sequences[0].len(), 4);
    assert_eq!(*retired.lock().unwrap(), vec![4, 4, 4, 4]);
    assert_eq!(world.abort_reason(), None);
}

/// The wave-admission decision travels in the step-0 plan and is still one
/// decision for every rank: one rank's missing hit makes the request a miss
/// on all four; four equal hits restore the same span on all four.
#[test]
fn one_step_plan_decides_every_ranks_restore() {
    use crate::launch_plan::{AdmissionReport, LaneKey, LaneReport, StepReport};
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("a four-rank test world");
    let decisions = Arc::new(Mutex::new(Vec::new()));
    for round in 0..2u64 {
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let decisions = Arc::clone(&decisions);
            threads.push(std::thread::spawn(move || {
                let key = LaneKey::new(7, 0);
                let hit = if round == 0 && rank == 1 {
                    None
                } else {
                    Some(4096)
                };
                let report = StepReport {
                    generation: 7,
                    step: 0,
                    lanes: crate::launch_plan::SlotMap::from([(0, LaneReport::live(0, 0))]),
                    admission: AdmissionReport {
                        hits: BTreeMap::from([(key, hit)]),
                        ..AdmissionReport::default()
                    },
                    ..StepReport::default()
                };
                let plan = world
                    .plan_step(rank, round + 1, report)
                    .expect("a step plan");
                decisions
                    .lock()
                    .unwrap()
                    .push((round, rank, plan.admission.restore(key)));
            }));
        }
        for thread in threads {
            thread.join().expect("a rank thread");
        }
    }
    let decisions = decisions.lock().unwrap();
    let first: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 0).collect();
    let second: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 1).collect();
    assert!(first.iter().all(|(_, _, restore)| *restore == Some(None)));
    assert!(second
        .iter()
        .all(|(_, _, restore)| *restore == Some(Some(4096))));
}

/// A restore row that only rank 2 reads as bad is retired on every rank by
/// the same step plan that carries the refusal: no rank stages the suffix,
/// and the siblings keep their own steps.
#[test]
fn a_refused_restore_on_rank_two_retires_the_lane_on_every_rank() {
    use crate::launch_plan::{LaneReport, RetireReason, StepReport};
    use std::sync::Mutex;

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("a four-rank test world");
    let decisions = Arc::new(Mutex::new(Vec::new()));
    let rank_threads = |round: u64, decisions: Arc<Mutex<Vec<_>>>| {
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let decisions = Arc::clone(&decisions);
            threads.push(std::thread::spawn(move || {
                let mut lanes = crate::launch_plan::SlotMap::new();
                for slot in 0..2i64 {
                    lanes.insert(slot, LaneReport::live(slot, 4096));
                }
                let report = StepReport {
                    generation: 9,
                    step: round,
                    lanes,
                    restore_refused: if round == 1 && rank == 2 {
                        [1].into_iter().collect()
                    } else {
                        Default::default()
                    },
                    ..StepReport::default()
                };
                let plan = world
                    .plan_step(rank, 50 + round, report)
                    .expect("a step plan");
                decisions.lock().unwrap().push((
                    round,
                    rank,
                    plan.retire.get(&1).copied(),
                    plan.lanes.clone(),
                ));
            }));
        }
        for thread in threads {
            thread.join().expect("a rank thread");
        }
    };
    rank_threads(0, Arc::clone(&decisions));
    rank_threads(1, Arc::clone(&decisions));
    let decisions = decisions.lock().unwrap();
    let first: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 0).collect();
    let second: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 1).collect();
    assert!(
        first
            .iter()
            .all(|(_, _, retire, lanes)| retire.is_none() && lanes.len() == 2),
        "the first step keeps every lane"
    );
    assert_eq!(second.len(), 4);
    for (_, rank, retire, lanes) in second {
        assert_eq!(
            *retire,
            Some(RetireReason::RestoreRefused),
            "rank {rank} must retire the refused lane"
        );
        assert_eq!(*lanes, vec![0], "rank {rank} launches only the sibling");
    }
}

#[test]
fn a_world_accepts_one_device_but_never_a_duplicate() {
    // A one-device world is the single-5090 continuous-admission front;
    // duplicate ordinals remain a boot error.
    assert!(RankWorld::new(vec![0]).is_ok());
    assert!(RankWorld::new(vec![0, 0]).is_err());
    assert!(RankWorld::new(vec![0, 1]).is_ok());
}

/// A `fail_wave` record never becomes a terminal state: the first writer
/// wins, `forget_wave` drops it, and a later `abort` dominates and clears
/// every record. A front reads `wave_failure` only while its dispatch
/// lives; the map is bounded for a front that died before forgetting.
#[test]
fn a_wave_failure_record_is_first_writer_wins_and_an_abort_clears_it() {
    let world = RankWorld::new(vec![0, 1]).unwrap();
    assert_eq!(world.wave_failure(7), None);
    world.fail_wave(7, "first writer");
    world.fail_wave(7, "second writer");
    assert_eq!(world.wave_failure(7).as_deref(), Some("first writer"));
    assert_eq!(world.abort_reason(), None);
    assert_eq!(world.abort_wave(), None);
    world.forget_wave(7);
    assert_eq!(world.wave_failure(7), None);
    world.fail_wave(8, "wave 8 failed before admission");
    assert_eq!(world.abort_reason(), None, "a record is not an abort");
    world.abort(0, "rank died");
    assert_eq!(
        world.wave_failure(8),
        None,
        "an abort wins over a wave record"
    );
    world.fail_wave(9, "late record");
    assert_eq!(
        world.wave_failure(9),
        None,
        "an aborted world records no wave failure"
    );
}

/// The map keeps only the newest [`MAX_WAVE_FAILURES`] ids, so a front
/// that never forgets cannot grow it without bound. Wave ids never repeat,
/// so dropping the oldest cannot resurrect a stale record.
#[test]
fn a_wave_failure_map_is_bounded() {
    let world = RankWorld::new(vec![0]).unwrap();
    let last = MAX_WAVE_FAILURES as u64 + 1;
    for wave in 0..=last {
        world.fail_wave(wave, format!("wave {wave} failed"));
    }
    assert_eq!(
        world.wave_failure(0),
        None,
        "the oldest record is dropped at the cap"
    );
    assert_eq!(
        world.wave_failure(last),
        Some(format!("wave {last} failed")),
        "the newest record survives the cap"
    );
}

/// Observe the first rank's publication under the same lock as its wait.
/// The timeout only diagnoses a rank that never reached the barrier.
fn wait_for_publication<T>(state: &Mutex<T>, changed: &Condvar, published: impl Fn(&T) -> bool) {
    let (state, _) = changed
        .wait_timeout_while(state.lock().unwrap(), Duration::from_secs(30), |state| {
            !published(state)
        })
        .unwrap();
    assert!(
        published(&state),
        "rank did not publish at the boot barrier"
    );
}

#[test]
fn contexts_are_published_once_and_all_ranks_must_arrive() {
    let world = RankWorld::new(vec![0, 1]).unwrap();
    // Rank 1 publishes first; neither rank can return a partial table.
    let peer = {
        let world = std::sync::Arc::clone(&world);
        std::thread::spawn(move || world.register_context(1, 0xfeed).unwrap())
    };
    wait_for_publication(&world.contexts, &world.contexts_cv, |slots| {
        slots[1] == Some(0xfeed)
    });
    let table = world.register_context(0, 0xbeef).unwrap();
    assert_eq!(table, vec![0xbeef, 0xfeed]);
    assert_eq!(peer.join().unwrap(), table);
}

#[test]
fn a_commit_waits_for_every_rank() {
    let world = RankWorld::new(vec![0, 1]).unwrap();
    let peer = {
        let world = std::sync::Arc::clone(&world);
        std::thread::spawn(move || world.commit(1).unwrap())
    };
    wait_for_publication(&world.commits, &world.commits_cv, |state| {
        state.entered_commit_wait
    });
    world.commit(0).unwrap();
    peer.join().unwrap();
}

#[test]
fn an_abort_wakes_context_and_commit_waiters() {
    let world = RankWorld::new(vec![0, 1]).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let commit = {
        let world = Arc::clone(&world);
        let tx = tx.clone();
        std::thread::spawn(move || tx.send(world.commit(0).unwrap_err()).unwrap())
    };
    let context = {
        let world = Arc::clone(&world);
        std::thread::spawn(move || {
            tx.send(world.register_context(0, 0xbeef).unwrap_err())
                .unwrap()
        })
    };
    wait_for_publication(&world.commits, &world.commits_cv, |state| {
        state.entered_commit_wait
    });
    wait_for_publication(&world.contexts, &world.contexts_cv, |slots| {
        slots[0] == Some(0xbeef)
    });
    world.abort(1, "CUDA_ERROR_ILLEGAL_ADDRESS");
    for _ in 0..2 {
        let error = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("abort did not release both boot waiters");
        assert!(error.to_string().contains("rank 1"), "{error}");
    }
    commit.join().unwrap();
    context.join().unwrap();
    assert!(world.abort_reason().unwrap().contains("rank 1"));
}

/// A plan round is keyed by its ordinal only. Reports from two waves must
/// not take one round: the plan would copy the leader's generation and
/// apply wave N's lane decision to wave N+1's cohort. The round fails
/// typed and aborts the world instead (the wave-exit park and the
/// plan-key skew are `#464`'s silent-retirement class).
#[test]
fn a_plan_round_refuses_reports_from_two_waves() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("a four-rank world");
    let waves = [12u64, 12, 13, 13];
    let results: Arc<std::sync::Mutex<Vec<(usize, Result<u64, String>)>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for (rank, generation) in waves.into_iter().enumerate() {
            let world = Arc::clone(&world);
            let results = Arc::clone(&results);
            scope.spawn(move || {
                let report = crate::launch_plan::StepReport {
                    generation,
                    step: 0,
                    ..crate::launch_plan::StepReport::default()
                };
                let result = world
                    .plan_step(rank, 7, report)
                    .map(|plan| plan.generation)
                    .map_err(|error| error.to_string());
                results.lock().unwrap().push((rank, result));
            });
        }
    });
    let results = results.lock().unwrap();
    assert!(
        results.iter().all(|(_, result)| result.is_err()),
        "a mixed-wave plan round must not hand out a plan: {results:?}"
    );
    let reason = world.abort_reason().expect("the world aborts");
    assert!(reason.contains("pairs wave"), "{reason}");
}

/// A rank that fails while a peer is between the previous boot barrier and
/// this publication must not leave that peer asleep for the 30-minute boot
/// deadline. The abort is checked before the wait, not only after a wake.
#[test]
fn a_publish_after_an_abort_does_not_wait_for_the_boot_deadline() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("a four-rank test world");
    world.abort(0, "fence allocation failed");
    let error = world
        .publish_fence_buffer(1, Some((0x1000, 64)))
        .expect_err("a publication after an abort must refuse");
    assert!(error.to_string().contains("aborted"), "{error}");
}

/// The gather's target region, its draft region and the departure fence
/// publish three different peer-mapped buffers through the same boot
/// rendezvous. They must be separate tables: the target publishes first
/// in the default mode, and a second publication into its table would
/// return immediately with the target's VAs as the draft's or fence's
/// (or the reverse). Each rank's own slot is checked too.
#[test]
fn the_gather_draft_and_fence_tables_do_not_alias() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("a four-rank test world");
    let gather_size = 4096u64;
    let draft_size = 2 * 1024 * 1024u64;
    let fence_size = 2 * 1024 * 1024u64;
    let gather_va = |rank: usize| 0x1_0000 + rank as u64 * 0x1000;
    let draft_va = |rank: usize| 0x4_0000 + rank as u64 * 0x1000;
    let fence_va = |rank: usize| 0x8_0000 + rank as u64 * 0x1000;
    std::thread::scope(|scope| {
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            scope.spawn(move || {
                let gather = world
                    .publish_peer_buffer(rank, Some((gather_va(rank), gather_size)))
                    .expect("gather publication")
                    .expect("every gather slot is mapped");
                let draft = world
                    .publish_gather_draft_buffer(rank, Some((draft_va(rank), draft_size)))
                    .expect("draft publication")
                    .expect("every draft slot is mapped");
                let fence = world
                    .publish_fence_buffer(rank, Some((fence_va(rank), fence_size)))
                    .expect("fence publication")
                    .expect("every fence slot is mapped");
                assert_eq!(gather.len(), 4);
                assert_eq!(draft.len(), 4);
                assert_eq!(fence.len(), 4);
                for peer in 0..4usize {
                    assert_eq!(gather[peer], (gather_va(peer), gather_size));
                    assert_eq!(draft[peer], (draft_va(peer), draft_size));
                    assert_eq!(fence[peer], (fence_va(peer), fence_size));
                }
            });
        }
    });
}

#[test]
fn plan_wave_table_detects_mismatches_retires_and_bounds_timeouts() {
    let mut table = super::PlanWaveTable::default();
    // 4 distinct ranks agree on key 7 generation 3 -> entry retires on rank 3.
    assert_eq!(table.check_in(0, 4, 7, 3), Ok(()));
    assert_eq!(table.check_in(1, 4, 7, 3), Ok(()));
    // Duplicate rank check-in does not prematurely retire.
    assert_eq!(table.check_in(1, 4, 7, 3), Ok(()));
    assert_eq!(table.len, 1);
    // Mismatching generation is refused and leaves the opening generation intact.
    assert_eq!(table.check_in(2, 4, 7, 4), Err(3));
    assert_eq!(table.check_in(2, 4, 7, 3), Ok(()));
    assert_eq!(table.check_in(3, 4, 7, 3), Ok(()));
    assert_eq!(table.len, 0);

    // Next wave can reuse key 7 with generation 4 cleanly.
    assert_eq!(table.check_in(0, 4, 7, 4), Ok(()));
    assert_eq!(table.len, 1);

    // Repeated incomplete (timed-out) keys spill to overflow so a very
    // late rank still trips generation-mismatch detection.
    for k in 100..130u64 {
        assert_eq!(table.check_in(0, 4, k, 1), Ok(()));
    }
    assert_eq!(table.len, table.entries.len());
    assert_eq!(table.check_in(1, 4, 100, 1), Ok(()));
    assert_eq!(table.check_in(2, 4, 100, 2), Err(1));

    // Worlds above 64 ranks also preserve exact mismatch detection.
    assert_eq!(table.check_in(0, 65, 999, 5), Ok(()));
    assert_eq!(table.check_in(64, 65, 999, 5), Ok(()));
    assert_eq!(table.check_in(64, 65, 999, 6), Err(5));
}

#[test]
fn boot_single_flight_caches_share_across_ranks_and_do_not_cache_errors() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
        .expect("four-rank world");

    // 1. boot_tokenizer: error is NOT cached; next 4 concurrent calls parse once.
    let tok_calls = Arc::new(AtomicUsize::new(0));
    let err: Result<_, &str> = world.boot_tokenizer(|| {
        tok_calls.fetch_add(1, Ordering::Relaxed);
        Err("transient")
    });
    assert_eq!(err.err(), Some("transient"));
    assert_eq!(tok_calls.load(Ordering::Relaxed), 1);

    let tiny_tok_json =
        br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
    let barrier = Arc::new(Barrier::new(4));
    let results: Vec<(Arc<ember_core::Tokenizer>, [u8; 32])> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let b = Arc::clone(&barrier);
            let calls = Arc::clone(&tok_calls);
            handles.push(scope.spawn(move || {
                b.wait();
                w.boot_tokenizer(|| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let tok =
                        ember_core::Tokenizer::from_json(tiny_tok_json).expect("tiny tokenizer");
                    Ok::<_, anyhow::Error>((Arc::new(tok), [0x5Au8; 32]))
                })
                .expect("boot tokenizer")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(tok_calls.load(Ordering::Relaxed), 2);
    for (tok, digest) in &results[1..] {
        assert!(Arc::ptr_eq(&results[0].0, tok));
        assert_eq!(digest, &[0x5Au8; 32]);
    }

    // 2. boot_spec_sampler: shares per (namespace, target graph list), distinct keys run independently, errors not cached.
    let spec_calls = Arc::new(AtomicUsize::new(0));
    assert!(world
        .boot_spec_sampler("ns0", &["spec_g", "spec_g2"], || {
            spec_calls.fetch_add(1, Ordering::Relaxed);
            Err::<SpecSampler, _>("fail")
        })
        .is_err());
    let barrier = Arc::new(Barrier::new(4));
    let verdicts: Vec<SpecSampler> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let b = Arc::clone(&barrier);
            let calls = Arc::clone(&spec_calls);
            handles.push(scope.spawn(move || {
                b.wait();
                w.boot_spec_sampler("ns0", &["spec_g", "spec_g2"], || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, anyhow::Error>(SpecSampler::VocabularyFiltered)
                })
                .expect("spec sampler")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(verdicts, vec![SpecSampler::VocabularyFiltered; 4]);
    assert_eq!(spec_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        world
            .boot_spec_sampler("ns0", &["spec_g", "other_g"], || {
                spec_calls.fetch_add(1, Ordering::Relaxed);
                Ok::<_, anyhow::Error>(SpecSampler::VocabularyUnfiltered)
            })
            .unwrap(),
        SpecSampler::VocabularyUnfiltered
    );
    assert_eq!(spec_calls.load(Ordering::Relaxed), 3);

    // 3. boot_grammar_consumer_scan: shares per (namespace, mask_va, grammar_cat_indices).
    let scan_calls = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(4));
    let scans: Vec<(bool, Option<String>)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let b = Arc::clone(&barrier);
            let calls = Arc::clone(&scan_calls);
            handles.push(scope.spawn(move || {
                b.wait();
                w.boot_grammar_consumer_scan("ns0", 0x1000, &[3, 7], || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, anyhow::Error>((true, None))
                })
                .expect("grammar scan")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(scans, vec![(true, None); 4]);
    assert_eq!(scan_calls.load(Ordering::Relaxed), 1);
    // Different mask_va must NOT reuse the cached verdict.
    let other_va = world
        .boot_grammar_consumer_scan("ns0", 0x2000, &[3, 7], || {
            scan_calls.fetch_add(1, Ordering::Relaxed);
            Ok::<_, anyhow::Error>((false, Some("decode1".to_string())))
        })
        .unwrap();
    assert_eq!(other_va, (false, Some("decode1".to_string())));
    assert_eq!(scan_calls.load(Ordering::Relaxed), 2);
    // Different grammar catalog indices must NOT reuse the cached verdict.
    let other_cat = world
        .boot_grammar_consumer_scan("ns0", 0x1000, &[4], || {
            scan_calls.fetch_add(1, Ordering::Relaxed);
            Ok::<_, anyhow::Error>((false, Some("prefill1".to_string())))
        })
        .unwrap();
    assert_eq!(other_cat, (false, Some("prefill1".to_string())));
    assert_eq!(scan_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn split_verify_agreement_broadcasts_leader_packed_capacity() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let chosen: Vec<usize> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4 {
            let w = Arc::clone(&world);
            handles.push(scope.spawn(move || {
                w.agree_split_verify(rank, (rank == 0).then_some(16))
                    .expect("split verify agreement")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(chosen, vec![16, 16, 16, 16]);
}

#[test]
fn split_verify_or_discard_vetoes_all_ranks_when_any_rank_reports_zero() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();

    // 1. Open round: rank 0 selects P=6, followers pass None -> all agree Some(6).
    let open: Vec<Option<usize>> = std::thread::scope(|scope| {
        (0..4)
            .map(|rank| {
                let w = Arc::clone(&world);
                scope.spawn(move || {
                    w.agree_split_verify_or_discard(rank, (rank == 0).then_some(6))
                        .expect("open split verify agreement")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(open, vec![Some(6); 4]);

    // 2. Leader gone: rank 0 reports Some(0) -> all 4 ranks agree None (discard).
    let leader_veto: Vec<Option<usize>> = std::thread::scope(|scope| {
        (0..4)
            .map(|rank| {
                let w = Arc::clone(&world);
                scope.spawn(move || {
                    w.agree_split_verify_or_discard(rank, (rank == 0).then_some(0))
                        .expect("leader veto split verify agreement")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(leader_veto, vec![None; 4]);

    // 3. Follower gone: rank 0 proposes Some(8) while rank 2 vetoes with Some(0)
    //    -> all 4 ranks agree None (discard) without deadlock.
    let follower_veto: Vec<Option<usize>> = std::thread::scope(|scope| {
        (0..4)
            .map(|rank| {
                let w = Arc::clone(&world);
                scope.spawn(move || {
                    let report = match rank {
                        0 => Some(8),
                        2 => Some(0),
                        _ => None,
                    };
                    w.agree_split_verify_or_discard(rank, report)
                        .expect("follower veto split verify agreement")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(follower_veto, vec![None; 4]);
}

#[test]
fn plan_wave_ring_lockfree_mismatches_retires_spills_and_concurrent_stress() {
    let ring = super::PlanWaveRing::default();
    // 4 distinct ranks agree on key 7 generation 3 -> entry retires on rank 3.
    assert_eq!(ring.check_in(0, 4, 7, 3), Ok(()));
    assert_eq!(ring.check_in(1, 4, 7, 3), Ok(()));
    // Duplicate rank check-in does not prematurely retire.
    assert_eq!(ring.check_in(1, 4, 7, 3), Ok(()));
    // Mismatching generation is refused and leaves the opening generation intact.
    assert_eq!(ring.check_in(2, 4, 7, 4), Err(3));
    assert_eq!(ring.check_in(2, 4, 7, 3), Ok(()));
    assert_eq!(ring.check_in(3, 4, 7, 3), Ok(()));

    // Next wave can reuse key 7 with generation 4 cleanly.
    assert_eq!(ring.check_in(0, 4, 7, 4), Ok(()));
    assert_eq!(ring.check_in(1, 4, 7, 4), Ok(()));
    assert_eq!(ring.check_in(2, 4, 7, 4), Ok(()));
    assert_eq!(ring.check_in(3, 4, 7, 4), Ok(()));

    // Lockstep 4-rank stress across 2,000 monotonic rounds stays on the lock-free ring.
    let shared = Arc::new(super::PlanWaveRing::default());
    let bar = Arc::new(std::sync::Barrier::new(4));
    std::thread::scope(|scope| {
        for rank in 0..4usize {
            let r = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            scope.spawn(move || {
                for key in 1..=2_000u64 {
                    let gen = (key / 17) + 1;
                    assert_eq!(r.check_in(rank, 4, key, gen), Ok(()));
                    b.wait();
                }
            });
        }
    });
    assert!(
        !shared
            .overflow_mode
            .load(std::sync::atomic::Ordering::Acquire),
        "lockstep 4-rank traffic must stay on the lock-free ring"
    );

    // Unsynchronized 4-rank burst racing >16 keys ahead escalates cleanly
    // mid-flight without losing any key or reporting a false mismatch.
    let racing = Arc::new(super::PlanWaveRing::default());
    std::thread::scope(|scope| {
        for rank in 0..4usize {
            let r = Arc::clone(&racing);
            scope.spawn(move || {
                for key in 1..=2_000u64 {
                    let gen = (key / 17) + 1;
                    assert_eq!(r.check_in(rank, 4, key, gen), Ok(()));
                }
            });
        }
    });

    // >16 incomplete keys escalate cleanly to overflow without losing older keys.
    for k in 100..130u64 {
        assert_eq!(ring.check_in(0, 4, k, 1), Ok(()));
    }
    assert!(ring
        .overflow_mode
        .load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(ring.check_in(1, 4, 100, 1), Ok(()));
    assert_eq!(ring.check_in(2, 4, 100, 2), Err(1));

    // Worlds above 16 ranks also preserve exact mismatch detection.
    assert_eq!(ring.check_in(0, 65, 999, 5), Ok(()));
    assert_eq!(ring.check_in(64, 65, 999, 5), Ok(()));
    assert_eq!(ring.check_in(64, 65, 999, 6), Err(5));
}

#[test]
fn perf_seqlock_fold_perf_sample_handles_cross_shape_and_concurrency() {
    use crate::serve::{PerfRow, Shape};

    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let spec = Shape::spec(4, 5, 16);
    assert_eq!(world.fold_perf_sample(4, spec), None);

    // Publish first round on all 4 ranks; rank 2 is slowest (busy = 1200 > rank 3's 1150).
    for rank in 0..4usize {
        let dev = 500 + (rank as u64) * 200;
        let wait = if rank == 2 { 300 } else { 50 };
        world.publish_perf_row(
            rank,
            PerfRow {
                lanes: 4,
                shape: spec,
                rounds: 1,
                device_us: dev,
                wait_us: wait,
                wall_us: dev + wait + 100,
            },
        );
    }
    let sample = world
        .fold_perf_sample(4, spec)
        .expect("slowest rank sample");
    assert_eq!(sample.device_us, 900);
    assert_eq!(sample.wait_us, 300);
    assert_eq!(sample.rounds, 1);

    // Unseen shape with single-row ranks returns None without locking.
    assert_eq!(world.fold_perf_sample(4, Shape::Dense), None);

    // Second publication on rank 2 updates cumulative busy and computes delta.
    world.publish_perf_row(
        2,
        PerfRow {
            lanes: 4,
            shape: spec,
            rounds: 2,
            device_us: 1_500,
            wait_us: 350,
            wall_us: 2_000,
        },
    );
    let sample2 = world.fold_perf_sample(4, spec).expect("delta sample");
    assert_eq!(sample2.rounds, 1);
    assert_eq!(sample2.device_us, 600);
    assert_eq!(sample2.wait_us, 50);
    assert_eq!(sample2.wall_us, 700);

    // Cross-shape lag: if the slowest cumulative rank for `spec` (rank 2)
    // later publishes a different shape (`Prefill`), its latest sample no
    // longer matches `spec`, so `fold_perf_sample(4, spec)` returns None.
    world.publish_perf_row(
        2,
        PerfRow {
            lanes: 4,
            shape: Shape::Prefill,
            rounds: 1,
            device_us: 300,
            wait_us: 10,
            wall_us: 400,
        },
    );
    assert_eq!(world.fold_perf_sample(4, spec), None);

    // Concurrent writers + lock-free reader stress: zero torn reads.
    let stress_world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    std::thread::scope(|scope| {
        let reader_w = Arc::clone(&stress_world);
        let reader_done = Arc::clone(&done);
        let reader = scope.spawn(move || {
            let mut observed = 0usize;
            while !reader_done.load(std::sync::atomic::Ordering::Relaxed) || observed < 200 {
                if let Some(s) = reader_w.fold_perf_sample(4, spec) {
                    assert_eq!(s.lanes, 4);
                    assert_eq!(s.shape, spec);
                    assert_eq!(s.rounds, 1);
                    assert_eq!(s.wall_us, s.device_us + s.wait_us + 50);
                    observed += 1;
                }
                if observed > 20_000 {
                    break;
                }
            }
            observed
        });
        for rank in 0..4usize {
            let w = Arc::clone(&stress_world);
            scope.spawn(move || {
                let mut cum_dev = 0u64;
                let mut cum_wait = 0u64;
                let mut cum_wall = 0u64;
                for r in 1..=1_000u64 {
                    let d = 100 + (rank as u64) * 30 + (r & 15);
                    let wt = 10 + (r & 7);
                    let wl = d + wt + 50;
                    cum_dev += d;
                    cum_wait += wt;
                    cum_wall += wl;
                    w.publish_perf_row(
                        rank,
                        PerfRow {
                            lanes: 4,
                            shape: spec,
                            rounds: r,
                            device_us: cum_dev,
                            wait_us: cum_wait,
                            wall_us: cum_wall,
                        },
                    );
                }
            });
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(reader.join().unwrap() > 0);
    });
}

/// The seqlock packs only the signed extents, so a published split key
/// decodes as `Fused`. A rank with one row must still be found by its exact
/// key instead of being skipped as "cannot hold this shape".
#[test]
fn perf_seqlock_fold_perf_sample_finds_a_single_row_split_key() {
    use crate::serve::{PerfRow, Shape, ShapeFamily};

    let world = RankWorld::new(vec![0, 1]).unwrap();
    let fused = Shape::spec(4, 5, 16);
    let verify = Shape::split(ShapeFamily::Verify, 4, 5, 16);
    assert_ne!(fused, verify, "the family is part of the key");

    world.publish_perf_row(
        1,
        PerfRow {
            lanes: 4,
            shape: verify,
            rounds: 1,
            device_us: 700,
            wait_us: 30,
            wall_us: 800,
        },
    );
    assert_eq!(
        world.fold_perf_sample(4, fused),
        None,
        "the rank's one row is the verifier, not the fused graph"
    );
    let sample = world
        .fold_perf_sample(4, verify)
        .expect("the verifier's exact row");
    assert_eq!(sample.shape, verify);
    assert_eq!(sample.device_us, 700);
}

#[test]
fn split_verify_gate_concurrent_stress_abort_and_timeout_recovery() {
    use std::sync::atomic::Ordering;

    // 1. 4-rank concurrent stress across 1,000 rounds including leader values,
    //    follower vetoes, and usize::MAX sentinel edge case.
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let rounds = 1_000usize;
    let per_rank: Vec<Vec<Option<usize>>> = std::thread::scope(|scope| {
        (0..4usize)
            .map(|rank| {
                let w = Arc::clone(&world);
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(rounds);
                    for r in 0..rounds {
                        let report = if r % 11 == 5 && rank == (r % 4) {
                            Some(0)
                        } else if rank == 0 {
                            if r == 77 {
                                Some(usize::MAX)
                            } else {
                                Some((r % 32) + 1)
                            }
                        } else {
                            None
                        };
                        out.push(
                            w.agree_split_verify_or_discard(rank, report)
                                .expect("stress split verify"),
                        );
                    }
                    out
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    for rank in 1..4 {
        assert_eq!(per_rank[rank], per_rank[0]);
    }
    assert_eq!(per_rank[0][77], Some(usize::MAX));
    assert_eq!(per_rank[0][5], None);
    assert!(
        !world.split_verify.cold_or_aborted.load(Ordering::Acquire),
        "healthy stress must stay on the lock-free 2-bank fast path"
    );

    // 2. Timeout on round 1 propagates to late peers and recovers cleanly on round 2.
    let mut recovery = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    Arc::get_mut(&mut recovery).unwrap().split_verify.timeout = Duration::ZERO;
    let err0 = recovery
        .agree_split_verify_or_discard(0, Some(8))
        .expect_err("round 1 alone must time out");
    assert!(err0.to_string().contains("timed out"), "{err0:#}");
    for rank in 1..4 {
        let err = recovery
            .agree_split_verify_or_discard(rank, None)
            .expect_err("late rank on timed-out round 1 must fail");
        assert!(err.to_string().contains("timed out"), "{err:#}");
    }
    // Keep the failed key and rank counters, but do not race thread
    // startup against the deliberately expired round-one deadline.
    Arc::get_mut(&mut recovery).unwrap().split_verify.timeout = Duration::MAX;
    let recovered: Vec<Option<usize>> = std::thread::scope(|scope| {
        (0..4usize)
            .map(|rank| {
                let w = Arc::clone(&recovery);
                scope.spawn(move || {
                    w.agree_split_verify_or_discard(rank, (rank == 0).then_some(12))
                        .expect("round 2 recovers on cold path")
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(recovered, vec![Some(12); 4]);

    // 3. World abort wakes a parked waiter immediately without waiting for timeout.
    let aborting = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(30)).unwrap();
    let waiter = {
        let w = Arc::clone(&aborting);
        std::thread::spawn(move || w.agree_split_verify_or_discard(0, Some(4)))
    };
    while aborting.split_verify.waiters.load(Ordering::SeqCst) == 0 {
        assert!(!waiter.is_finished(), "waiter exited before the abort");
        std::thread::yield_now();
    }
    aborting.abort(2, "rank died mid-verify");
    let abort_err = waiter
        .join()
        .unwrap()
        .expect_err("abort must wake parked split-verify waiter");
    assert!(
        abort_err.to_string().contains("rank died mid-verify"),
        "{abort_err:#}"
    );
    // Single-rank fast path respects abort too.
    let single = RankWorld::new(vec![0]).unwrap();
    assert_eq!(
        single.agree_split_verify_or_discard(0, Some(6)).unwrap(),
        Some(6)
    );
    assert_eq!(
        single.agree_split_verify_or_discard(0, Some(0)).unwrap(),
        None
    );
    single.abort(0, "single aborted");
    assert!(single.agree_split_verify_or_discard(0, Some(6)).is_err());
}

#[test]
fn effective_max_batch_agrees_across_ranks_and_refuses_mismatch() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    assert_eq!(world.effective_max_batch(), None);
    assert!(world.install_effective_max_batch(0).is_err());
    world.install_effective_max_batch(32).unwrap();
    world.install_effective_max_batch(32).unwrap();
    assert_eq!(world.effective_max_batch(), Some(32));
    let err = world
        .install_effective_max_batch(64)
        .expect_err("mismatched effective max_batch across ranks must fail closed");
    assert!(err.to_string().contains("mismatch"), "{err:#}");
}

#[test]
fn config_refusal_abort_keeps_is_runtime_aborted_false_even_after_followup_world_abort() {
    let refusal_world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    assert!(!refusal_world.is_aborted());
    assert!(!refusal_world.is_runtime_aborted());
    refusal_world.abort_config_refusal(0, "requested port already in use");
    assert!(refusal_world.is_aborted());
    assert!(
        !refusal_world.is_runtime_aborted(),
        "ConfigRefusal abort must not mark the world as runtime-aborted"
    );
    // Secondary abort from world front or sibling rank must not flip runtime-aborted.
    refusal_world.abort(1, "world front failed");
    assert!(refusal_world.is_aborted());
    assert!(
        !refusal_world.is_runtime_aborted(),
        "follow-up abort after ConfigRefusal must keep is_runtime_aborted false"
    );

    let runtime_world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    runtime_world.abort(1, "cuStreamCreate: out of memory");
    assert!(runtime_world.is_aborted());
    assert!(
        runtime_world.is_runtime_aborted(),
        "runtime world abort must set is_runtime_aborted"
    );
    // Reverse race order: a sibling aborts first, then another rank reports ConfigRefusal.
    runtime_world.abort_config_refusal(0, "requested port already in use");
    assert!(runtime_world.is_aborted());
    assert!(
        !runtime_world.is_runtime_aborted(),
        "late ConfigRefusal must clear is_runtime_aborted so exit-2 wins"
    );
}

#[test]
fn dp_ep_router_seeds_independent_per_rank_kv_pages_from_capacity_report() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .unwrap(),
        )
        .unwrap();
    let per_rank_pages = [80_000u64, 96_000, 88_000, 92_000];
    std::thread::scope(|scope| {
        for (rank, &pages) in per_rank_pages.iter().enumerate() {
            let w = Arc::clone(&world);
            scope.spawn(move || {
                w.report_capacity(rank, pages * 4096, pages, 1 << 30)
                    .expect("capacity report");
            });
        }
    });
    assert_eq!(
        world.rank_kv_pages(),
        vec![Some(80_000), Some(96_000), Some(88_000), Some(92_000)]
    );
    assert_eq!(
        world.dp_ep_capacity_summary(),
        Some((356_000, 80_000, 96_000))
    );

    // Even though fallback default is 16_384, the router is seeded from the
    // per-rank mapped page counts so a 90_000-page estimate routes to rank 1
    // (96_000 pages) instead of refusing with `None`.
    world.init_dp_ep_router(32, 16_384);
    let lease = world
        .dp_ep_assign_lane(Some(0xdead_beef), 90_000)
        .expect("rank 1/3 back >= 90_000 pages");
    assert_eq!(
        lease.rank(),
        1,
        "tie-break must prefer the rank with the most mapped KV pages"
    );
    drop(lease);
    assert!(
        world
            .dp_ep_assign_lane(Some(0xfeed_face), 100_000)
            .is_none(),
        "prompt exceeding every rank's mapped pages must still be refused"
    );
}

#[test]
fn dp_ep_wide_batch_buckets_normalize_agree_across_ranks_and_wire_into_router() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .unwrap(),
        )
        .unwrap();
    world
        .install_dp_ep_wide_batch_buckets(vec![64, 0, 16, 16, 32, 128])
        .expect("rank 0 installs normalized buckets");
    world
        .install_dp_ep_wide_batch_buckets(vec![16, 32, 64, 128])
        .expect("matching bucket set succeeds");
    assert!(
        world
            .install_dp_ep_wide_batch_buckets(vec![16, 32, 64])
            .is_err(),
        "disagreeing wide batch buckets must fail closed"
    );
    world.init_dp_ep_router(64, 16_384);
    let snap = world.dp_ep_router_snapshot().expect("router installed");
    assert_eq!(snap.wide_batch_buckets, vec![16, 32, 64]);
}

#[test]
fn dp_ep_agree_step_done_resets_dual_mode_to_narrow_on_idle_after_steady_wide() {
    use super::{DpEpDispatchBatch, DpEpRankStepReport, DpEpStepKind};

    let world = RankWorld::new(vec![0, 1]).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().expect("dual-mode installed");
    dm.force_widen();
    assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);
    let before = dm.health_snapshot().stats.wide_to_narrow;

    // Start wave 1 with a pending mid-wave join on rank 1: `WaitJoin` must NOT
    // reset dual-mode back to Narrow while the wave stays alive.
    let mut seq = 0u64;
    let mut next_wave = || {
        seq += 1;
        seq
    };
    assert_eq!(
        world.dp_ep_start_or_join_batch(&[0], &mut next_wave),
        DpEpDispatchBatch::StartWave { wave_id: 1 }
    );
    let join_id = match world.dp_ep_start_or_join_batch(&[1], &mut next_wave) {
        DpEpDispatchBatch::JoinEpoch {
            epoch_wave: 1,
            join_wave_ids,
        } => join_wave_ids[0],
        other => panic!("expected JoinEpoch for wave 1, got {other:?}"),
    };
    let w0 = Arc::clone(&world);
    let w1 = Arc::clone(&world);
    let t0 = std::thread::spawn(move || {
        w0.dp_ep_agree_step(
            0,
            DpEpRankStepReport {
                generation: 1,
                continuous: true,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let t1 = std::thread::spawn(move || {
        w1.dp_ep_agree_step(
            1,
            DpEpRankStepReport {
                generation: 1,
                continuous: true,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let (d0, _) = t0.join().unwrap();
    let (d1, _) = t1.join().unwrap();
    assert_eq!(d0.kind, DpEpStepKind::WaitJoin);
    assert_eq!(d1.kind, DpEpStepKind::WaitJoin);
    assert_eq!(
        dm.active_mode(),
        crate::dual_mode::ExecutionMode::Wide,
        "WaitJoin must keep Wide mode intact"
    );

    // Clear the pending join and drain to `Done` (simulating a steady-wide
    // epoch that skipped `dual_mode_step_turn` and emptied in one step):
    // `decide_dp_ep_step` resets dual-mode cleanly back to Narrow BEFORE
    // returning `Done` and releasing `active_wave`.
    world.dp_ep_join_consumed(1, join_id);
    let w0 = Arc::clone(&world);
    let w1 = Arc::clone(&world);
    let t0 = std::thread::spawn(move || {
        w0.dp_ep_agree_step(
            0,
            DpEpRankStepReport {
                generation: 1,
                continuous: true,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let t1 = std::thread::spawn(move || {
        w1.dp_ep_agree_step(
            1,
            DpEpRankStepReport {
                generation: 1,
                continuous: true,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let (d0, _) = t0.join().unwrap();
    let (d1, _) = t1.join().unwrap();
    assert_eq!(d0.kind, DpEpStepKind::Done);
    assert_eq!(d1.kind, DpEpStepKind::Done);
    assert_eq!(world.dp_ep_active_epoch(), None);
    assert_eq!(
        dm.active_mode(),
        crate::dual_mode::ExecutionMode::Narrow,
        "Done must reset steady-wide dual-mode back to Narrow before releasing the epoch"
    );
    assert_eq!(
        dm.health_snapshot().stats.wide_to_narrow,
        before + 1,
        "wide_to_narrow must increment exactly once"
    );
}

#[test]
fn compact_packed_terminal_prefill_overlaps_heterogeneously_with_sibling_decode() {
    use super::{
        decide_dp_ep_step, DpEpPackedPrefill, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
    };
    use crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP;

    let reports = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 2048,
            prefill_bypassed: DP_EP_PREFILL_BYPASS_CAP,
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-terminal-prefill-b4-w128-p512".to_string(),
                batch: 4,
                capacity: 512,
                tokens: 364,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 2048,
            decode_graph: Some("decode16".to_string()),
            decode_lanes: 16,
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 2048,
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-terminal-prefill-b8-w128-p1024".to_string(),
                batch: 8,
                capacity: 1024,
                tokens: 728,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 2048,
            decode_graph: Some("decode16".to_string()),
            decode_lanes: 16,
            ..Default::default()
        },
    ];
    let decision = decide_dp_ep_step(&reports);
    assert_eq!(
        decision.kind,
        DpEpStepKind::HeteroMain,
        "packed-terminal-prefill must qualify as terminal FullMainOnly for heterogeneous overlap"
    );
    assert_eq!(
        decision.per_rank_actions,
        vec![
            DpEpRankAction::PackedPrefill("packed-terminal-prefill-b4-w128-p512".to_string()),
            DpEpRankAction::Decode("decode16".to_string()),
            DpEpRankAction::PackedPrefill("packed-terminal-prefill-b8-w128-p1024".to_string()),
            DpEpRankAction::Decode("decode16".to_string()),
        ]
    );

    let narrow_prefill = DpEpPackedPrefill {
        graph: "narrow-packed-terminal-prefill-b4-w128-p512".to_string(),
        batch: 4,
        capacity: 512,
        tokens: 364,
    };
    let non_terminal_prefill = DpEpPackedPrefill {
        graph: "packed_prefill4x512".to_string(),
        batch: 4,
        capacity: 512,
        tokens: 364,
    };
    let narrow_priority = narrow_prefill.priority();
    let non_terminal_priority = non_terminal_prefill.priority();
    assert!(
        narrow_priority > non_terminal_priority,
        "narrow compact packed-terminal-prefill must carry terminal priority ({narrow_priority:?} vs {non_terminal_priority:?})"
    );
}

#[test]
fn dp_ep_publish_kv_headroom_preserves_small_pool_and_watermark_boundaries_and_capacity_updates() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("four-rank world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install DP4-EP4");
    world.init_dp_ep_router(64, 70_000);

    let inspect_rank = |rank: usize| -> (bool, bool) {
        let router = world
            .dp_ep_router
            .get()
            .expect("router installed")
            .lock()
            .unwrap();
        (router.is_kv_tight(rank), router.is_kv_pressured(rank))
    };

    // 1. Production 70,000-page pool: `[20%, next 256-page boundary)` = `14,000..=14,079`
    //    must stay healthy (`!pressured`, `!tight`), while `13,999` enters `pressured`
    //    and `6,999` enters `tight`.
    world.dp_ep_publish_kv_headroom(0, 14_000, 70_000);
    assert_eq!(
        inspect_rank(0),
        (false, false),
        "exact 20% (14,000/70,000) must not be classified as pressured"
    );
    world.dp_ep_publish_kv_headroom(0, 14_079, 70_000);
    assert_eq!(
        inspect_rank(0),
        (false, false),
        "14,079/70,000 (below next 256-page boundary 14,080) must stay healthy"
    );
    world.dp_ep_publish_kv_headroom(0, 13_999, 70_000);
    assert_eq!(
        inspect_rank(0),
        (false, true),
        "13,999/70,000 must be pressured but not tight"
    );
    world.dp_ep_publish_kv_headroom(0, 7_000, 70_000);
    assert_eq!(
        inspect_rank(0),
        (false, true),
        "exact 10% (7,000/70,000) must stay pressured and not tight"
    );
    world.dp_ep_publish_kv_headroom(0, 6_999, 70_000);
    assert_eq!(
        inspect_rank(0),
        (true, true),
        "below 10% (6,999/70,000) must cross into tight"
    );

    // 2. Small pool (`capacity_pages < 2560`, e.g. 100 and 1,000 pages): healthy ranks
    //    (>= 20% free) must NOT be permanently mapped to pressured!
    world.dp_ep_publish_kv_headroom(1, 80, 100);
    assert_eq!(
        inspect_rank(1),
        (false, false),
        "healthy small pool (80/100) must not be pressured"
    );
    world.dp_ep_publish_kv_headroom(1, 20, 100);
    assert_eq!(
        inspect_rank(1),
        (false, false),
        "exact 20% small pool (20/100) must not be pressured"
    );
    world.dp_ep_publish_kv_headroom(1, 15, 100);
    assert_eq!(
        inspect_rank(1),
        (false, true),
        "15/100 small pool must be pressured but not tight"
    );
    world.dp_ep_publish_kv_headroom(1, 9, 100);
    assert_eq!(
        inspect_rank(1),
        (true, true),
        "9/100 small pool must be tight"
    );

    // 3. Capacity denominator change (e.g. boot mapped pages -> live `PagePool::capacity()`)
    //    must always republish even when the quantized bucket index would otherwise match.
    world.dp_ep_publish_kv_headroom(2, 512, 2_000);
    assert_eq!(inspect_rank(2), (false, false));
    world.dp_ep_publish_kv_headroom(2, 512, 4_000);
    assert_eq!(
        inspect_rank(2),
        (false, true),
        "changing capacity_pages from 2,000 to 4,000 at 512 free must republish as pressured"
    );
    world.dp_ep_publish_kv_headroom(2, 512, 6_000);
    assert_eq!(
        inspect_rank(2),
        (true, true),
        "changing capacity_pages to 6,000 at 512 free (<10%) must republish as tight"
    );
}

#[test]
fn compact_packed_encoder_prefill_forms_hetero_encoder_only_wave_without_mixing_decode() {
    use super::{
        decide_dp_ep_step, DpEpPackedPrefill, DpEpPrefillCandidate, DpEpRankAction,
        DpEpRankStepReport, DpEpStepKind,
    };

    let reports = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            zero_live_encoder_graph: Some("prefill512".into()),
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-prefill-b2-w2048-p4096".into(),
                batch: 2,
                capacity: 4096,
                tokens: 3500,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            zero_live_encoder_graph: Some("prefill512".into()),
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-prefill-b4-w1024-p4096".into(),
                batch: 4,
                capacity: 4096,
                tokens: 3200,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            zero_live_encoder_graph: Some("prefill512".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "prefill4096".into(),
                capacity: 4096,
                tokens: 4096,
                complete: false,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            zero_live_encoder_graph: Some("prefill512".into()),
            decode_graph: Some("decode16".into()),
            decode_lanes: 16,
            ..Default::default()
        },
    ];
    let decision = decide_dp_ep_step(&reports);
    assert_eq!(
        decision.kind,
        DpEpStepKind::HeteroMain,
        "compact packed-prefill-b* must form EncoderOnly HeteroMain across mixed packed and single encoder prefills"
    );
    assert_eq!(
        decision.per_rank_actions,
        vec![
            DpEpRankAction::PackedPrefill("packed-prefill-b2-w2048-p4096".into()),
            DpEpRankAction::PackedPrefill("packed-prefill-b4-w1024-p4096".into()),
            DpEpRankAction::Prefill("prefill4096".into()),
            DpEpRankAction::ZeroLive("prefill512".into()),
        ],
        "EncoderOnly packed hetero wave must NEVER mix Decode on rank 3"
    );
    assert_eq!(decision.local_live_tokens, vec![3500, 3200, 4096, 0]);
}

#[test]
fn single_prefill_hetero_wave_cross_mixes_packed_prefill_siblings_of_same_class() {
    use super::{
        decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
    };

    let reports = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8192,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "terminal_prefill2048".into(),
                capacity: 2048,
                tokens: 1800,
                complete: true,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8192,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            packed_prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "packed-terminal-prefill-b2-w2048-p4096".into(),
                capacity: 4096,
                tokens: 3200,
                complete: true,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8192,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            decode_graph: Some("decode16".into()),
            decode_lanes: 16,
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8192,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            ..Default::default()
        },
    ];
    let decision = decide_dp_ep_step(&reports);
    assert_eq!(decision.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        decision.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("terminal_prefill2048".into()),
            DpEpRankAction::PackedPrefill("packed-terminal-prefill-b2-w2048-p4096".into()),
            DpEpRankAction::Decode("decode16".into()),
            DpEpRankAction::ZeroLive("terminal_prefill512".into()),
        ]
    );
    assert_eq!(decision.local_live_tokens, vec![1800, 3200, 16, 0]);
}

#[test]
fn four_way_4k_packed_prefill_falls_back_to_homogeneous_when_hetero_budget_is_12288() {
    use super::{
        decide_dp_ep_step, DpEpPackedPrefill, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
    };

    let reports = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-terminal-prefill-b2-w2048-p4096".into(),
                batch: 2,
                capacity: 4096,
                tokens: 4096,
            }),
            ..Default::default()
        };
        4
    ];
    let decision = decide_dp_ep_step(&reports);
    assert_eq!(
        decision.kind,
        DpEpStepKind::PackedPrefill,
        "4x4096 packed prefill (16384 > 12288) must rescue to homogeneous PackedPrefill instead of dropping rank 3 to ZeroLive"
    );
    assert_eq!(decision.graph, "packed-terminal-prefill-b2-w2048-p4096");
    assert_eq!(decision.local_live_tokens, vec![4096, 4096, 4096, 4096]);
    assert!(decision.per_rank_actions.iter().all(|a| {
        a == &DpEpRankAction::PackedPrefill("packed-terminal-prefill-b2-w2048-p4096".into())
    }));
}

#[test]
fn two_strip_tbo_hetero_packs_mixed_prefills_with_half_strip_budget_and_clamps_legacy() {
    use super::{
        decide_dp_ep_step, DpEpPackedPrefill, DpEpPrefillCandidate, DpEpRankAction,
        DpEpRankStepReport, DpEpStepKind,
    };

    // 1. Two-strip FullMainOnly TBO hetero (`max_local=1023`, `tbo_recv=8192`, `min=1024`):
    //    Strip-0 costs are 1024 + 2048 + 2048 = 5120 <= 8192 (even though actual live tokens
    //    sum to 9448), rank 3 with 1-strip decode16 MUST fall back to two-strip ZeroLive
    //    (`terminal_prefill1024`), and `local_live_tokens` preserves exact actual live tokens.
    let tbo_full_main = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "terminal_prefill2048".into(),
                capacity: 2048,
                tokens: 2048,
                complete: true,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-terminal-prefill-b2-w2048-p4096".into(),
                batch: 2,
                capacity: 4096,
                tokens: 3800,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "terminal_prefill4096".into(),
                capacity: 4096,
                tokens: 3600,
                complete: true,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            decode_graph: Some("decode16".into()),
            decode_lanes: 16,
            ..Default::default()
        },
    ];
    let d1 = decide_dp_ep_step(&tbo_full_main);
    assert_eq!(d1.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d1.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("terminal_prefill2048".into()),
            DpEpRankAction::PackedPrefill("packed-terminal-prefill-b2-w2048-p4096".into()),
            DpEpRankAction::Prefill("terminal_prefill4096".into()),
            DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
        ],
        "two-strip TBO hetero must use two-strip ZeroLive anchor and never mix 1-strip Decode"
    );
    assert_eq!(
        d1.local_live_tokens,
        vec![2048, 3800, 3600, 0],
        "local_live_tokens must carry exact actual live tokens (not half-strip cost)"
    );

    // 2. Two-strip EncoderOnly TBO hetero uses `zero_live_encoder_two_strip_graph`.
    let tbo_encoder = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "prefill4096".into(),
                capacity: 4096,
                tokens: 4096,
                complete: false,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            packed_prefill: Some(DpEpPackedPrefill {
                graph: "packed-prefill-b2-w2048-p4096".into(),
                batch: 2,
                capacity: 4096,
                tokens: 3600,
            }),
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "prefill2048".into(),
                capacity: 2048,
                tokens: 2048,
                complete: false,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            ..Default::default()
        },
    ];
    let d2 = decide_dp_ep_step(&tbo_encoder);
    assert_eq!(d2.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d2.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("prefill4096".into()),
            DpEpRankAction::PackedPrefill("packed-prefill-b2-w2048-p4096".into()),
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::ZeroLive("prefill1024".into()),
        ]
    );
    assert_eq!(d2.local_live_tokens, vec![4096, 3600, 2048, 0]);

    // 3. Clamped legacy TBO (`max_local=1023`, `tbo_recv=0`):
    //    `terminal_prefill2048` + `decode16` stays homogeneous `Prefill` (never deadlocks),
    //    while 1-strip `terminal_prefill512` + `decode16` still forms 1-strip `HeteroMain`.
    let clamped_2048 = vec![
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            prefill_bypassed: crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            prefill_candidates: vec![DpEpPrefillCandidate {
                graph: "terminal_prefill2048".into(),
                capacity: 2048,
                tokens: 2000,
                complete: true,
                native: true,
            }],
            ..Default::default()
        },
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            decode_graph: Some("decode16".into()),
            decode_lanes: 16,
            ..Default::default()
        },
    ];
    let d3 = decide_dp_ep_step(&clamped_2048);
    assert_eq!(
        d3.kind,
        DpEpStepKind::Prefill,
        "clamped TBO (tbo_recv=0) must refuse hetero on >1023 prefill to avoid 2-strip/1-strip deadlock"
    );

    let mut clamped_512 = clamped_2048;
    clamped_512[0].prefill_candidates[0].graph = "terminal_prefill512".into();
    clamped_512[0].prefill_candidates[0].capacity = 512;
    clamped_512[0].prefill_candidates[0].tokens = 400;
    let d4 = decide_dp_ep_step(&clamped_512);
    assert_eq!(
        d4.kind,
        DpEpStepKind::HeteroMain,
        "clamped TBO (max_local=1023) must still allow single-strip <=1023 prefill + decode overlap"
    );
    assert_eq!(
        d4.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("terminal_prefill512".into()),
            DpEpRankAction::Decode("decode16".into()),
        ]
    );
}

#[test]
fn dp_ep_coexec_prefill_elastic_pd_and_zero_waste_fallback() {
    use super::*;
    let mk_coexec_rank = |toks: usize, decode_lanes: usize, hetero_cap: usize, max_local: usize| {
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: hetero_cap,
            ep_max_local_tokens: max_local,
            ep_tbo_hetero_recv_tokens: if max_local > 0 { 8192 } else { 0 },
            ep_prefill_tbo_min_tokens: if max_local > 0 { 1024 } else { 0 },
            ep_coexec_prefill_max_tokens: 2048,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_encoder_two_strip_graph: (max_local > 0).then(|| "prefill1024".into()),
            prefill_candidates: if toks > 0 {
                vec![DpEpPrefillCandidate {
                    graph: "prefill2048".into(),
                    capacity: 2048,
                    tokens: toks,
                    complete: false,
                    native: true,
                }]
            } else {
                Vec::new()
            },
            coexec_prefill_candidates: if toks > 0 {
                vec![DpEpPrefillCandidate {
                    graph: "coexec_prefill2048".into(),
                    capacity: 2048,
                    tokens: toks,
                    complete: true,
                    native: true,
                }]
            } else {
                Vec::new()
            },
            decode_graph: (decode_lanes > 0).then(|| format!("decode{decode_lanes}")),
            decode_lanes,
            ..Default::default()
        }
    };

    // 1. 1P + 3D on a --dp-ep-prefill-tbo package (ep_max_local_tokens=1023):
    //    `coexec_prefill2048` executes 1 strip FullMainOnly alongside 3D Decode!
    let one_p_three_d = vec![
        mk_coexec_rank(2048, 0, 8192, 1023),
        mk_coexec_rank(0, 16, 8192, 1023),
        mk_coexec_rank(0, 16, 8192, 1023),
        mk_coexec_rank(0, 16, 8192, 1023),
    ];
    let d1 = decide_dp_ep_step(&one_p_three_d);
    assert_eq!(d1.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d1.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("coexec_prefill2048".into()),
            DpEpRankAction::Decode("decode16".into()),
            DpEpRankAction::Decode("decode16".into()),
            DpEpRankAction::Decode("decode16".into()),
        ]
    );
    assert_eq!(d1.local_live_tokens, vec![2048, 16, 16, 16]);

    // 2. 2P + 2D under hetero_cap=8192 lets BOTH prefill ranks run `coexec_prefill2048`
    //    alongside both decode ranks; under tight hetero_cap=4096, decode reservation
    //    prevents rank 1 from crowding out ranks 2 & 3!
    let two_p_two_d_8k = vec![
        mk_coexec_rank(2048, 0, 8192, 0),
        mk_coexec_rank(2048, 0, 8192, 0),
        mk_coexec_rank(0, 32, 8192, 0),
        mk_coexec_rank(0, 32, 8192, 0),
    ];
    let d2 = decide_dp_ep_step(&two_p_two_d_8k);
    assert_eq!(d2.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d2.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("coexec_prefill2048".into()),
            DpEpRankAction::Prefill("coexec_prefill2048".into()),
            DpEpRankAction::Decode("decode32".into()),
            DpEpRankAction::Decode("decode32".into()),
        ]
    );

    // Under tight hetero_cap=4096, 2×2048 coexec cannot fit alongside ranks 2 & 3's
    // decode without dropping rank 1's prefill (serializing 2P -> 1P); the
    // zero-regression guard refuses coexec and keeps parallel 2P EncoderOnly `prefill2048`!
    let mut two_p_two_d_4k = vec![
        mk_coexec_rank(2048, 0, 4096, 0),
        mk_coexec_rank(2048, 0, 4096, 0),
        mk_coexec_rank(0, 32, 4096, 0),
        mk_coexec_rank(0, 32, 4096, 0),
    ];
    for r in &mut two_p_two_d_4k {
        r.prefill_bypassed = crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP;
    }
    let d2_tight = decide_dp_ep_step(&two_p_two_d_4k);
    assert_eq!(
        d2_tight.kind,
        DpEpStepKind::HeteroMain,
        "tight hetero_cap=4096 must keep parallel 2P EncoderOnly instead of serializing 2P -> 1P coexec"
    );
    assert_eq!(
        d2_tight.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::ZeroLive("prefill256".into()),
            DpEpRankAction::ZeroLive("prefill256".into()),
        ],
    );

    // 2b. When ALL 4 ranks hold BOTH EncoderOnly prefill AND Decode (4P mixed burst,
    //     zero `ZeroLive` decode siblings), coexec MUST NOT serialize 4 parallel
    //     20-layer EncoderOnly prefills into 1P+3D 40-layer coexec waves!
    let all_four_mixed = vec![
        mk_coexec_rank(2048, 16, 8192, 0),
        mk_coexec_rank(2048, 16, 8192, 0),
        mk_coexec_rank(2048, 16, 8192, 0),
        mk_coexec_rank(2048, 16, 8192, 0),
    ];
    let d2_all4 = decide_dp_ep_step(&all_four_mixed);
    assert_eq!(
        d2_all4.kind,
        DpEpStepKind::Prefill,
        "4P mixed burst with zero ZeroLive decode siblings must stay on fast 4-way EncoderOnly"
    );
    assert_eq!(d2_all4.graph, "prefill2048");

    // 3. Pure 4P + 0D cold burst MUST NOT waste 20 EP-helper layers on coexec_prefill:
    //    stays strictly on fast EncoderOnly `prefill2048`.
    let pure_cold = vec![
        mk_coexec_rank(2048, 0, 8192, 1023),
        mk_coexec_rank(2048, 0, 8192, 1023),
        mk_coexec_rank(2048, 0, 8192, 1023),
        mk_coexec_rank(2048, 0, 8192, 1023),
    ];
    let d3 = decide_dp_ep_step(&pure_cold);
    assert_eq!(d3.kind, DpEpStepKind::Prefill);
    assert_eq!(d3.graph, "prefill2048");

    // 4. Pass 1.5 ride-along: terminal_prefill512 (FullMainOnly) + sibling coexec_prefill2048
    //    + 2D Decode all co-execute in a single wave.
    let mut mixed_term_coexec = vec![
        mk_coexec_rank(0, 0, 8192, 1023),
        mk_coexec_rank(2048, 0, 8192, 1023),
        mk_coexec_rank(0, 16, 8192, 1023),
        mk_coexec_rank(0, 16, 8192, 1023),
    ];
    mixed_term_coexec[0]
        .prefill_candidates
        .push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 400,
            complete: true,
            native: true,
        });
    let d4 = decide_dp_ep_step(&mixed_term_coexec);
    assert_eq!(d4.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d4.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("terminal_prefill512".into()),
            DpEpRankAction::Prefill("coexec_prefill2048".into()),
            DpEpRankAction::Decode("decode16".into()),
            DpEpRankAction::Decode("decode16".into()),
        ]
    );

    // 5. Fail-closed when ep_coexec_prefill_max_tokens=0 (even if candidates present):
    //    NEVER elects coexec_prefill2048 and NEVER mixes Decode into EncoderOnly TBO wave.
    let mut disabled = one_p_three_d;
    for r in &mut disabled {
        r.ep_coexec_prefill_max_tokens = 0;
        r.prefill_bypassed = crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP;
    }
    let d5 = decide_dp_ep_step(&disabled);
    assert_eq!(d5.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d5.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::ZeroLive("prefill1024".into()),
            DpEpRankAction::ZeroLive("prefill1024".into()),
            DpEpRankAction::ZeroLive("prefill1024".into()),
        ],
        "disabled coexec must stay strictly on 2-strip EncoderOnly without mixing Decode"
    );

    // 6. TBO-only manifest (`ep_hetero_recv_tokens=0`, `ep_tbo_hetero_recv_tokens=8192`)
    //    must still return its computed two-strip `HeteroMain` decision (`#2340` review NOTE 1).
    let mut tbo_only = vec![
        mk_coexec_rank(2048, 0, 0, 1023),
        mk_coexec_rank(0, 0, 0, 1023),
    ];
    for r in &mut tbo_only {
        r.ep_coexec_prefill_max_tokens = 0;
    }
    let d6 = decide_dp_ep_step(&tbo_only);
    assert_eq!(d6.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        d6.per_rank_actions,
        vec![
            DpEpRankAction::Prefill("prefill2048".into()),
            DpEpRankAction::ZeroLive("prefill1024".into()),
        ]
    );
}

#[test]
fn install_parallelism_synchronizes_dual_mode_and_coordinator_across_concurrent_ranks() {
    let contract = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP4-EP4 contract")
    .with_dp_ep_narrow_lanes(32)
    .expect("dual-mode narrow lanes");

    // 128 concurrent 4-rank boot races: EVERY rank returning `Ok(())` from
    // `install_parallelism` must immediately observe BOTH `dp_ep_coordinator`
    // and `dual_mode` (prevents the live boot race where a sibling rank saw
    // `world.dual_mode() == None` in `init_boot_ep_shadow` and skipped shadow
    // registration + graph observer patching).
    for iter in 0..128 {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("four-rank world");
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::with_capacity(4);
        for rank in 0..4usize {
            let w = Arc::clone(&world);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                w.install_parallelism(contract)
                    .expect("concurrent install_parallelism");
                assert!(
                    w.dp_ep_coordinator.get().is_some(),
                    "iter {iter} rank {rank}: dp_ep_coordinator must be initialized before install_parallelism returns"
                );
                assert!(
                    w.dual_mode().is_some(),
                    "iter {iter} rank {rank}: dual_mode must be initialized before install_parallelism returns"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    }

    // Mismatching rank contract still fails closed without replacing the installed contract.
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("four-rank world");
    world
        .install_parallelism(contract)
        .expect("initial install");
    let mismatched = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Contiguous,
        false,
    )
    .expect("mismatched layout");
    let err = world
        .install_parallelism(mismatched)
        .expect_err("contract mismatch must bail");
    assert!(err.to_string().contains("contract mismatch"), "{err}");
    assert_eq!(world.parallelism(), contract);
}
