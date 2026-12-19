//! Four-rank board and launch-gate replay; no device or process-global world.
use super::*;
use crate::rank_group::RankWorld;
use std::sync::Arc;

#[test]
fn the_next_wave_prices_from_the_leaders_pre_idle_observations() {
    use crate::mtp_serve::{RoundCosts, ROUND_COST_TTL};
    use std::time::Instant;

    let graph = "packed-speculative1x8-drafts7-tokens8";
    let now = Instant::now();
    let mut leader = wide_replay();
    leader.world = true;
    leader.measured_round_costs = RoundCosts::new();
    for _ in 0..3 {
        leader.measured_round_costs.observe_committed_at(
            now,
            graph,
            7500,
            5,
            7,
            4,
            RoundKind::Steady,
            1,
        );
    }
    let warm = leader.measured_round_costs.clone();
    let mut follower = wide_replay();
    follower.world = true;
    follower.rank = 1;
    let empty = Default::default();
    let report = |s: &mut Serving, lives: &[Live]| s.plan_report(lives, &[], 0, false, &empty);
    let idle =
        crate::launch_plan::plan_step(&[report(&mut leader, &[]), report(&mut follower, &[])]);
    assert!(idle.world_idle);
    leader.begin_wave(2);
    follower.begin_wave(2);
    let lives = [mtp_advanced_live(41, 7, 32, &[]).0];
    let plan = crate::launch_plan::plan_step(&[
        report(&mut leader, &lives),
        report(&mut follower, &lives),
    ]);
    let prices = plan.round_costs.unwrap();
    assert_eq!(*prices, warm);
    assert_eq!(prices.width_estimate().cost_samples(8), 3);
    assert_eq!(
        prices
            .fresh_window_at(now + ROUND_COST_TTL, graph)
            .unwrap()
            .tokens,
        15
    );
    assert!(prices
        .fresh_window_at(now + ROUND_COST_TTL + Duration::from_nanos(1), graph)
        .is_none());

    // A standalone --rank with no board is reports[0] even if its device
    // rank is nonzero. It must not lose its own table on an idle boundary.
    follower.world = false;
    follower.measured_round_costs = warm.clone();
    let local = crate::launch_plan::plan_step(&[report(&mut follower, &[])]);
    assert_eq!(local.round_costs.as_deref(), Some(&warm));
}

#[test]
fn installed_prices_and_new_observations_are_independent() {
    use crate::mtp_serve::{RoundCosts, RoundKind, ROUND_COST_TTL};
    use std::time::Instant;

    let now = Instant::now();
    let later = now + ROUND_COST_TTL + Duration::from_nanos(1);
    let mut measured = RoundCosts::new();
    measured.observe_at(now, "incumbent", 40, 3, RoundKind::Steady);
    let issued = measured.clone();
    let mut installed = issued.clone();
    measured.observe_at(later, "incumbent", 10, 1, RoundKind::Steady);
    installed.observe_at(now, "challenger", 25, 2, RoundKind::Steady);

    assert_eq!(measured.median_at(later, "incumbent"), Some(10));
    assert_eq!(issued.median_at(now, "incumbent"), Some(40));
    assert_eq!(installed.median_at(later, "incumbent"), None);
    assert_eq!(installed.median_at(now, "challenger"), Some(25));
    assert_eq!(issued.median_at(now, "challenger"), None);
    assert_eq!(measured.median_at(now, "challenger"), None);
}

/// CPU cost of publishing round prices, not the planner or the board wait.
/// Keep the installed tables alive through the leader's next observation so
/// this includes the first write to a shared map as well as all its readers.
#[test]
#[ignore = "opt-in round-cost publication microbenchmark"]
fn round_cost_publication_bench() {
    use crate::mtp_serve::{RoundCosts, RoundKind};
    use crate::serve::tests::alloc_probe::count_allocations;
    use std::hint::black_box;
    use std::time::Instant;

    let mut names: Vec<_> = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/mtp-catalogue-72a332e7.txt"
    ))
    .lines()
    .filter(|name| name.starts_with("packed-speculative"))
    .collect();
    names.sort_by_key(|name| !name.starts_with("packed-speculative1x"));
    let now = Instant::now();
    for size in [7, 20, 30] {
        let mut costs = RoundCosts::new();
        for &name in &names[..size] {
            costs.observe_at(now, name, 7_000, 3, RoundKind::Steady);
        }
        for publish in [false, true] {
            let mut round = || {
                let installed = publish.then(|| {
                    let report = black_box(costs.clone());
                    let plan = black_box(report.clone());
                    std::array::from_fn::<_, 4, _>(|_| black_box(plan.clone()))
                });
                costs.observe_at(now, names[0], 7_100, 4, RoundKind::Steady);
                black_box(installed);
                black_box(&costs);
            };
            for _ in 0..64 {
                round();
            }
            let (count, ()) = count_allocations(&mut round);
            let start = Instant::now();
            for _ in 0..4096 {
                round();
            }
            eprintln!(
                "round-cost shapes={size} publish={publish} ns={} allocations={} bytes={}",
                start.elapsed().as_nanos() / 4096,
                count.allocations,
                count.bytes
            );
        }
    }
}

#[cfg(unix)]
fn raise_nofile_for_wide_world(min_fds: libc::rlim_t) {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `lim` is a valid out-pointer for `getrlimit`/`setrlimit`.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) == 0 && lim.rlim_cur < min_fds {
            lim.rlim_cur = lim.rlim_max.min(min_fds);
            let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &lim);
        }
    }
}

#[test]
fn mixed_cohorts_agree_across_a_join_and_a_finish_at_16_and_32() {
    #[cfg(unix)]
    raise_nofile_for_wide_world(8192);
    // One past `MAX_COHORT_LANES` also exercises the unpriced width-one
    // cover, then crosses back into the priced planner when a lane finishes.
    for n in [16, 32, crate::mtp_serve::MAX_COHORT_LANES + 1] {
        let world =
            RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(15)).unwrap();
        std::thread::scope(|scope| {
            for rank in 0..4 {
                let world = Arc::clone(&world);
                scope.spawn(move || replay(rank, world, n));
            }
        });
        assert!(!world.gate().is_aborted());
    }
}

fn replay(rank: usize, world: Arc<RankWorld>, n: usize) {
    let mut s = wide_replay();
    s.rank = rank;
    s.generation = 11;
    s.world = true;
    s.test_world = Some(Arc::clone(&world));
    let catalog = s.mtp_catalog.as_mut().unwrap();
    catalog.graphs = catalog
        .graphs()
        .iter()
        .filter(|g| g.name == B8_P64 || g.graph.width == 1)
        .cloned()
        .collect();
    // Followers would prefer x1 if they priced a packed group locally.
    let (pack, x1) = if rank == 0 {
        (100, 10_000)
    } else {
        (100_000, 100)
    };
    measure(&mut s, pack, x1);
    let (shared_conn, _shared_peer) = pair();
    let mut lives = Vec::new();
    let mut finisher = None;
    for pos in 0..n {
        let mut lane = test_live(NetConn::new(
            shared_conn.stream.try_clone().expect("lane descriptor"),
        ));
        lane.slot = (n - 1 - pos) as i64;
        lane.resume.generation = 100 + lane.slot;
        lane.streaming = false;
        lane.budget = if pos == 1 { 2 } else { 64 };
        if pos != 5 {
            let (mut sidecar, device) =
                mtp_seam_lane(lane.resume.generation, 1, 7, lane.budget as usize, 512);
            if pos == 1 {
                sidecar.force_width_one = true;
                finisher = Some(device);
            }
            lane.state_arm = StateArm::Speculative;
            lane.out.clone_from(&sidecar.lane.text);
            lane.generated = sidecar.lane.generated;
            lane.pending = i64::from(sidecar.lane.pending.unwrap());
            lane.mtp = Some(sidecar);
        }
        lives.push(lane);
    }

    let outer = s
        .submit_step_plan(
            &lives[..n - 2],
            &lives[n - 2..],
            1,
            false,
            &Default::default(),
        )
        .unwrap();
    assert!(outer.fallback_round && outer.wide_round.is_none());
    if n <= crate::mtp_serve::MAX_COHORT_LANES {
        let local = s.wide_cohort_plan(&lives).unwrap();
        assert_eq!(
            local.groups.iter().any(|g| g.kind == CohortKind::Packed),
            rank == 0
        );
    }
    s.submit_fallback_plan(&lives, 1).unwrap();
    let mut ordinal = 0;
    let gate = world.gate();
    for step in 1..=2 {
        let plan = s.wide_round.take().unwrap();
        assert!(plan.matches(&lives));
        let priced = lives.len() <= crate::mtp_serve::MAX_COHORT_LANES;
        assert_eq!(plan.priced, priced);
        let mut packed_groups = 0;
        let mut finishing_graph = None;
        for group in &plan.groups {
            let rows: Vec<_> = group.lanes.iter().map(|&i| lives[i].slot).collect();
            let dense_name;
            let graph = match group.spec.as_ref() {
                None => {
                    assert_eq!(group.kind, CohortKind::Dense);
                    assert_eq!(rows, [(n - 1 - 5) as i64]);
                    dense_name = s.decode_graph_for(rows.len()).unwrap();
                    dense_name.as_str()
                }
                Some(spec) => {
                    assert_eq!(spec.submitted, (0..rows.len()).collect::<Vec<_>>());
                    assert!(rows.len() <= spec.named.graph.batch);
                    if group.kind == CohortKind::Packed {
                        packed_groups += 1;
                        assert_eq!(spec.named.name, B8_P64);
                    } else {
                        assert_eq!(spec.named.name, "speculative8x1");
                    }
                    if step == 1 && group.lanes.contains(&1) {
                        assert_eq!(group.kind, CohortKind::WidthOne);
                        finishing_graph = Some(&spec.named);
                    }
                    spec.named.name.as_str()
                }
            };
            let identity = ember_cuda::LaunchIdentity::new(s.generation, ordinal, graph);
            let shape =
                ember_cuda::BatchFingerprint::new_with_slots(rows.len(), &[rows.len()], &rows);
            gate.wait(rank, identity, shape).unwrap();
            ordinal += 1;
        }
        if priced {
            assert!(
                packed_groups >= 2,
                "expected split packed work at {} lanes",
                lives.len()
            );
        } else {
            assert_eq!(packed_groups, 0);
        }
        if step == 1 {
            let named = finishing_graph.unwrap();
            let lane = &mut lives[1];
            let sidecar = lane.mtp.as_mut().unwrap();
            let record = finisher
                .take()
                .unwrap()
                .round(&named.graph, &sidecar.limits, &[], 0, 17);
            let outcome = sidecar.commit(&named.graph, 1, &record, 17).unwrap();
            apply_mtp_outcome(
                lane,
                &outcome,
                &wire_tokenizer(),
                &mut s.metrics,
                1,
                &named.name,
            )
            .unwrap();
            assert!(lane.done);
            lives.retain(|l| !l.done);
            assert!(!plan.matches(&lives));
            let next = s
                .submit_step_plan(&lives, &[], 2, false, &Default::default())
                .unwrap();
            assert!(!next.fallback_round);
            assert_eq!(lives.len(), n - 1);
        }
    }

    // Matching physical slots alone are not sufficient: one peer lost a sidecar.
    // No rank should launch or repair those rows from its own catalogue.
    if rank == 2 {
        lives[0].mtp = None;
    }
    let error = s
        .submit_step_plan(&lives, &[], 3, false, &Default::default())
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<crate::launch_plan::StepFailure>(),
        Some(crate::launch_plan::StepFailure::WideState { rank: 2 })
    ));
}
