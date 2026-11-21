//! Four-rank board and launch-gate replay; no device or process-global world.
use super::*;
use crate::rank_group::RankWorld;
use std::sync::Arc;

#[test]
fn mixed_cohorts_agree_across_a_join_and_a_finish_at_16_and_32() {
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
    s.mtp_catalog
        .as_mut()
        .unwrap()
        .graphs
        .retain(|g| g.name == B8_P64 || g.graph.width == 1);
    // Followers would prefer x1 if they priced a packed group locally.
    let (pack, x1) = if rank == 0 {
        (100, 10_000)
    } else {
        (100_000, 100)
    };
    measure(&mut s, pack, x1);
    let mut lives = Vec::new();
    let mut finisher = None;
    for pos in 0..n {
        let mut lane = test_live(pair().0);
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
