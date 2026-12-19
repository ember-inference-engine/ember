//! The prefill and joining-lane plan tests, moved out of `tests.rs` unchanged.
use super::*;
    /// The class order is the launch order: a 40 k-resident hit's turn is
    /// selected before a 400 k giant's, and the hit's smaller measured launch
    /// fits the decode stall budget the giant's does not.
    #[test]
    fn a_hit_turn_is_planned_before_a_cold_giant() {
        let reports = covered_reports(
            1,
            &[
                (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                (2, 400_000, 0, 1_000, Some((0, 2_048))),
            ],
        );
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.classes.get(&1), Some(&LaneClass::InteractiveHit));
        assert_eq!(work.classes.get(&2), Some(&LaneClass::Giant));
        assert_eq!(work.prefill.len(), 1, "{work:?}");
        assert_eq!(work.prefill[0].slot, 1, "the hit is the one turn");
        assert_eq!(work.budget.prefill_tokens, 512);
        assert!(work.budget.stall_us < 150_000);
    }

    /// Every fourth boundary reserves one launch for a waiting giant, so a
    /// queue of hits cannot starve it; the other boundaries serve the hits.
    #[test]
    fn a_giant_is_served_once_every_four_boundaries() {
        for step in 0..8u64 {
            let reports = covered_reports(
                step,
                &[
                    (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                    (2, 400_000, 0, 1_000, Some((0, 2_048))),
                ],
            );
            let plan = plan_step(&reports);
            let work = plan.work.expect("a prefill decision");
            let slots: Vec<i64> = work.prefill.iter().map(|turn| turn.slot).collect();
            if step % GIANT_TURN_EVERY == 0 {
                assert_eq!(slots.first(), Some(&2), "step {step}: the giant's credit");
            } else {
                assert_eq!(
                    slots,
                    vec![1],
                    "step {step}: the hit advances, the giant waits"
                );
            }
        }
    }

    /// A lane that has already launched rungs yields to one that has not: a
    /// long ladder cannot take every boundary's single turn. Both lanes are
    /// cold here, so class order does not decide it.
    #[test]
    fn a_lane_that_has_not_advanced_goes_before_one_that_has() {
        let mut reports = covered_reports(
            1,
            &[
                (1, 20_000, 0, 9_000, Some((0, 1_024))),
                (2, 20_000, 0, 1_000, Some((0, 1_024))),
            ],
        );
        for report in &mut reports {
            report.prefill.get_mut(&2).unwrap().launched = 5;
        }
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill[0].slot, 1, "the less-advanced lane goes first");
        // The two 1024-token launches (178 ms) exceed the 1-lane stall budget,
        // so only the first is selected; the older lane waits its turn.
        assert_eq!(work.prefill.len(), 1);
    }

    /// A drained world has no decode lane to stall: every joining lane's whole
    /// ladder is the step, listed in class order, and the budget does not bind.
    #[test]
    fn a_drained_world_lists_every_ladder_in_class_order() {
        let reports: Vec<StepReport> = (0..DEGREE)
            .map(|_| {
                prefilling(
                    report(1, &[lane(1, 40_000), lane(2, 0)]),
                    &[
                        (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                        (2, 400_000, 0, 1_000, Some((0, 2_048))),
                    ],
                )
            })
            .collect();
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert!(work.drained);
        let slots: Vec<i64> = work.prefill.iter().map(|turn| turn.slot).collect();
        assert_eq!(
            slots,
            vec![1, 2],
            "the hit's ladder runs before the giant's"
        );
        assert_eq!(work.budget.stall_us, 0, "no decode lane is stalled");
        assert_eq!(work.budget.decode_rows, 0);
    }

    /// A ladder every rank finished is `ready`, never a turn: the serving path
    /// adopts it after this plan, and the plan names no launch for it.
    #[test]
    fn a_finished_ladder_is_ready_and_not_a_turn() {
        let reports: Vec<StepReport> = (0..DEGREE)
            .map(|_| {
                prefilling(
                    report(1, &[lane(1, 40_000)]),
                    &[(1, 45_000, 40_000, 9_000, None)],
                )
            })
            .collect();
        let plan = plan_step(&reports);
        let work = plan.work.expect("a readiness decision");
        assert!(work.prefill.is_empty());
        assert_eq!(work.ready, vec![1]);
        assert!(work.waiting.is_empty(), "a finished ladder is not waiting");
    }

    /// A step with no joining lane carries no work at all, so the no-join path
    /// is byte-identical to #449's plan.
    #[test]
    fn a_step_with_no_joining_lane_carries_no_work() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut report = report(1, &[lane(0, 0)]);
            report.cover = vec![CoverGroup {
                slots: vec![0].into(),
                width: 1,
            }]
            .into();
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert!(plan.work.is_none());
    }

    /// The ranks must stage the same rung. One rank's different end is a typed
    /// step failure, never a turn on the peers.
    #[test]
    fn a_divergent_prefill_window_fails_the_step() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_000, 40_512)))]);
        reports[2]
            .prefill
            .get_mut(&1)
            .unwrap()
            .next
            .as_mut()
            .unwrap()
            .end = 40_510;
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Window { slot: 1 }))
        );
        assert!(plan.work.is_none(), "a failed plan carries no turn list");
    }

    /// A lane a rank does not report as prefilling has already been adopted
    /// there; a turn on the peers would launch a shape it cannot pair. The
    /// design's remedy is a world retirement, not a turn and not a wave
    /// failure: every rank ends the lane with the typed `lane_retired` frame.
    #[test]
    fn a_partial_prefill_lane_is_retired_on_every_rank() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_000, 40_512)))]);
        reports[3].prefill.remove(&1);
        let plan = plan_step(&reports);
        assert_eq!(plan.retire.get(&1), Some(&RetireReason::Lost));
        assert!(!plan.launches_lane(1));
        assert!(
            plan.work.is_none(),
            "no turn is planned for the retired lane"
        );
    }

    /// A ladder that completed on one rank while that rank holds a world fact
    /// is not a world-ready lane: the peers may already have adopted it. The
    /// plan neither retires it (the fact is applied at a later plan) nor names
    /// a turn for it; it names the slot as waiting so the serving path keeps
    /// it joining after it applies the fact.
    #[test]
    fn a_held_completed_lane_is_not_retired_and_not_ready() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, None)]);
        reports[0].prefill.get_mut(&1).unwrap().held = true;
        for report in reports.iter_mut().skip(1) {
            report.prefill.remove(&1);
        }
        let plan = plan_step(&reports);
        assert!(!plan.retires(1), "a held lane is not lost");
        assert_eq!(plan.retire.get(&1), None);
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty());
        assert!(work.ready.is_empty());
        assert_eq!(work.waiting, vec![1], "the plan names the wait explicitly");
    }

    /// A joining lane's ladder is staged before the plan. When the ranks
    /// reserved the same span, the plan restores it: the turn starts at the
    /// cache's prefix, so only the suffix is prefilled.
    #[test]
    fn a_hit_join_is_planned_from_the_cached_prefix() {
        let mut reports =
            covered_reports(1, &[(1, 165_000, 164_000, 9_000, Some((164_000, 164_512)))]);
        for report in &mut reports {
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), Some(164_000));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.prefix(1),
            Some(164_000),
            "the world-agreed span is the ladder's start"
        );
        let work = plan.work.expect("a prefill decision");
        assert!(work.restage.is_empty());
        assert_eq!(work.prefill.len(), 1);
        assert_eq!(work.prefill[0].slot, 1);
        assert_eq!(
            (work.prefill[0].start, work.prefill[0].end),
            (164_000, 164_512),
            "only the suffix is staged"
        );
        assert_eq!(
            work.classes.get(&1),
            Some(&LaneClass::InteractiveHit),
            "a 1 k suffix on a 164 k resident prefix is the interactive class"
        );
    }

    /// A join no rank could restore runs the full ladder from token zero: the
    /// miss is the shape every rank can execute.
    #[test]
    fn a_miss_join_is_planned_from_token_zero() {
        let mut reports = covered_reports(1, &[(1, 165_000, 0, 9_000, Some((0, 1_024)))]);
        for report in &mut reports {
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), None);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.prefix(1), Some(0));
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill[0].start, 0);
        assert!(work.restage.is_empty());
        assert_eq!(plan.admission.restore(LaneKey::new(7, 1)), Some(None));
    }

    /// One rank missed the prefix the others reserved. The world demotes the
    /// lane to token zero (`plan_admission`), and the plan marks it for a
    /// re-stage instead of launching a suffix rung its peers did not stage: the
    /// hit ranks' ladders start at 164 k, the miss rank's at zero. The next
    /// plan prices the miss ladder's first rung; that is the two-boundary
    /// handshake.
    #[test]
    fn a_disagreeing_restored_prefix_is_demoted_and_restaged() {
        let mut reports =
            covered_reports(1, &[(1, 165_000, 164_000, 9_000, Some((164_000, 164_512)))]);
        // The world's admission reports, then rank 1's local miss: the same
        // lane, a different reserved span.
        for (rank, report) in reports.iter_mut().enumerate() {
            let hit = (rank != 1).then_some(164_000);
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), hit);
            if rank == 1 {
                report.lanes.get_mut(&1).unwrap().prefix_len = 0;
                let view = report.prefill.get_mut(&1).unwrap();
                view.prefix_len = 0;
                view.next = Some(PrefillWindow {
                    start: 0,
                    end: 1_024,
                    cost_us: crate::continuous::prefill_launch_cost_us(1_024),
                });
            }
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None, "a demotion is not a step failure");
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, 1)),
            Some(None),
            "one rank's disagreement is the world miss"
        );
        assert_eq!(
            plan.prefix(1),
            Some(0),
            "the plan names the miss the re-staged ladder runs"
        );
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty(), "no rank launches a divergent rung");
        assert_eq!(work.restage, vec![1]);
        assert!(work.ready.is_empty());
        assert_eq!(work.classes.get(&1), Some(&LaneClass::Giant));
    }

    /// The speculative restore state is part of the admission decision: the
    /// same token span on two ranks is not the same restore when the block
    /// base, Engram rows or positions differ. The world runs the miss and the
    /// serving path re-stages the lane, exactly as it does for a prefix miss.
    #[test]
    fn a_disagreeing_mtp_state_is_demoted_and_restaged() {
        let slot = 1i64;
        let state = MtpState {
            state_slot: 1,
            execution_rows: 8,
            engram_rows: 96,
            positions: (164_000, 164_512),
        };
        let mut reports = covered_reports(
            1,
            &[(slot, 165_000, 164_000, 9_000, Some((164_000, 164_512)))],
        );
        for (rank, report) in reports.iter_mut().enumerate() {
            let key = LaneKey::new(report.generation, slot as usize);
            report.admission.hits.insert(key, Some(164_000));
            // Rank 2 staged a different Engram row window for the same prefix:
            // the device shape, not the token count, disagrees.
            report.admission.mtp.insert(
                key,
                Some(MtpState {
                    engram_rows: if rank == 2 { 64 } else { 96 },
                    ..state
                }),
            );
            report.prefill.get_mut(&slot).unwrap().mtp = Some(state);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None, "an unlaunched mismatch is a demotion");
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, slot as usize)),
            Some(None),
            "the MTP state disagreement is a world miss"
        );
        assert_eq!(plan.prefix(slot), Some(0));
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty());
        assert_eq!(work.restage, vec![slot]);
    }

    /// A state disagreement the plan could not see before a rung launched has
    /// no repair: two in-flight device shapes cannot be re-staged.
    #[test]
    fn a_divergent_mtp_state_after_a_launch_fails_the_step() {
        let slot = 1i64;
        let state = MtpState {
            state_slot: 1,
            execution_rows: 8,
            engram_rows: 96,
            positions: (40_512, 41_024),
        };
        let mut reports =
            covered_reports(1, &[(slot, 45_000, 40_000, 9_000, Some((40_512, 41_024)))]);
        for report in reports.iter_mut() {
            let key = LaneKey::new(report.generation, slot as usize);
            report.admission.hits.insert(key, Some(40_000));
            report.admission.mtp.insert(key, Some(state));
            report.prefill.get_mut(&slot).unwrap().mtp = Some(state);
        }
        reports[1].prefill.get_mut(&slot).unwrap().mtp = Some(MtpState {
            state_slot: 9,
            ..state
        });
        for report in reports.iter_mut().skip(1) {
            report.prefill.get_mut(&slot).unwrap().launched = 1;
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Mtp { slot }))
        );
        assert!(plan.work.is_none());
    }

    /// A prefix disagreement after a rung launched has two in-flight shapes and
    /// no repair: the step fails typed rather than re-staging a ladder the
    /// peers have already advanced.
    #[test]
    fn a_divergent_restored_prefix_after_a_launch_fails_the_step() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_512, 41_024)))]);
        reports[1].lanes.get_mut(&1).unwrap().prefix_len = 0;
        let view = reports[1].prefill.get_mut(&1).unwrap();
        view.prefix_len = 0;
        view.launched = 1;
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Prefix { slot: 1 }))
        );
        assert!(plan.work.is_none(), "a failed plan carries no turn list");
    }

    /// A demoted join keeps its class and its `ready` list is untouched: the
    /// re-stage is the only decision for that slot.
    #[test]
    fn a_demoted_join_leaves_a_ready_sibling_alone() {
        let mut reports = covered_reports(
            1,
            &[
                (1, 165_000, 164_000, 9_000, Some((164_000, 164_512))),
                (2, 20_000, 0, 1_000, None),
            ],
        );
        for (rank, report) in reports.iter_mut().enumerate() {
            report.admission.hits.insert(
                LaneKey::new(report.generation, 1),
                (rank != 3).then_some(164_000),
            );
            if rank == 3 {
                report.lanes.get_mut(&1).unwrap().prefix_len = 0;
                report.prefill.get_mut(&1).unwrap().prefix_len = 0;
            }
        }
        let plan = plan_step(&reports);
        let work = plan.work.expect("a work decision");
        assert_eq!(work.restage, vec![1]);
        assert_eq!(work.ready, vec![2], "the finished ladder still adopts");
    }

    /// The work is a pure function of the reports: the same inputs give the
    /// same ordered turns, the token sum is the budget, and the priced launches
    /// fit the stall budget (or the single progress turn does not).
    #[test]
    fn the_prefill_work_is_a_pure_function_of_the_reports() {
        let mut entries = Vec::new();
        for slot in 1..=16i64 {
            let prompt_len = 8_000 + slot as usize * 20_000;
            let prefix_len = if slot % 3 == 0 {
                0
            } else {
                40_000.min(prompt_len)
            };
            let start = prefix_len;
            let tokens = 128 * (1 + slot as usize % 8);
            entries.push((
                slot,
                prompt_len,
                prefix_len,
                slot as u64 * 1_000,
                Some((start, start + tokens)),
            ));
        }
        let reports = covered_reports(2, &entries);
        let forward = plan_step(&reports);
        let mut reversed = reports.clone();
        reversed.reverse();
        let backward = plan_step(&reversed);
        assert_eq!(
            forward.work, backward.work,
            "the order is a function of the inputs"
        );
        let work = forward.work.expect("a prefill decision");
        assert!(!work.classes.is_empty());
        assert_eq!(
            work.prefill.iter().map(|turn| turn.tokens).sum::<usize>(),
            work.budget.prefill_tokens
        );
        let spent: u64 = work.prefill.iter().map(|turn| turn.cost_us).sum();
        assert!(
            spent <= work.budget.stall_us || work.prefill.len() == 1,
            "{spent} > {} with {} turns",
            work.budget.stall_us,
            work.prefill.len()
        );
        let mut seen = BTreeSet::new();
        for turn in &work.prefill {
            assert!(
                seen.insert(turn.slot),
                "slot {} is planned twice",
                turn.slot
            );
        }
    }

    /// At least one turn always advances, even when its measured launch alone
    /// exceeds the whole stall budget.
    #[test]
    fn the_first_turn_runs_even_when_it_exceeds_the_stall_budget() {
        let reports = covered_reports(1, &[(1, 400_000, 0, 1_000, Some((0, 4_096)))]);
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill.len(), 1);
        assert!(work.prefill[0].cost_us > work.budget.stall_us);
    }
