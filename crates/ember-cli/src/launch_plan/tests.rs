//! The launch-plan tests, moved out of `launch_plan.rs` unchanged.
    use super::*;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    pub(super) const DEGREE: usize = 4;

    fn lane(slot: i64, prefix_len: usize) -> (i64, LaneReport) {
        (slot, LaneReport::live(slot, prefix_len))
    }

    pub(super) fn report(step: u64, lanes: &[(i64, LaneReport)]) -> StepReport {
        StepReport {
            generation: 7,
            step,
            lanes: lanes.iter().cloned().collect(),
            backing_pages: Some(128),
            ..StepReport::default()
        }
    }

    /// A fixed, rank-independent event hash for the soak.
    fn soak_hash(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// The span `rank` reserved for `slot` in the soak. Slot 0 is the same
    /// non-zero span on every rank (a world hit), slot 1 is a miss, slot 2 is
    /// two **different** non-zero spans (the post-demotion prefix case), and
    /// the rest are rank-independent.
    fn soak_prefix(round: u64, slot: i64, rank: usize) -> usize {
        match slot % 4 {
            0 => 128 * (1 + (soak_hash(round.wrapping_add(slot as u64)) % 3) as usize),
            1 => 0,
            2 => {
                if rank.is_multiple_of(2) {
                    160
                } else {
                    128
                }
            }
            _ => 64 * (1 + (soak_hash(round ^ slot as u64) % 4) as usize),
        }
    }

    fn soak_hit(round: u64, slot: i64, rank: usize) -> Option<usize> {
        let prefix = soak_prefix(round, slot, rank);
        (prefix > 0).then_some(prefix)
    }

    /// The admission decision every rank will apply to `slot` this round.
    fn soak_decision(round: u64, slot: i64) -> Option<Option<usize>> {
        let reports: Vec<AdmissionReport> = (0..DEGREE)
            .map(|rank| AdmissionReport {
                hits: [(LaneKey::new(7, slot as usize), soak_hit(round, slot, rank))].into(),
                ..AdmissionReport::default()
            })
            .collect();
        plan_admission(&reports).restore(LaneKey::new(7, slot as usize))
    }

/// The terminal decision the plan names for each retired lane, as the
/// serving path's rank-independent bytes: a client retirement writes no
/// frame, a lost lane and a refused state transfer have typed displays.
/// An every-rank loss keeps each rank's own lane-local refusal, which the
/// plan does not name; the soak never produces one. The serving tests
/// compare the real socket bytes; this is the same decision the soak
/// compares on every rank.
fn soak_terminal(plan: &StepPlan) -> Vec<(i64, &'static str)> {
    plan.retire
        .iter()
        .map(|(&slot, reason)| {
            let end = match reason {
                RetireReason::Client | RetireReason::ClientWithCheckpoint(_) => "",
                RetireReason::Lost => "lane_retired",
                RetireReason::Failed => "",
                RetireReason::RestoreRefused => "world_restore_refused",
                RetireReason::PoolExhausted => "kv_pool_pages_exhausted",
            };
            (slot, end)
        })
        .collect()
}

    /// The review's prefetch bullet: rank 3's local lookahead verdict refuses
    /// the successor. The plan drops the prefetch for the whole world and every
    /// rank launches only the step's decode.
    #[test]
    fn a_divergent_prefetch_verdict_drops_the_successor_for_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.prefetch = rank != 3;
            let mut report = report(9, &[(0, lane)]);
            report.prefetch_allowed = rank != 3;
            report.prefetch_graph = Some("decode1".to_string());
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert!(plan.prefetch.is_none(), "{plan:?}");
        // With the local refusal cleared, the successor is planned for all.
        reports[3].lanes.get_mut(&0).unwrap().prefetch = true;
        reports[3].prefetch_allowed = true;
        let plan = plan_step(&reports);
        let prefetch = plan.prefetch.as_ref().expect("a planned successor");
        assert_eq!(prefetch.graph, "decode1");
        assert_eq!(prefetch.slots, vec![0]);
    }

    /// The review's prefix bullet: rank 1's cache lacks the prefix, so the
    /// world minimum is 0 and every rank runs the full prefill ladder.
    #[test]
    fn a_prefix_hit_is_world_wide_or_not_at_all() {
        let reports = vec![
            report(1, &[lane(0, 4096)]),
            report(1, &[lane(0, 0)]),
            report(1, &[lane(0, 4096)]),
            report(1, &[lane(0, 2048)]),
        ];
        let plan = plan_step(&reports);
        assert_eq!(plan.prefix(0), Some(0));

        let admission = plan_admission(&[
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), None)].into(),
                ..AdmissionReport::default()
            },
        ]);
        assert_eq!(admission.restore(LaneKey::new(7, 0)), Some(None));
        let admission = plan_admission(&[
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
        ]);
        assert_eq!(admission.restore(LaneKey::new(7, 0)), Some(Some(4096)));
    }

    /// A wave hit whose ranks reserved **different non-zero spans** is a world
    /// miss. The plan's prefix must be the span the demoted lane will execute
    /// (zero), not the pre-demotion world minimum: `apply_wave_restore` zeroes
    /// the lane, and `prefill_stage_ladder` refuses a plan that still names a
    /// positive span this rank no longer holds. The step-0 report is submitted
    /// before that demotion, so the planner applies it to the prefix map.
    #[test]
    fn a_demoted_wave_hit_plans_the_prefix_the_lane_will_execute() {
        let mut reports = Vec::new();
        for reserved in [4096usize, 2048] {
            let mut report = report(0, &[lane(0, reserved)]);
            report.admission = AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(reserved))].into(),
                ..AdmissionReport::default()
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, 0)),
            Some(None),
            "different non-zero reservations are the world miss"
        );
        assert_eq!(
            plan.prefix(0),
            Some(0),
            "the plan names the span the demoted ladder will run, not the \
             pre-demotion minimum"
        );

        // A world-wide hit keeps its span: the plan is the executed restore.
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut report = report(0, &[lane(0, 4096)]);
            report.admission = AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.admission.restore(LaneKey::new(7, 0)), Some(Some(4096)));
        assert_eq!(plan.prefix(0), Some(4096));
    }

    /// The review's placement bullet: rank 0 backs fewer pages than its peers.
    /// The plan carries the world minimum, and the cover is the leader's.
    #[test]
    fn a_rank_with_fewer_pages_sets_the_world_backing_and_the_leader_sets_the_cover() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut report = report(3, &[lane(0, 0), lane(1, 0)]);
            report.backing_pages = Some(if rank == 1 { 94_045 } else { 94_063 });
            report.cover = vec![CoverGroup {
                slots: vec![0, 1],
                width: 2,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.backing_pages, Some(94_045));
        assert_eq!(plan.groups(), vec![2]);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode2".to_string(),
                slots: vec![0, 1],
            }]
        );
    }

    /// The restore is a decision per lane, not per cohort: two lanes every
    /// rank reserved restore even though a third lane is missing on one rank.
    /// Only the lane some rank cannot restore is demoted (and counted as a
    /// world miss). The pre-fix acceptance replay's 26 `plan` misses were the
    /// one-lane waves that never reached this planner at all; this test pins
    /// the planner half of the fix, and the front-tag test pins the dispatch
    /// half.
    // `AdmissionReport` gains fields only through its `Default`, so the test
    // stays a pure planner check.
    #[test]
    fn a_mixed_cohort_restores_every_lane_every_rank_reserved() {
        let lane0 = LaneKey::new(12, 0);
        let lane1 = LaneKey::new(12, 1);
        let lane2 = LaneKey::new(12, 2);
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut hits = BTreeMap::from([(lane0, Some(4096)), (lane1, Some(8192))]);
            hits.insert(lane2, (rank != 3).then_some(2048));
            reports.push(AdmissionReport {
                hits,
                ..AdmissionReport::default()
            });
        }
        let admission = plan_admission(&reports);
        assert_eq!(admission.restore(lane0), Some(Some(4096)));
        assert_eq!(admission.restore(lane1), Some(Some(8192)));
        assert_eq!(admission.restore(lane2), Some(None));

        // A one-lane cohort is the same decision: the lane every rank
        // reserved restores and no other lane can suppress it.
        let only = LaneKey::new(13, 0);
        let admission = plan_admission(
            &(0..DEGREE)
                .map(|_| AdmissionReport {
                    hits: [(only, Some(163_968))].into(),
                    ..AdmissionReport::default()
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(admission.restore(only), Some(Some(163_968)));
    }

    #[test]
    fn the_plan_carries_the_leaders_padded_cover_and_every_rank_stages_it() {
        let slots: Vec<i64> = (0..5).collect();
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let lanes: Vec<(i64, LaneReport)> = slots.iter().map(|slot| lane(*slot, 0)).collect();
            let mut report = report(4, &lanes);
            // Rank 0's table prices one `decode16` launch for five rows; the
            // followers' tables would have preferred the exact decomposition.
            report.cover = if rank == 0 {
                vec![CoverGroup {
                    slots: slots.clone(),
                    width: 16,
                }]
            } else {
                vec![
                    CoverGroup {
                        slots: vec![0, 1, 2, 3],
                        width: 4,
                    },
                    CoverGroup {
                        slots: vec![4],
                        width: 1,
                    },
                ]
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.cover,
            vec![CoverGroup {
                slots: slots.clone(),
                width: 16,
            }],
            "the leader's cover is the plan's"
        );
        assert_eq!(
            plan.cover_launches(&slots),
            Ok(vec![crate::decode_cover::CoverLaunch {
                width: 16,
                live: 5,
            }])
        );
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode16".to_string(),
                slots,
            }]
        );
    }

    /// A plan names launch rows, not just widths. A decomposition keeps one
    /// ordered launch per group; a row the plan names but this step does not
    /// stage is trimmed at the group's planned width (a padded launch, never a
    /// locally priced one); a staged row the plan does not name is the typed
    /// failure the serving path fails the step with.
    #[test]
    fn a_cover_is_a_launch_list_only_for_the_rows_it_partitions() {
        let mut report = report(6, &[lane(0, 0), lane(1, 0), lane(2, 0)]);
        report.cover = vec![
            CoverGroup {
                slots: vec![0, 1],
                width: 2,
            },
            CoverGroup {
                slots: vec![2],
                width: 1,
            },
        ];
        let plan = plan_step(&[report.clone(), report.clone(), report.clone(), report]);
        assert_eq!(
            plan.cover_launches(&[0, 1, 2]),
            Ok(vec![
                crate::decode_cover::CoverLaunch { width: 2, live: 2 },
                crate::decode_cover::CoverLaunch { width: 1, live: 1 },
            ])
        );
        // A joining lane that has not finished prefilling, or a lane the world
        // retired at the boundary, leaves the plan's rows unlaunched. The
        // group keeps the lead's width; nothing prices the local table.
        assert_eq!(
            plan.cover_launches(&[0, 1]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 2, live: 2 }]),
            "the plan's group stages its present rows at the planned width"
        );
        assert_eq!(
            plan.cover_launches(&[0]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 2, live: 1 }]),
            "a padded group stays the plan's launch, not a width to re-partition"
        );
        assert_eq!(
            plan.cover_launches(&[0, 1, 2, 3]),
            Err(CoverFailure::UnplannedRow { slot: 3 }),
            "a staged row the plan does not name fails the step typed"
        );
    }

    /// The plan decision is typed: a cover the world cannot launch is a
    /// `StepFailure` on every rank's copy instead of an empty cover the caller
    /// fills from a local table.
    #[test]
    fn an_inconsistent_leader_cover_is_a_typed_plan_failure() {
        let build = |cover: Vec<CoverGroup>, lanes: &[(i64, LaneReport)]| {
            let mut report = report(9, lanes);
            report.cover = cover;
            plan_step(&[report.clone(), report.clone(), report.clone(), report])
        };
        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 9],
                width: 16,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(plan.cover, Vec::new());
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::UnreportedSlot { slot: 9 })),
            "a cover naming a row the leader did not report is refused"
        );

        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 0],
                width: 2,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::DuplicateSlot { slot: 0 }))
        );

        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 1],
                width: 1,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::WidthBelowRows {
                index: 0,
                width: 1,
                rows: 2
            }))
        );
    }

    /// The cover is built after the lane/retire decision. A row one rank
    /// retires at this boundary leaves the leader's group at the same width;
    /// the plan's cover names only the world's live rows, so the step still
    /// launches the lead's shape.
    #[test]
    fn a_retired_row_is_trimmed_before_the_plan_is_launched() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lanes = vec![lane(0, 0), lane(1, 0), lane(2, 0)];
            if rank == 1 {
                lanes[2].1.retire = true;
            }
            let mut report = report(5, &lanes);
            report.cover = vec![CoverGroup {
                slots: vec![0, 1, 2],
                width: 4,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.cover,
            vec![CoverGroup {
                slots: vec![0, 1],
                width: 4,
            }],
            "the retired row leaves the group; the group keeps the lead's width"
        );
        assert_eq!(
            plan.cover_launches(&[0, 1]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 4, live: 2 }])
        );
    }

    /// The plan carries the arm each lane runs, agreed across ranks. A mixed
    /// cohort is legitimate: a spec-prefilled lane and a dense lane fold to two
    /// arms while the aggregate `arm` stays the leader's floor. A rank that
    /// disagrees about one lane keeps that slot out of `arms` rather than
    /// publishing an arm its peer does not run.
    #[test]
    fn the_plan_carries_each_lanes_own_arm() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut spec = LaneReport::live(0, 0);
            spec.arm = Some(SpecArm::Speculative);
            let mut dense = LaneReport::live(1, 0);
            dense.arm = Some(SpecArm::Dense);
            reports.push(report(11, &[(0, spec), (1, dense)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.arms,
            SlotMap::from([(0, SpecArm::Speculative), (1, SpecArm::Dense)])
        );

        // Rank 2 saw the other state machine for slot 1: no world-agreed arm.
        reports[2]
            .lanes
            .get_mut(&1)
            .expect("rank 2 names slot 1")
            .arm = Some(SpecArm::Speculative);
        let plan = plan_step(&reports);
        assert_eq!(plan.arms.get(&0).copied(), Some(SpecArm::Speculative));
        assert!(!plan.arms.contains_key(&1), "a disagreement is not an arm");
    }

    /// The review's arm bullet: rank 2 measured a slower dense step and would
    /// take the dense arm alone. The plan's table is the leader's, so both
    /// ranks take the same arm.
    #[test]
    fn the_arm_comes_from_the_leaders_measured_table() {
        let seeded = DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000);
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut report = report(2, &[lane(0, 0)]);
            report.acceptance = Some(AcceptanceEstimate::observed(4, 3));
            report.costs = Some(if rank == 2 {
                DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000)
            } else {
                seeded.clone()
            });
            reports.push(report);
        }
        let mut leader_rounds = crate::mtp_serve::RoundCosts::new();
        leader_rounds.observe(
            "speculative2x8",
            9_000,
            3,
            crate::mtp_serve::RoundKind::Steady,
        );
        let mut follower_rounds = crate::mtp_serve::RoundCosts::new();
        follower_rounds.observe(
            "speculative2x8",
            30_000,
            3,
            crate::mtp_serve::RoundKind::Steady,
        );
        reports[0].round_costs = Some(leader_rounds.clone());
        reports[1].round_costs = Some(follower_rounds);
        let plan = plan_step(&reports);
        assert_eq!(plan.costs, Some(seeded));
        assert_eq!(plan.round_costs.as_ref(), Some(&leader_rounds));
        let arm = plan.costs.unwrap().arm(1, Some(1.0)).0;
        assert_eq!(arm, SpecArm::Speculative);
    }

    /// The review's client-event bullet: rank 1 sees its client disconnect one
    /// step later. The plan retires the lane on every rank at the same
    /// boundary; no rank launches it and the request finishes.
    #[test]
    fn a_late_disconnect_retires_the_lane_on_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.retire = rank == 1;
            reports.push(report(6, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, Vec::<i64>::new());
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Client));
        assert!(plan.prefetch.is_none());
        assert!(plan.launches(decode1).is_empty());
    }

/// A client cut may settle the prompt checkpoint only when every rank
/// reports the same accepted span. A disagreeing (unequal or zero) span is
/// a release on every rank: no rank publishes its local snapshot.
#[test]
fn a_client_cut_publishes_only_the_endpoint_every_rank_reports() {
    let cases = [
        ("no checkpoint anywhere", [0usize; 4], RetireReason::Client),
        (
            "every rank accepted the same span",
            [128usize; 4],
            RetireReason::ClientWithCheckpoint(128),
        ),
        (
            "unequal non-zero spans",
            [128, 128, 256, 128],
            RetireReason::Client,
        ),
        (
            "one rank is ready, the rest are not",
            [128, 0, 0, 0],
            RetireReason::Client,
        ),
    ];
    for (label, spans, expected) in cases {
        let mut reports = Vec::new();
        for (rank, cut_span) in spans.iter().copied().enumerate() {
            let mut lane = LaneReport::live(0, 0);
            lane.retire = rank == 1 || rank == 2;
            lane.cut_span = cut_span;
            reports.push(report(7, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.retire_reason(0),
            Some(expected),
            "{label}: every rank retires on the same client event"
        );
        assert!(
            plan.launches(decode1).is_empty(),
            "{label}: no rank launches the retired lane"
        );
    }
}

    /// A lane one rank cannot fund is ended by the world at the same boundary,
    /// with the length reason, and its siblings stay live. The plan's cover
    /// trims the retired row and keeps the leader's chosen width, so every rank
    /// stages the same padded launch.
    #[test]
    fn one_ranks_pool_shortage_ends_the_lane_on_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut short = LaneReport::live(1, 0);
            short.pool_exhausted = rank == 1;
            let mut report = report(3, &[(0, LaneReport::live(0, 0)), (1, short)]);
            if rank == 0 {
                report.cover = vec![CoverGroup {
                    slots: vec![0, 1],
                    width: 2,
                }];
            }
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, vec![0], "only the funded sibling launches");
        assert_eq!(
            plan.retire_reason(1),
            Some(RetireReason::PoolExhausted),
            "one rank's shortage is the world's"
        );
        assert!(!plan.retires(0));
        assert_eq!(plan.cover.len(), 1, "the group survives the retirement");
        assert_eq!(plan.cover[0].slots, vec![0], "the retired row is trimmed");
        assert_eq!(plan.cover[0].width, 2, "the leader's chosen width is kept");
        assert_eq!(plan.prefixes.get(&0), Some(&0));
        assert!(!plan.prefixes.contains_key(&1));
    }

    /// The reason precedence keeps a lane another rank lost a typed failure:
    /// exhaustion must never turn it into a truncated success. A pool shortage
    /// outranks a client event, because the client is still there to receive
    /// the length.
    #[test]
    fn a_lost_lane_keeps_its_typed_retirement_over_pool_exhaustion() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.lost = rank == 1;
            lane.retire = rank == 2;
            lane.pool_exhausted = rank == 3;
            reports.push(report(4, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
        for (rank, entry) in reports.iter_mut().enumerate() {
            let mut lane = LaneReport::live(0, 0);
            lane.retire = rank == 2;
            lane.pool_exhausted = rank == 3;
            *entry = report(4, &[(0, lane)]);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.retire_reason(0), Some(RetireReason::PoolExhausted));
    }

    /// A wave where no rank names a lane is the world's idle boundary. The
    /// drained ranks keep posting this boundary until the last peer reaches
    /// it, so a lane-local empty set cannot strand the world on its timeout.
    #[test]
    fn the_plan_names_the_idle_boundary_only_when_every_rank_is_empty() {
        let empty = report(9, &[]);
        let plan = plan_step(&[empty.clone(), empty.clone()]);
        assert!(plan.world_idle);
        let mut busy = report(9, &[lane(0, 0)]);
        busy.lanes.get_mut(&0).unwrap().lost = true;
        let plan = plan_step(&[empty, busy]);
        assert!(!plan.world_idle, "one rank still holds a lane to retire");
    }

    fn decode1(width: usize) -> Option<String> {
        Some(format!("decode{width}"))
    }

    /// A four-rank wave that runs to completion. Every rank submits its own
    /// report each step; one of them is given a divergent local state at the
    /// step named by `divergence`. The ranks execute the returned plan's
    /// launches through the real launch gate with the plan's identities, so a
    /// plan that disagreed would poison the gate.
    fn run_wave(
        divergence: impl Fn(usize, u64, &mut StepReport) + Send + Sync + 'static,
        steps: u64,
    ) -> (Vec<Vec<PlannedLaunch>>, Arc<ember_cuda::LaunchGate>) {
        let divergence = Arc::new(divergence);
        let gate = ember_cuda::LaunchGate::new(DEGREE, Duration::from_secs(5));
        let board: Arc<StepBoard> = PlanBoard::new(DEGREE, Duration::from_secs(5), plan_step);
        let sequences = Arc::new(Mutex::new(vec![Vec::<PlannedLaunch>::new(); DEGREE]));
        let mut threads = Vec::new();
        for rank in 0..DEGREE {
            let gate = Arc::clone(&gate);
            let board = Arc::clone(&board);
            let sequences = Arc::clone(&sequences);
            let divergence = Arc::clone(&divergence);
            threads.push(std::thread::spawn(move || {
                let mut ordinal = 0u64;
                let mut launched = Vec::new();
                for step in 0..steps {
                    let mut report = report(step, &[lane(0, 0), lane(1, 0)]);
                    report.generation = 7;
                    for lane in report.lanes.values_mut() {
                        lane.prefetch = false;
                    }
                    report.cover = vec![CoverGroup {
                        slots: vec![0, 1],
                        width: 2,
                    }];
                    divergence(rank, step, &mut report);
                    let plan = board.report(rank, step, report).expect("a plan");
                    for launch in plan.launches(decode1) {
                        gate.wait(
                            rank,
                            ember_cuda::LaunchIdentity::new(
                                plan.generation,
                                ordinal,
                                &launch.graph,
                            ),
                            ember_cuda::BatchFingerprint::new_with_slots(
                                launch.slots.len(),
                                &[2],
                                &launch.slots,
                            ),
                        )
                        .expect("every rank executes the same planned launch");
                        ordinal += 1;
                        launched.push(launch);
                    }
                }
                sequences.lock().unwrap()[rank] = launched;
            }));
        }
        for thread in threads {
            thread.join().expect("a rank thread");
        }
        let sequences = sequences.lock().unwrap().clone();
        (sequences, gate)
    }

    #[test]
    fn divergent_local_states_execute_one_planned_wave_and_finish() {
        let (sequences, gate) = run_wave(
            |rank, step, report| {
                if rank == 1 && step == 5 {
                    for lane in report.lanes.values_mut() {
                        lane.retire = true;
                    }
                }
                if rank == 3 {
                    report.backing_pages = Some(94_045);
                }
            },
            8,
        );
        assert!(!gate.is_aborted(), "the identity check must never fire");
        for sequence in &sequences {
            assert_eq!(sequence, &sequences[0]);
        }
        // The retirement at step 5 has no decode launch; every other step
        // launches one decode. A checkpoint is not a planned launch: the
        // session ladder's prefill split is staged outside the plan.
        assert_eq!(
            sequences[0]
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Decode)
                .count(),
            7
        );
    }

    /// One report's divergence is not a request-level difference: the plan
    /// keeps the lanes and the request finishes even when a rank backs fewer
    /// pages and a rank's measured table is slower.
    #[test]
    fn a_slower_rank_and_a_fewer_page_rank_still_finish_the_wave() {
        let (sequences, gate) = run_wave(
            |rank, _step, report| {
                if rank == 0 {
                    report.backing_pages = Some(94_045);
                    report.costs = Some(DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000));
                } else {
                    report.backing_pages = Some(94_063);
                    report.costs = Some(DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000));
                }
            },
            4,
        );
        assert!(!gate.is_aborted());
        // One decode launch per step; a checkpoint is not a planned launch.
        assert_eq!(sequences[0].len(), 4);
        for sequence in &sequences {
            assert_eq!(sequence, &sequences[0]);
        }
    }

    /// The board is a departure barrier: step N+1 cannot start until every
    /// rank consumed step N. A rank that skips a step aborts with the typed
    /// reason instead of blocking the world until the timeout.
    #[test]
    fn the_board_orders_steps_and_refuses_a_skipped_one() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(2), plan_step);
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 0, report(0, &[lane(0, 0)])))
        };
        let first = board.report(0, 0, report(0, &[lane(0, 0)]));
        assert!(first.is_ok());
        peer.join().unwrap().expect("the peer reads step 0");
        let error = board
            .report(0, 2, report(2, &[lane(0, 0)]))
            .expect_err("step 1 was skipped");
        assert!(
            error.to_string().contains("skipped a plan boundary"),
            "{error}"
        );
        assert!(board.is_aborted());
    }

    /// An aborted board releases a waiter typed, never silently.
    #[test]
    fn an_abort_wakes_every_plan_waiter() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(30), plan_step);
        let waiter = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 0, report(0, &[lane(0, 0)])))
        };
        board.wait_for_arrivals(0, 1);
        board.abort("rank 1: CUDA_ERROR_ILLEGAL_ADDRESS");
        let error = waiter.join().unwrap().expect_err("the waiter is released");
        assert!(error.to_string().contains("rank 1"), "{error}");
    }

    /// A round nobody completes is a typed *wave* failure, not a board abort.
    /// The timed-out round's partial reports are dropped; a rank that reaches
    /// the key late answers the same typed failure instead of waiting out a
    /// second deadline; the next key is a fresh round decided once for every
    /// rank. This is what keeps the continuous front alive after one rank
    /// arrives at a wave boundary late (the acceptance replay's stop).
    #[test]
    fn a_plan_timeout_fails_one_wave_and_the_next_round_plans() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(30), plan_step);
        board.expire_wall_deadline_at(7);
        let timed_out = board
            .report(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("rank 1 never reports wave 7");
        assert!(
            timed_out.downcast_ref::<PlanTimeout>().is_some(),
            "{timed_out}"
        );
        assert_eq!(board.wall_deadline_expiries(), 1);
        assert!(
            !board.is_aborted(),
            "a wave timeout must not poison the world"
        );

        let late = board
            .report(1, 7, report(7, &[lane(0, 0)]))
            .expect_err("the failed round does not restart");
        assert!(late.downcast_ref::<PlanTimeout>().is_some(), "{late}");
        assert_eq!(
            late.to_string(),
            timed_out.to_string(),
            "every rank answers the same bytes for one wave"
        );

        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 8, report(8, &[lane(0, 0)])))
        };
        let plan = board
            .report(1, 8, report(8, &[lane(0, 0)]))
            .expect("the next key is a fresh round");
        let peer_plan = peer.join().unwrap().expect("the peer reads round 8");
        assert_eq!(*plan, *peer_plan, "one decision for the fresh round");
        assert!(!board.is_aborted());
    }

    /// An incomplete round's deadline does not abort the board or prevent
    /// both ranks from consuming the next decision.
    #[test]
    fn a_board_deadline_leaves_the_next_round_usable() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(30), plan_step);
        board.expire_wall_deadline_at(7);
        assert!(board.report(0, 7, report(7, &[lane(0, 0)])).is_err());
        assert!(
            !board.is_aborted(),
            "a wave timeout must not poison the board"
        );
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 8, report(8, &[lane(0, 0)])))
        };
        let plan = board
            .report(0, 8, report(8, &[lane(0, 0)]))
            .expect("the next key is a fresh round");
        let peer_plan = peer.join().unwrap().expect("the peer reads round 8");
        assert_eq!(*plan, *peer_plan);
    }

    /// The same failure across the real four-rank world: a late rank costs its
    /// own wave, not the board. Every rank answers `PlanTimeout` for key 7 and
    /// the world plans key 8 together. On the pre-fix board rank 0's timeout
    /// aborted the board, so rank 1's key 7 and every later key returned
    /// "the launch plan aborted" and the front stopped.
    #[test]
    fn a_four_rank_world_plans_after_a_plan_timeout() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(30),
        )
        .expect("a four-rank test world");
        world.expire_plan_deadline_at(7);
        let timed_out = world
            .plan_step(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("the other three ranks never reach wave 7");
        assert!(
            timed_out.downcast_ref::<PlanTimeout>().is_some(),
            "{timed_out}"
        );

        for rank in 1..DEGREE {
            let late = world
                .plan_step(rank, 7, report(7, &[lane(0, 0)]))
                .expect_err("the round already failed");
            assert!(late.downcast_ref::<PlanTimeout>().is_some(), "{late}");
            assert_eq!(late.to_string(), timed_out.to_string());
        }
        assert!(
            world.abort_reason().is_none(),
            "a plan timeout is not a world abort: {:?}",
            world.abort_reason()
        );

        let mut threads = Vec::new();
        for rank in 0..DEGREE {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                world.plan_step(rank, 8, report(8, &[lane(0, 0)]))
            }));
        }
        let plans: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap().expect("round 8 plans"))
            .collect();
        for plan in &plans {
            assert_eq!(**plan, *plans[0], "every rank reads the same round 8 plan");
        }
        assert!(world.abort_reason().is_none());
    }

    /// The acceptance replay's shape: four ranks reach one boundary at
    /// staggered times while one rank is still inside a long prefill. The
    /// prefill is 164k tokens of ladder work (tens of seconds), not a step
    /// limit, so the peers must wait for its **progress**, not a 30 s clock.
    /// Every epoch the prefill publishes resets that rank's stall window; the
    /// wave plans, no rank answers `PlanTimeout`, and the world stays up.
    #[test]
    fn a_long_prefill_at_the_boundary_does_not_fail_the_wave() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(1),
        )
        .expect("a four-rank test world");
        let start = Instant::now();
        let board = world.test_step_board();
        board.set_test_time(start);
        let mut threads = Vec::new();
        for rank in 1..DEGREE {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                // These ranks reach the boundary before rank 0 finishes.
                world.plan_step(rank, 7, report(7, &[lane(0, 0)]))
            }));
            board.wait_for_arrivals(7, rank);
        }
        board.wait_for_progress_sample(7, start);
        // Run a 1.2 s prefill in logical time, longer than the 1 s stall
        // window. Each tick is observed at the boundary before the next.
        for rung in 1..=24 {
            world.progress(0);
            let now = start + Duration::from_millis(rung * 50);
            board.set_test_time(now);
            board.wait_for_progress_sample(7, now);
        }
        let lead = world.plan_step(0, 7, report(7, &[lane(0, 0)]));
        let plans = threads
            .into_iter()
            .map(|thread| thread.join().expect("a rank thread"));
        let plans = std::iter::once(lead).chain(plans);
        let expected = plan_step(&vec![report(7, &[lane(0, 0)]); DEGREE]);
        for (rank, plan) in plans.enumerate() {
            let plan = plan.unwrap_or_else(|error| {
                panic!("rank {rank} failed the boundary: {error:#}");
            });
            assert_eq!(*plan, expected);
        }
        assert!(
            world.abort_reason().is_none(),
            "a long prefill is not a world abort: {:?}",
            world.abort_reason()
        );
    }

    /// Sixty seconds of simulated serving at the plan seam. Six hundred
    /// boundaries stand for 100 ms each; every rank submits the same ordered
    /// step report, with a random 1-8-lane cohort, random local admission and
    /// prefill work, and five late-rank events of 0.2/0.5/0.9/1.5/2.5 s. The
    /// late rank publishes progress while it works, exactly as the serving
    /// seams do, so the bound is a dead-rank detector and not a step clock.
    ///
    /// Every round also carries the rank-local facts the one-plan-stream rule
    /// must world-agree: a lane the client abandoned on one rank, a restore
    /// one rank refused, and per-rank reserved spans (including two different
    /// non-zero spans for the same lane). Every rank must receive the same
    /// retirement set, the same **post-demotion** prefix for each surviving
    /// lane, and the same ordered launch list; the retirement set is the
    /// terminal decision (no frame for a client event, typed frames for a lost
    /// lane and a refused restore), compared on every rank.
    ///
    /// Local work orders arrivals; late work advances the board clock only
    /// after peers are waiting. A timeout, a mismatched plan, or a world
    /// abort fails the test with the round and rank.
    #[test]
    fn a_sixty_second_soak_of_staggered_plan_rounds_has_no_timeout() {
        // The ordered plan a rank received: round, live slots, executed
        // prefixes, terminal decisions and launches.
        type Seen = (
            u64,
            Vec<i64>,
            SlotMap<usize>,
            Vec<(i64, &'static str)>,
            Vec<PlannedLaunch>,
        );
        const ROUNDS: u64 = 600;
        const SIMULATED_STEP_MS: u64 = 100;
        const LATE_MS: [u64; 5] = [200, 500, 900, 1_500, 2_500];
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(400),
        )
        .expect("a four-rank test world");
        let start = Instant::now();
        world.test_step_board().set_test_time(start);
        let plans = Arc::new(std::sync::Mutex::new(vec![Vec::<Seen>::new(); DEGREE]));
        std::thread::scope(|scope| {
            for rank in 0..DEGREE {
                let world = Arc::clone(&world);
                let plans = Arc::clone(&plans);
                scope.spawn(move || {
                    // A fixed, rank-independent lane count per round: every
                    // rank reports the same cohort, as the front delivers it.
                    let late_at = |round: u64| {
                        (0..LATE_MS.len()).find(|index| round == 31 + *index as u64 * 113)
                    };
                    let mut seen = Vec::with_capacity(ROUNDS as usize);
                    for round in 0..ROUNDS {
                        let lanes = 1 + (soak_hash(round) % 8) as usize;
                        let lane_count = lanes as i64;
                        // Rank-local events, chosen with the same hash on
                        // every rank so each report names the same lane.
                        let gone_rank = (soak_hash(round ^ 0x51) as usize) % DEGREE;
                        let gone_slot = (soak_hash(round ^ 0x52) % lanes as u64) as i64;
                        let refused_rank = (soak_hash(round ^ 0x61) as usize) % DEGREE;
                        let refused_slot = (soak_hash(round ^ 0x62) % lanes as u64) as i64;
                        let mut lane_set: Vec<(i64, LaneReport)> = Vec::with_capacity(lanes);
                        let mut admission = AdmissionReport::default();
                        for slot in 0..lane_count {
                            let mut report_lane =
                                LaneReport::live(slot, soak_prefix(round, slot, rank));
                            if slot == gone_slot && rank == gone_rank {
                                report_lane.retire = true;
                            }
                            admission.hits.insert(
                                LaneKey::new(7, slot as usize),
                                soak_hit(round, slot, rank),
                            );
                            lane_set.push((slot, report_lane));
                        }
                        let mut step_report = report(round, &lane_set);
                        step_report.admission = admission;
                        if rank == refused_rank {
                            step_report.restore_refused.insert(refused_slot);
                        }
                        if rank == 0 {
                            // The leader's cover names every reported row; a
                            // retired row is trimmed from the group, not the
                            // whole cover.
                            step_report.cover = vec![CoverGroup {
                                slots: (0..lane_count).collect(),
                                width: lanes,
                            }];
                        }
                        // Short work and rank skew determine arrival order;
                        // the long prefill, when present, always arrives last.
                        let late = late_at(round);
                        let mut order = [0, 1, 2, 3];
                        let work_ms = |r: usize| soak_hash(round ^ (r as u64 + 1)) % 3;
                        order.sort_unstable_by_key(|&r| {
                            (late.is_some() && r == DEGREE - 1, work_ms(r) + r as u64, r)
                        });
                        let position = order.iter().position(|&r| r == rank).unwrap();
                        let board = world.test_step_board();
                        if position != 0 {
                            board.wait_for_arrivals(round + 1, position);
                        }
                        if work_ms(rank) > 0 {
                            world.progress(rank);
                        }
                        if let Some(index) = late.filter(|_| rank == DEGREE - 1) {
                            let began = start + Duration::from_millis(LATE_MS[..index].iter().sum());
                            board.wait_for_progress_sample(round + 1, began);
                            for elapsed in (5..=LATE_MS[index]).step_by(5) {
                                world.progress(rank);
                                let now = began + Duration::from_millis(elapsed);
                                board.set_test_time(now);
                                board.wait_for_progress_sample(round + 1, now);
                            }
                        }
                        let plan = world
                            .plan_step(rank, round + 1, step_report)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "rank {rank} round {round} ({} ms simulated): {error:#}",
                                    round * SIMULATED_STEP_MS
                                )
                            });
                        // The admission decision and the executed prefix are
                        // world facts, even though only the reporting ranks
                        // reserved the spans.
                        for slot in 0..lane_count {
                            let decision = soak_decision(round, slot);
                            assert_eq!(
                                plan.admission.restore(LaneKey::new(7, slot as usize)),
                                decision,
                                "rank {rank} round {round} slot {slot}: admission"
                            );
                            if slot == gone_slot || slot == refused_slot {
                                continue;
                            }
                            assert_eq!(
                                plan.prefix(slot),
                                Some(decision.flatten().unwrap_or(0)),
                                "rank {rank} round {round} slot {slot}: the plan \
                                 names the post-demotion prefix"
                            );
                        }
                        let refused_reason = if gone_slot == refused_slot {
                            RetireReason::RestoreRefused
                        } else {
                            RetireReason::Client
                        };
                        assert_eq!(
                            plan.retire.get(&refused_slot),
                            Some(&RetireReason::RestoreRefused),
                            "rank {rank} round {round}: the refused restore retires"
                        );
                        assert_eq!(
                            plan.retire.get(&gone_slot),
                            Some(&refused_reason),
                            "rank {rank} round {round}: the client event retires"
                        );
                        assert!(
                            !plan.launches_lane(refused_slot) && !plan.launches_lane(gone_slot),
                            "rank {rank} round {round}: a retired lane is not launched"
                        );
                        let terminal = soak_terminal(&plan);
                        let launches = plan.launches(|width| Some(format!("decode{width}")));
                        // A cover names the leader's groups; a rank with no
                        // live row launches nothing, and every rank reads the
                        // same list.
                        assert_eq!(
                            launches
                                .iter()
                                .map(|launch| launch.slots.len())
                                .sum::<usize>(),
                            plan.lanes.len(),
                            "rank {rank} round {round}: the launch list covers every live row"
                        );
                        seen.push((
                            round,
                            plan.lanes.clone(),
                            plan.prefixes.clone(),
                            terminal,
                            launches,
                        ));
                    }
                    plans.lock().unwrap()[rank] = seen;
                });
            }
        });
        let plans = plans.lock().unwrap();
        for rank in 1..DEGREE {
            assert_eq!(
                plans[rank], plans[0],
                "rank {rank} executed a different ordered plan stream, prefix map, \
                 terminal decision or launch list"
            );
        }
        assert_eq!(plans[0].len(), ROUNDS as usize);
        assert!(
            world.abort_reason().is_none(),
            "the soak aborted the world: {:?}",
            world.abort_reason()
        );
        // The simulated window: 600 boundaries at 100 ms each.
        assert_eq!(ROUNDS * SIMULATED_STEP_MS, 60_000);
    }

    /// The stall bound still does its one job: a rank that publishes no
    /// progress for the window is dead, and the wave fails typed without
    /// poisoning the board.
    #[test]
    fn a_silent_rank_is_still_a_plan_timeout() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(40),
        )
        .expect("a four-rank test world");
        let start = Instant::now();
        let board = world.test_step_board();
        board.set_test_time(start);
        let waiter = {
            let world = Arc::clone(&world);
            std::thread::spawn(move || world.plan_step(0, 7, report(7, &[lane(0, 0)])))
        };
        board.wait_for_progress_sample(7, start);
        let before = start + Duration::from_millis(39);
        board.set_test_time(before);
        board.wait_for_progress_sample(7, before);
        board.set_test_time(start + Duration::from_millis(40));
        let error = waiter
            .join()
            .expect("the waiting rank")
            .expect_err("ranks 1-3 never report and never publish progress");
        assert!(error.downcast_ref::<PlanTimeout>().is_some(), "{error:#}");
        assert!(
            world.abort_reason().is_none(),
            "a dead-rank timeout is a wave failure, not a world abort"
        );
    }

    /// A progress clock is per rank: one missing rank that keeps prefilling
    /// must not extend a **different** missing rank's stall window and hide a
    /// dead rank.
    #[test]
    fn a_busy_peer_does_not_hide_a_dead_rank() {
        let clock = ProgressClock::new(DEGREE);
        let board: Arc<StepBoard> = PlanBoard::with_progress(
            DEGREE,
            Duration::from_millis(60),
            plan_step,
            Some(Arc::clone(&clock)),
        );
        let start = Instant::now();
        board.set_test_time(start);
        let waiter = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 7, report(7, &[lane(0, 0)])))
        };
        board.wait_for_progress_sample(7, start);
        for tick in 1..=5 {
            clock.note(3);
            let now = start + Duration::from_millis(10 * tick);
            board.set_test_time(now);
            board.wait_for_progress_sample(7, now);
        }
        // Rank 3 is still within its renewed window; the other missing
        // ranks' original window expires exactly at 60 ms.
        board.set_test_time(start + Duration::from_millis(60));
        let error = waiter
            .join()
            .expect("the waiting rank")
            .expect_err("rank 2 is silent; rank 3's progress cannot mask it");
        assert!(error.downcast_ref::<PlanTimeout>().is_some(), "{error:#}");
        assert!(
            !board.is_aborted(),
            "the board stays usable after a dead-rank wave"
        );
        let late = board.report(3, 7, report(7, &[lane(0, 0)])).unwrap_err();
        assert_eq!(error.to_string(), late.to_string());
    }

    /// A one-rank board is the single-rank planner: no world, no rendezvous.
    #[test]
    fn a_one_rank_board_matches_the_pure_planner() {
        let board: Arc<StepBoard> = PlanBoard::new(1, Duration::from_secs(1), plan_step);
        let one = report(0, &[lane(0, 0)]);
        let planned = board.report(0, 0, one.clone()).unwrap();
        assert_eq!(*planned, plan_step(&[one]));
    }

    /// The board records each rank's own split: the rank that submitted
    /// first waits for the last arrival, and the wake is the hand-off after
    /// the decision, not part of the wait.
    #[test]
    fn the_board_records_arrival_and_wake_per_rank() {
        let board: Arc<PlanBoard<(), u8>> = PlanBoard::new(2, Duration::from_secs(5), |_| 0);
        let start = Instant::now();
        board.set_test_time(start);
        let first = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 0, ()).expect("rank 0 reports"))
        };
        board.wait_for_arrivals(0, 1);
        board.set_test_time(start + Duration::from_millis(40));
        board.report(1, 0, ()).expect("rank 1 reports last");
        first.join().expect("rank 0 reads the decision");
        assert_eq!(board.last_wait_us(0), (40_000, 0));
        assert_eq!(board.last_wait_us(1), (0, 0));
    }

    /// A non-`Clone` report type proves the board moves the reports into one
    /// ordered decision and hands every caller the same plan.
    #[test]
    fn the_board_moves_each_ranks_report_into_one_ordered_decision() {
        struct Rank(u8);
        fn decide(reports: &[Rank]) -> Vec<u8> {
            reports.iter().map(|rank| rank.0).collect()
        }
        let board: Arc<PlanBoard<Rank, Vec<u8>>> =
            PlanBoard::new(2, Duration::from_secs(1), decide);
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 7, Rank(1)))
        };
        let plan = board.report(0, 7, Rank(0)).expect("one ordered plan");
        let peer_plan = peer.join().unwrap().expect("the peer's plan");
        assert_eq!(*plan, vec![0, 1], "the decision reads rank order");
        assert!(Arc::ptr_eq(&plan, &peer_plan));
    }

    /// `plan_step` is deterministic: submission order does not choose a
    /// different plan, so the same reports decide the same launches.
    #[test]
    fn the_plan_is_a_pure_function_of_the_reports() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.prefetch = rank % 2 == 0;
            let mut report = report(11, &[(0, lane)]);
            report.prefetch_graph = Some("decode1".to_string());
            report.backing_pages = Some(1000 + rank as u64);
            report.costs = Some(DenseFallbackPolicy::seeded(
                1,
                6_000 + rank as u64,
                2,
                7_000,
            ));
            reports.push(report);
        }
        let forward = plan_step(&reports);
        let mut reversed = reports.clone();
        reversed.reverse();
        let backward = plan_step(&reversed);
        assert_eq!(forward.lanes, backward.lanes);
        assert_eq!(forward.retire, backward.retire);
        assert_eq!(forward.prefixes, backward.prefixes);
        assert_eq!(forward.backing_pages, backward.backing_pages);
        // Order chooses the leader's timing inputs only.
        assert_ne!(forward.costs, backward.costs);
    }

    /// A joining lane is in the plan's lane set but not in the decode cover;
    /// the cover still names the decode groups and the plan can build the
    /// ordered launch list. The cover is a subset of the lanes, not all of
    /// them.
    #[test]
    fn a_joining_lane_does_not_remove_the_planned_cover() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut decode = LaneReport::live(0, 0);
            decode.prefetch = false;
            let mut joining = LaneReport::live(2, 0);
            joining.prefetch = false;
            let mut report = report(2, &[(0, decode), (2, joining)]);
            report.cover = vec![CoverGroup {
                slots: vec![0],
                width: 1,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, vec![0, 2]);
        assert_eq!(plan.groups(), vec![1]);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode1".to_string(),
                slots: vec![0],
            }]
        );
    }

    /// A rank that submits twice for one undecided step is a typed protocol
    /// error, not a panic on the missing report.
    #[test]
    fn a_duplicate_report_is_refused_before_the_decision() {
        // A three-rank board with two silent ranks: the first submission stays
        // undecided, so the duplicate arrives before the decision.
        let board: Arc<StepBoard> = PlanBoard::new(3, Duration::from_secs(30), plan_step);
        let first = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 0, report(0, &[lane(0, 0)])))
        };
        board.wait_for_arrivals(0, 1);
        let error = board
            .report(0, 0, report(0, &[lane(0, 0)]))
            .expect_err("a duplicate submission is refused");
        assert!(error.to_string().contains("twice"), "{error}");
        board.abort("test complete");
        assert!(first.join().expect("the first waiter").is_err());
    }

    /// The lane filter is the plan's: a slot in the plan is launched by every
    /// rank, a slot outside it is retired. This is the property the serving
    /// path applies to its local live vector.
    #[test]
    fn the_plan_names_the_rows_of_every_launch() {
        let plan = StepPlan {
            generation: 1,
            step: 2,
            lanes: vec![0, 3],
            cover: vec![CoverGroup {
                slots: vec![0, 3],
                width: 4,
            }],
            ..StepPlan::default()
        };
        assert!(plan.launches_lane(0));
        assert!(!plan.launches_lane(1));
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode4".to_string(),
                slots: vec![0, 3],
            },]
        );
        assert!(!plan.retires(0));
    }

/// Attach a joining lane's prefill state to a report. `window` is the next
/// rung's `[start, end)`; the cost is the shared measured table's.
fn prefilling(
    mut report: StepReport,
    entries: &[(i64, usize, usize, u64, Option<(usize, usize)>)],
) -> StepReport {
    for &(slot, prompt_len, prefix_len, waited_us, window) in entries {
        report
            .lanes
            .entry(slot)
            .or_insert_with(|| LaneReport::live(slot, prefix_len));
        report.prefill.insert(
            slot,
            PrefillReport {
                prompt_len,
                prefix_len,
                launched: 0,
                mtp: None,
                held: false,
                ahead: [None; PREFILL_AHEAD_RUNGS],
                waited_us,
                host_origin: None,
                host_restore: HostRestorePhase::None,
                next: window.map(|(start, end)| PrefillWindow {
                    start,
                    end,
                    cost_us: crate::continuous::prefill_launch_cost_us(end.saturating_sub(start)),
                }),
            },
        );
    }
    report
}

    /// One report per rank, with a one-lane decode cover on slot 0.
    fn covered_reports(
        step: u64,
        entries: &[(i64, usize, usize, u64, Option<(usize, usize)>)],
    ) -> Vec<StepReport> {
        (0..DEGREE)
            .map(|_| {
                let mut report = report(step, &[lane(0, 0)]);
                report.cover = vec![CoverGroup {
                    slots: vec![0],
                    width: 1,
                }];
                prefilling(report, entries)
            })
            .collect()
    }

    /// One report per rank with `rows` decoding lanes in one cover group and
    /// one joining lane at slot `rows`. The cover's exact width prices the
    /// step (1, 2 and 4 rows are seeded in `decode_cover`).
    pub(super) fn reports_with_decoding_rows(
        step: u64,
        rows: usize,
        window: (usize, usize),
    ) -> Vec<StepReport> {
        let join = rows as i64;
        (0..DEGREE)
            .map(|_| {
                let mut lanes: Vec<(i64, LaneReport)> = (0..join)
                    .map(|slot| (slot, LaneReport::live(slot, 0)))
                    .collect();
                lanes.push((join, LaneReport::live(join, 0)));
                let mut report = report(step, &lanes);
                report.cover = vec![CoverGroup {
                    slots: (0..join).collect(),
                    width: rows,
                }];
                prefilling(report, &[(join, window.1, 0, 9_000, Some(window))])
            })
            .collect()
    }

#[rustfmt::skip]
mod prefill_work;

#[test]
fn slot_set_and_slots_set_eq_sorted_handle_unsorted_duplicates_and_overflow() {
    let mut set = SlotSet::default();
    for slot in [-5i64, 0, 1, 63, 127, 128, 512] {
        assert!(set.insert(slot), "first insert of {slot}");
        assert!(!set.insert(slot), "duplicate insert of {slot}");
        assert!(set.contains(slot), "contains {slot}");
    }
    assert!(!set.contains(-1));
    assert!(!set.contains(64));
    assert!(!set.contains(129));

    // Ascending, reversed, duplicate, missing, extra, and > 128 lanes.
    let expected: Vec<i64> = vec![0, 2, 5, 130];
    assert!(slots_set_eq_sorted([0, 2, 5, 130].into_iter(), &expected));
    assert!(slots_set_eq_sorted([130, 5, 0, 2].into_iter(), &expected));
    assert!(slots_set_eq_sorted(
        [0, 2, 2, 5, 130].into_iter(),
        &expected
    ));
    assert!(!slots_set_eq_sorted([0, 2, 5].into_iter(), &expected));
    assert!(!slots_set_eq_sorted(
        [0, 2, 5, 130, 131].into_iter(),
        &expected
    ));
    assert!(slots_set_eq_sorted(std::iter::empty(), &[]));
    assert!(!slots_set_eq_sorted([0].into_iter(), &[]));

    let large: Vec<i64> = (0..140).collect();
    let mut large_rev = large.clone();
    large_rev.reverse();
    assert!(slots_set_eq_sorted(large.iter().copied(), &large));
    assert!(slots_set_eq_sorted(large_rev.iter().copied(), &large));
    large_rev.pop();
    assert!(!slots_set_eq_sorted(large_rev.iter().copied(), &large));
}

#[test]
fn cover_launches_handles_strict_unsorted_out_of_order_and_overflow_slots() {
    let mut plan = StepPlan {
        cover: vec![
            CoverGroup {
                slots: vec![0, 128],
                width: 4,
            },
            CoverGroup {
                slots: vec![129],
                width: 1,
            },
        ],
        ..StepPlan::default()
    };
    assert_eq!(
        plan.cover_launches(&[0, 128, 129]),
        Ok(vec![
            crate::decode_cover::CoverLaunch { width: 4, live: 2 },
            crate::decode_cover::CoverLaunch { width: 1, live: 1 },
        ])
    );
    assert_eq!(
        plan.cover_launches(&[0, 129]),
        Ok(vec![
            crate::decode_cover::CoverLaunch { width: 4, live: 1 },
            crate::decode_cover::CoverLaunch { width: 1, live: 1 },
        ])
    );
    assert_eq!(
        plan.cover_launches(&[129, 0]),
        Err(CoverFailure::OutOfOrder),
        "unsorted staged slots do not match cover order"
    );
    assert_eq!(
        plan.cover_launches(&[0, 0]),
        Err(CoverFailure::OutOfOrder),
        "duplicate staged slots cannot match unique cover order"
    );
    assert_eq!(
        plan.cover_launches(&[0, 200]),
        Err(CoverFailure::UnplannedRow { slot: 200 })
    );
    // Out-of-order cover with strictly sorted slots.
    plan.cover = vec![CoverGroup {
        slots: vec![129, 0],
        width: 2,
    }];
    assert_eq!(
        plan.cover_launches(&[0, 129]),
        Err(CoverFailure::OutOfOrder)
    );
}

#[test]
fn plan_step_lockstep_and_fallback_paths_agree_with_reference_rules() {
    // Uniform keys with mixed retirement reasons, restore_refused,
    // checkpoints_refused, finishing, arms, prefetch, and step-0 admission.
    let mut r0 = report(
        11,
        &[
            lane(0, 128),
            lane(1, 64),
            lane(2, 32),
            lane(3, 16),
            lane(4, 0),
        ],
    );
    r0.prefetch_allowed = true;
    r0.prefetch_graph = Some("decode8".to_string());
    for l in r0.lanes.values_mut() {
        l.prefetch = true;
        l.arm = Some(SpecArm::Dense);
    }
    r0.lanes.get_mut(&0).unwrap().arm = Some(SpecArm::Speculative);
    r0.lanes.get_mut(&1).unwrap().prefetch = false;
    r0.lanes.get_mut(&2).unwrap().retire = true;
    r0.lanes.get_mut(&2).unwrap().cut_span = 256;
    r0.lanes.get_mut(&3).unwrap().pool_exhausted = true;
    r0.lanes.get_mut(&4).unwrap().finished = true;
    r0.cover = vec![CoverGroup {
        slots: vec![0, 1, 2, 3, 4],
        width: 8,
    }];
    r0.admission.hits.insert(LaneKey::new(7, 0), Some(128));
    r0.admission.hits.insert(LaneKey::new(7, 1), Some(64));

    let mut r1 = r0.clone();
    // Peer disagrees on slot 1's admission hit -> demoted to prefix 0.
    r1.admission.hits.insert(LaneKey::new(7, 1), Some(32));
    // Peer disagrees on slot 2's cut_span -> plain Client retirement.
    r1.lanes.get_mut(&2).unwrap().cut_span = 0;
    // Peer reports restore_refused on slot 4 (even though finished was set).
    r1.restore_refused.insert(4);
    r1.checkpoints_refused.insert(0);

    let plan = plan_step(&[r0.clone(), r1.clone()]);
    assert_eq!(plan.lanes, vec![0, 1]);
    assert_eq!(plan.prefixes.get(&0), Some(&128));
    assert_eq!(plan.prefixes.get(&1), Some(&0));
    assert_eq!(plan.arms.get(&0), Some(&SpecArm::Speculative));
    assert_eq!(plan.arms.get(&1), Some(&SpecArm::Dense));
    assert_eq!(plan.retire.get(&2), Some(&RetireReason::Client));
    assert_eq!(plan.retire.get(&3), Some(&RetireReason::PoolExhausted));
    assert_eq!(plan.retire.get(&4), Some(&RetireReason::RestoreRefused));
    assert!(plan.checkpoints_refused.contains(&0));
    assert_eq!(
        plan.prefetch,
        Some(PrefetchPlan {
            graph: "decode8".to_string(),
            slots: vec![0],
        })
    );
    assert_eq!(
        plan.cover,
        vec![CoverGroup {
            slots: vec![0, 1],
            width: 8,
        }]
    );

    // Divergent key set exercises the general fallback path (rank 1 lacks slot 5).
    let mut r0_div = r0.clone();
    r0_div.lanes.insert(5, LaneReport::live(5, 0));
    let div_plan = plan_step(&[r0_div, r1.clone()]);
    assert_eq!(div_plan.lanes, vec![0, 1]);
    assert_eq!(div_plan.retire.get(&5), Some(&RetireReason::Lost));

    // > 16 ranks exercises the general fallback path even when keys are uniform.
    let mut many = vec![r0; 17];
    many[16] = r1;
    let many_plan = plan_step(&many);
    assert_eq!(many_plan, plan);
}

#[test]
fn slot_map_and_visit_cover_launches_match_btreemap_and_cover_launches() {
    let mut map = SlotMap::with_capacity(8);
    let mut btree = BTreeMap::new();
    for (k, v) in [(3i64, 30usize), (1, 10), (7, 70), (3, 33), (5, 50), (0, 5)] {
        assert_eq!(map.insert(k, v), btree.insert(k, v));
    }
    assert_eq!(map.len(), btree.len());
    assert_eq!(format!("{map:?}"), format!("{btree:?}"));
    for (k, v) in &btree {
        assert_eq!(map.get(k), Some(v));
        assert!(map.contains_key(k));
    }
    assert_eq!(map.get(&99), None);
    let keys: Vec<i64> = map.keys().copied().collect();
    let expected_keys: Vec<i64> = btree.keys().copied().collect();
    assert_eq!(keys, expected_keys);

    // Entry API preserves existing values and inserts missing keys in order.
    *map.entry(2).or_insert(20) += 1;
    *map.entry(7).or_insert(999) += 1;
    assert_eq!(map.get(&2), Some(&21));
    assert_eq!(map.get(&7), Some(&71));

    // visit_cover_launches matches cover_launches on both sorted and unsorted slots.
    let plan = StepPlan {
        cover: vec![
            CoverGroup {
                slots: vec![0, 1, 2],
                width: 4,
            },
            CoverGroup {
                slots: vec![3, 4],
                width: 2,
            },
        ],
        ..StepPlan::default()
    };
    for slots in [&[0i64, 2, 3, 4][..], &[0, 1, 2, 3, 4], &[4, 0]] {
        let mut visited = Vec::new();
        let vis_res = plan.visit_cover_launches(slots, |launch| visited.push(launch));
        let vec_res = plan.cover_launches(slots);
        assert_eq!(vis_res.map(|()| visited), vec_res, "slots={slots:?}");
    }
}
