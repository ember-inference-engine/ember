//! The speculative boundary's one-round policy, tested beside `launch_plan`.
//!
//! These cases used to sit in `launch_plan.rs`'s inline `mod tests`. They live
//! in their own file so the planner's module file stays under the 5,000-line
//! guard (the file-size guard). `launch_plan.rs` declares the module
//! with `#[path]`; the fixtures it uses come from `launch_plan::tests`.

use std::sync::Arc;
use std::time::Duration;

use crate::mtp_serve::SpecArm;

use super::tests::{reports_with_decoding_rows, DEGREE};
use super::{plan_step, StepReport};

/// A boundary whose only decoding lane runs the speculative arm keeps the
/// pre-change one round.
///
/// The round's graph and length are chosen by the leader-only width
/// controller, whose measured table moves on every commit. A second step
/// of a stretch would therefore plan from the leader's fresh table on rank
/// 0 and the boundary's stale copy on ranks 1-3: the C4 SHARE abort, where
/// step 1 launched `packed-speculative1x8-drafts7-tokens8` on three ranks
/// and `...tokens7` on one and the launch gate refused the identity
/// . The share still applies to a dense wave, which is
/// the one-token-per-boundary case it exists for; a speculative round
/// already commits up to the catalogue width.
#[test]
fn a_speculative_boundary_plans_one_decode_step() {
    for share in [500_000u32, 750_000] {
        let reports: Vec<StepReport> = reports_with_decoding_rows(1, 1, (0, 1_024))
            .into_iter()
            .map(|mut report| {
                // `plan_report`'s aggregate arm for one live sidecar lane
                // is Speculative; the fixture is the measured C4 boundary.
                report.arm = Some(crate::mtp_serve::SpecArm::Speculative);
                for lane in report.lanes.values_mut() {
                    lane.arm = Some(crate::mtp_serve::SpecArm::Speculative);
                }
                report
            })
            .collect();
        let work = crate::decode_share::with_decode_share(Some(share), || {
            plan_step(&reports).work.expect("a prefill decision")
        });
        assert_eq!(
            work.decode_steps, 1,
            "share {share}: a speculative round is not a planned dense step"
        );
        assert_eq!(work.prefill.len(), 1, "the rung is still the turn");
        assert_eq!(
            (work.prefill[0].start, work.prefill[0].end),
            (0, 1_024),
            "share {share}: the rung is not narrowed"
        );
    }
    // The same world on the dense arm keeps the share: the planned cover's
    // one-row seed step is the step the stretch actually runs.
    for (share, expected) in [(500_000u32, 13), (750_000, 41)] {
        let reports: Vec<StepReport> = reports_with_decoding_rows(1, 1, (0, 1_024))
            .into_iter()
            .map(|mut report| {
                report.arm = Some(crate::mtp_serve::SpecArm::Dense);
                report
            })
            .collect();
        let work = crate::decode_share::with_decode_share(Some(share), || {
            plan_step(&reports).work.expect("a prefill decision")
        });
        assert_eq!(work.decode_steps, expected, "dense share {share}");
    }
}

/// The report's aggregate arm predates this plan's retirement.
///
/// Two live lanes report the dense floor even when the boundary retires
/// the dense one and leaves a lone speculative decoder. The one-round
/// guard must read the post-retirement lane set and the world-agreed
/// per-lane arms, not the leader's aggregate `arm`: otherwise it prices a
/// dense stretch for a plan whose only decoding lane is speculative, and
/// steps 1..K abort the world at the launch gate (the C4 SHARE BLOCKER).
#[test]
fn a_retired_dense_lane_does_not_give_the_lone_spec_lane_a_stretch() {
    for share in [500_000u32, 750_000] {
        let reports: Vec<StepReport> = reports_with_decoding_rows(1, 2, (0, 1_024))
            .into_iter()
            .map(|mut report| {
                // `plan_report`'s aggregate arm for two live lanes is the
                // dense floor. Each lane still carries its own arm, and
                // the plan retires the dense lane at this boundary.
                report.arm = Some(SpecArm::Dense);
                report.lanes.get_mut(&0).expect("dense lane").arm = Some(SpecArm::Dense);
                report.lanes.get_mut(&0).expect("dense lane").retire = true;
                report.lanes.get_mut(&1).expect("spec lane").arm = Some(SpecArm::Speculative);
                report
            })
            .collect();
        let plan = crate::decode_share::with_decode_share(Some(share), || plan_step(&reports));
        assert_eq!(
            plan.arm,
            Some(SpecArm::Dense),
            "share {share}: the reports aggregate to Dense before retirement"
        );
        assert_eq!(
            plan.lanes,
            vec![1, 2],
            "share {share}: the plan retires the dense lane and keeps the joiner"
        );
        assert_eq!(
            plan.arms.get(&1).copied(),
            Some(SpecArm::Speculative),
            "share {share}: slot 1 is the world-agreed speculative decoder"
        );
        let work = plan.work.expect("the joiner's rung is a prefill decision");
        assert_eq!(
            work.prefill.len(),
            1,
            "share {share}: the joiner is still the turn"
        );
        assert_eq!(
            work.decode_steps, 1,
            "share {share}: the lone spec round is not a dense stretch"
        );
    }
}

/// A carried lone-lane round is voted against every rank's legal ceiling.
///
/// The round's graph and length are the leader's, but a follower whose own
/// lane has less budget or context cannot stage that length. Before the vote,
/// `plan_step` copied the leader's `spec_round` verbatim and the follower
/// discovered the overflow only after the packed frame reached the launch
/// path. The plan now refuses with the typed `WideState` before any launch.
#[test]
fn a_lone_lane_round_must_fit_every_ranks_ceiling() {
    use crate::launch_plan::{LaneReport, WideLaneReport, WideReport};
    use crate::mtp_serve::{packed_device_catalog, RoundPlan};

    let catalog = packed_device_catalog(&["packed-speculative1x8-drafts7-tokens8"]);
    let named = catalog.graphs()[0].clone();
    let round = RoundPlan {
        named,
        lengths: vec![Some(4)],
        submitted: vec![0],
        total_rows: 4,
    };
    let reports = |ceiling: usize| -> Vec<StepReport> {
        (0..DEGREE)
            .map(|rank| {
                let mut report = StepReport {
                    generation: 7,
                    step: 0,
                    ..StepReport::default()
                };
                report.lanes.insert(0, LaneReport::live(0, 0));
                report.mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
                report.wide = Some(WideReport {
                    lanes: vec![WideLaneReport {
                        slot: 0,
                        generation: 0,
                        speculable: true,
                        width_one: false,
                        ceiling: if rank == 1 { ceiling } else { 8 },
                    }],
                });
                if rank == 0 {
                    report.spec_round = Some(round.clone());
                }
                report
            })
            .collect()
    };
    let refused = plan_step(&reports(3));
    assert_eq!(
        refused.failure,
        Some(super::StepFailure::WideState { rank: 1 }),
        "rank 1 cannot stage the leader's length"
    );
    assert!(
        refused.spec_round.is_none(),
        "a refused lone-lane round is not carried"
    );
    let admitted = plan_step(&reports(8));
    assert_eq!(admitted.failure, None);
    assert_eq!(
        admitted
            .spec_round
            .as_ref()
            .map(|round| round.lengths.clone()),
        Some(vec![Some(4)]),
        "the world carries the round when every rank fits it"
    );
}

/// The C4 SHARE abort at the launch gate: two ranks' width-controller
/// tables pick different speculative graphs for the same round.
///
/// After a boundary installs the plan's `round_costs` on every rank,
/// `record_serial_spec_round` moves rank 0's table only; the followers
/// keep the boundary copy. A stretch's step 1 would therefore plan from
/// two tables. Here rank 0 prices `tokens8` cheapest and the followers
/// price `tokens7` cheapest, so the same gate ordinal holds two identities
/// and the gate fails closed. The production planner now keeps such a
/// boundary at one step
/// (`a_speculative_boundary_plans_one_decode_step`), so the two tables
/// never meet inside one stretch.
#[test]
fn a_rank_local_width_table_would_mismatch_the_next_spec_launch() {
    use crate::mtp_serve::{packed_device_catalog, RoundCosts, VerificationPolicy};

    fn spec_lane() -> crate::mtp_serve::ServingLane {
        let mut tokens = [-1i64; 8];
        tokens[0] = 53;
        let record = ember_core::mtp::Record {
            generation: 7,
            sequence: 5,
            consumed: 64,
            generated: 1,
            sampled: 53,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: 63,
            width: 1,
            tokens,
        };
        crate::mtp_serve::ServingLane::from_admission_record(
            &record,
            7,
            64,
            53,
            512,
            4_096,
            vec![248_044],
            ember_core::mtp::EosPolicy::default(),
            248_320,
            false,
            false,
        )
        .expect("a valid admission")
    }

    /// Three cost samples per rung is the controller's calibration. With
    /// an all-reject curve every rung expects one token, so the cheapest
    /// rung wins and takes the incumbent.
    fn table(cheap: usize) -> RoundCosts {
        let mut costs = RoundCosts::new().with_width_controller(true);
        for width in 2..=8 {
            let micros = if width == cheap {
                5_000
            } else {
                9_000 + width as u64 * 1_000
            };
            for _ in 0..crate::mtp_width::WIDTH_COST_CALIBRATION_SAMPLES {
                costs.observe_acceptance(
                    &format!("packed-speculative1x8-drafts7-tokens{width}"),
                    micros,
                    width - 1,
                    0,
                );
            }
        }
        costs
    }

    let names: Vec<String> = (2..=8)
        .map(|width| format!("packed-speculative1x8-drafts7-tokens{width}"))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let catalog = Arc::new(packed_device_catalog(&names));
    let policy = VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    let gate = ember_cuda::LaunchGate::new(DEGREE, Duration::from_secs(5));
    let mut threads = Vec::new();
    for rank in 0..DEGREE {
        let gate = Arc::clone(&gate);
        let catalog = Arc::clone(&catalog);
        threads.push(std::thread::spawn(move || {
            let mut lane = spec_lane();
            // Past the first-round StartWide branch: this is a steady
            // decision, the one a stretch's step 1 makes.
            lane.lane.generated = 30;
            let costs = table(if rank == 0 { 8 } else { 7 });
            let plan = catalog
                .plan_with_costs(std::slice::from_ref(&lane), &policy, &costs)
                .expect("the rank plans its round");
            let graph = plan.named.name.clone();
            let result = gate.wait(
                rank,
                ember_cuda::LaunchIdentity::new(7, 1, &graph),
                ember_cuda::BatchFingerprint::new(1, &[1]),
            );
            (rank, graph, result)
        }));
    }
    let results: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().expect("a rank thread"))
        .collect();
    assert_eq!(
        results[0].1, "packed-speculative1x8-drafts7-tokens8",
        "rank 0's post-commit table prices the wide rung"
    );
    for (rank, graph, _) in &results[1..] {
        assert_eq!(
            graph, "packed-speculative1x8-drafts7-tokens7",
            "rank {rank}'s boundary copy prices the narrow rung"
        );
    }
    for (rank, _, result) in results {
        let error = result.expect_err("one gate ordinal cannot hold two graphs");
        let typed = error
            .downcast::<ember_cuda::LaunchGateError>()
            .expect("a gate failure is typed");
        assert!(
            matches!(typed, ember_cuda::LaunchGateError::IdentityMismatch { .. }),
            "rank {rank}: {typed:?}"
        );
    }
}
