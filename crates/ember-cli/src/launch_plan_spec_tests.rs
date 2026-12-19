//! Speculative boundary plan tests, tested beside `launch_plan`.
//!
//! These cases used to sit in `launch_plan.rs`'s inline `mod tests`. They live
//! in their own file so the planner's module file stays under the 5,000-line
//! guard (`tools/check-file-size.sh`). `launch_plan.rs` declares the module
//! with `#[path]`; the fixtures it uses come from `launch_plan::tests`.

use super::tests::DEGREE;
use super::{plan_step, StepReport};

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
        width_reason: None,
        probe: false,
        ledger_decision: None,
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
