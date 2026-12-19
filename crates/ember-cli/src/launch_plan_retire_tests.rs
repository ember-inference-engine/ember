//! Who answers a lane one or every rank lost: the `Lost`/`Failed` split of
//! `plan_step`, tested beside `launch_plan`.
//!
//! The cases live in their own file so the planner's module file stays under
//! the 5,000-line guard (`tools/check-file-size.sh`). `launch_plan.rs` declares
//! the module with `#[path]`; the fixtures come from `launch_plan::tests`.

use super::tests::{report, DEGREE};
use super::{plan_step, LaneReport, RetireReason};

/// A lane a rank stopped naming (it finished locally) is retired at the
/// same boundary, so the peers do not launch a shape without it. The
/// retirement is typed `Lost`: the survivors must not answer with a
/// truncated success.
#[test]
fn a_lane_missing_from_one_report_is_retired_not_launched() {
    let mut reports = vec![report(4, &[(0, LaneReport::live(0, 0))]); DEGREE];
    reports[2].lanes.clear();
    let plan = plan_step(&reports);
    assert!(plan.lanes.is_empty());
    assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
}

/// A lane-local failure is not a quiet client retirement: the plan retires
/// it everywhere with `Lost`, and a report that also carries a client
/// event cannot downgrade the reason.
#[test]
fn a_lane_one_rank_lost_is_a_typed_world_retirement() {
    let mut reports = Vec::new();
    for rank in 0..DEGREE {
        let mut lane = LaneReport::live(0, 0);
        lane.lost = rank == 2;
        lane.retire = rank == 2;
        reports.push(report(8, &[(0, lane)]));
    }
    let plan = plan_step(&reports);
    assert!(plan.lanes.is_empty());
    assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
}

/// A lane **every** rank lost locally has no surviving rank to answer for
/// the world: the plan keeps each rank's own typed refusal, so a
/// deterministic refusal reaches the client instead of a world
/// retirement. One healthy rank makes it a partial loss again, and a
/// client event never downgrades either one.
#[test]
fn a_lane_every_rank_lost_keeps_each_ranks_typed_failure() {
    let mut reports = Vec::new();
    for rank in 0..DEGREE {
        let mut lane = LaneReport::live(0, 0);
        lane.lost = true;
        lane.retire = rank == 1;
        reports.push(report(9, &[(0, lane)]));
    }
    let plan = plan_step(&reports);
    assert!(plan.lanes.is_empty());
    assert_eq!(plan.retire_reason(0), Some(RetireReason::Failed));

    reports[2].lanes.get_mut(&0).unwrap().lost = false;
    let plan = plan_step(&reports);
    assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));

    // A single-rank boot is the every-rank case: the lone rank's failure
    // is its own answer, exactly as before.
    let mut solo = LaneReport::live(0, 0);
    solo.lost = true;
    let plan = plan_step(&[report(9, &[(0, solo)])]);
    assert_eq!(plan.retire_reason(0), Some(RetireReason::Failed));
}

/// A world restore refusal outranks a lane loss: the refusing rank's
/// suffix can fail locally on the refused state, so every-rank loss is the
/// expected companion of a `RestoreRefused` fact. The refusal is the typed
/// world answer; the local failures are its symptoms.
#[test]
fn a_world_restore_refusal_outranks_an_every_rank_loss() {
    let mut reports = Vec::new();
    for _ in 0..DEGREE {
        let mut lane = LaneReport::live(0, 0);
        lane.lost = true;
        let mut report = report(3, &[(0, lane)]);
        report.restore_refused.insert(0);
        reports.push(report);
    }
    let plan = plan_step(&reports);
    assert_eq!(plan.retire_reason(0), Some(RetireReason::RestoreRefused));
}
