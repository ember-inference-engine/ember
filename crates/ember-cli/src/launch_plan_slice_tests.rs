//! A joiner's slice of one boundary: the rungs the plan orders behind its next
//! one, tested beside `launch_plan`.
//!
//! The cases live in their own file so the planner's module file stays under
//! the 5,000-line guard (the file-size guard). `launch_plan.rs` declares
//! the module with `#[path]`; the fixtures come from `launch_plan::tests`.

use super::tests::reports_with_decoding_rows;
use super::{
    plan_step, LaneReport, PrefillFailure, PrefillReport, PrefillWindow, StepFailure, StepReport,
    StepWork, PREFILL_AHEAD_RUNGS,
};

/// The rung over `[start, end` at the shared table's price.
fn rung(start: usize, end: usize) -> PrefillWindow {
    PrefillWindow {
        start,
        end,
        cost_us: crate::continuous::prefill_launch_cost_us(end - start),
    }
}

/// Four decoding lanes (slots 0-3) and the joiners in `ladders`: each is a
/// slot, its resident prefix and the rungs it has left, in ladder order.
fn world(step: u64, ladders: &[(i64, usize, &[PrefillWindow])]) -> Vec<StepReport> {
    reports_with_decoding_rows(step, 4, (0, 1_024))
        .into_iter()
        .map(|mut report| {
            report.lanes.remove(&4);
            report.prefill.clear();
            for &(slot, prefix_len, rungs) in ladders {
                let mut ahead = [None; PREFILL_AHEAD_RUNGS];
                for (entry, window) in ahead.iter_mut().zip(rungs.iter().skip(1)) {
                    *entry = Some(*window);
                }
                report
                    .lanes
                    .insert(slot, LaneReport::live(slot, prefix_len));
                report.prefill.insert(
                    slot,
                    PrefillReport {
                        prompt_len: rungs.last().expect("a joiner has a rung").end,
                        prefix_len,
                        next: rungs.first().copied(),
                        ahead,
                        launched: 0,
                        mtp: None,
                        held: false,
                        waited_us: 9_000,
                    },
                );
            }
            report
        })
        .collect()
}

fn planned(reports: &[StepReport]) -> StepWork {
    plan_step(reports).work.expect("a prefill decision")
}

/// The turns as `(slot, start, end)`, in launch order.
fn turns(work: &StepWork) -> Vec<(i64, usize, usize)> {
    work.prefill
        .iter()
        .map(|turn| (turn.slot, turn.start, turn.end))
        .collect()
}

/// A warm agent turn's ladder is a restore and one sampling rung the
/// log's `restore1`, `prefill128`). Both are priced at the narrowest rung, so
/// the pair fits the stall four decoding lanes leave and runs in one boundary
/// instead of two with a decode step between.
#[test]
fn a_warm_joiner_runs_its_restore_and_its_tail_in_one_boundary() {
    let ladder = [rung(17_920, 17_920), rung(17_920, 18_029)];
    let work = planned(&world(1, &[(4, 17_920, &ladder)]));
    assert_eq!(
        turns(&work),
        [(4, 17_920, 17_920), (4, 17_920, 18_029)],
        "{work:?}"
    );
    let spent: u64 = work.prefill.iter().map(|turn| turn.cost_us).sum();
    assert!(
        spent <= work.budget.stall_us,
        "{spent} in {:?}",
        work.budget
    );
    assert_eq!(work.budget.prefill_launches, 2);
    assert_eq!(work.budget.prefill_tokens, 109);
}

/// A slice is consecutive rungs: it ends at the first one the stall does not
/// fit, even when a later, narrower rung would. A cold ladder's 1,024-token
/// rungs therefore still run one per boundary.
#[test]
fn a_slice_ends_at_the_first_rung_the_stall_does_not_fit() {
    let wide = [
        rung(0, 1_024),
        rung(1_024, 2_048),
        rung(2_048, 2_048),
        rung(2_048, 2_100),
    ];
    let work = planned(&world(1, &[(4, 0, &wide)]));
    assert_eq!(turns(&work), [(4, 0, 1_024)], "two wide rungs do not fit");

    let hit = [
        rung(17_920, 17_920),
        rung(17_920, 18_944),
        rung(18_944, 18_944),
        rung(18_944, 19_000),
    ];
    let work = planned(&world(1, &[(4, 17_920, &hit)]));
    assert_eq!(
        turns(&work),
        [(4, 17_920, 17_920), (4, 17_920, 18_944)],
        "the snapshot does not fit behind the wide rung, and the tail does not jump it"
    );
}

/// The stall is first charged for every joiner's next rung, as before; only
/// what is left buys a following rung, first lane first. The launches then run
/// lane by lane: lane 4's second rung launches ahead of lane 5's next rung,
/// and lane 5 still gets the rung the old rule gave it in this boundary.
#[test]
fn the_stall_is_charged_for_every_next_rung_before_any_following_rung() {
    let first = [rung(17_920, 17_920), rung(17_920, 18_029)];
    let second = [rung(9_600, 9_600), rung(9_600, 9_700)];
    let work = planned(&world(1, &[(4, 17_920, &first), (5, 9_600, &second)]));
    // 141 ms of stall: two restores, then the longer prefix's tail; the
    // fourth 36 ms launch would be 144 ms.
    assert_eq!(
        turns(&work),
        [(4, 17_920, 17_920), (4, 17_920, 18_029), (5, 9_600, 9_600)],
        "{work:?}"
    );

    // A wide rung and a restore spend the stall: no rung is left to slice,
    // and the plan is the one-rung-per-joiner plan.
    let cold = [rung(0, 1_024), rung(1_024, 1_100)];
    let work = planned(&world(1, &[(4, 0, &cold), (5, 9_600, &second)]));
    assert_eq!(turns(&work), [(5, 9_600, 9_600), (4, 0, 1_024)], "{work:?}");
}

/// A giant is background work: it keeps the one launch its turn reserves, even
/// when its following rung would fit the stall.
#[test]
fn a_giant_keeps_one_launch() {
    let ladder = [rung(0, 128), rung(128, 256), rung(256, 400_000)];
    for step in [4, 5] {
        let work = planned(&world(step, &[(4, 0, &ladder)]));
        assert_eq!(turns(&work), [(4, 0, 128)], "step {step}: {work:?}");
    }
}

/// The rungs a slice may launch are part of the shape every rank must stage.
/// A rank that reports a different following rung fails the plan before any
/// launch, not after its peers ran a rung it does not hold.
#[test]
fn ranks_that_disagree_on_a_following_rung_fail_the_plan() {
    let ladder = [rung(17_920, 17_920), rung(17_920, 18_029)];
    let mut reports = world(1, &[(4, 17_920, &ladder)]);
    reports[2].prefill.get_mut(&4).expect("the joiner").ahead[0] = Some(rung(17_920, 18_030));
    let plan = plan_step(&reports);
    assert_eq!(
        plan.failure,
        Some(StepFailure::Prefill(PrefillFailure::Window { slot: 4 }))
    );
    assert!(plan.work.is_none(), "a failed plan carries no turn list");
}
