//! A joiner's slice of one boundary: the rungs the plan orders behind its next
//! one, tested beside `launch_plan`.
//!
//! The cases live in their own file so the planner's module file stays under
//! the 5,000-line guard (`tools/check-file-size.sh`). `launch_plan.rs` declares
//! the module with `#[path]`; the fixtures come from `launch_plan::tests`.

use super::tests::reports_with_decoding_rows;
use super::{
    plan_step, HostRestorePhase, LaneReport, PrefillFailure, PrefillReport, PrefillWindow,
    StepFailure, StepReport, StepWork, PREFILL_AHEAD_RUNGS,
};

/// The rung over `[start, end)` at the shared table's price.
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
                        host_origin: None,
                        host_restore: HostRestorePhase::None,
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

/// A warm agent turn's ladder is a restore and one sampling rung (the c34901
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

/// Under the legacy 36 ms state-transfer floor, four C64 joiners each carrying
/// a 4-rung agent ladder (`restore`, `prefill128`, `snapshot`, `terminal128`)
/// exhaust the 101.8 ms stall budget on just two `restore` launches (zero
/// prefills). With the leader's online measured rung costs, all four joiners
/// complete their full 4-rung ladders in one boundary while follower-local
/// costs are ignored.
#[test]
fn leader_measured_prefill_costs_pack_full_four_rung_ladders_and_ignore_followers() {
    let ladder = [
        rung(1024, 1024),
        rung(1024, 1152),
        rung(1152, 1152),
        rung(1152, 1280),
    ];
    let mut reports = reports_with_decoding_rows(1, 58, (0, 1_024));
    for report in &mut reports {
        report.lanes.remove(&58);
        report.prefill.clear();
        for slot in 58..62 {
            let mut ahead = [None; PREFILL_AHEAD_RUNGS];
            for (entry, window) in ahead.iter_mut().zip(ladder.iter().skip(1)) {
                *entry = Some(*window);
            }
            report.lanes.insert(slot, LaneReport::live(slot, 1024));
            report.prefill.insert(
                slot,
                PrefillReport {
                    prompt_len: 1280,
                    prefix_len: 1024,
                    next: Some(ladder[0]),
                    ahead,
                    launched: 0,
                    mtp: None,
                    held: false,
                    waited_us: 9_000,
                    host_origin: None,
                    host_restore: HostRestorePhase::None,
                },
            );
        }
    }
    // Static legacy costs: 101.8 ms budget fits only two 36 ms restores, zero prefills.
    let static_work = planned(&reports);
    assert_eq!(static_work.budget.stall_us, 101_800);
    assert_eq!(
        turns(&static_work),
        [(58, 1024, 1024), (59, 1024, 1024)],
        "legacy static costs spend the budget on two state transfers"
    );

    // Leader measured costs: state=400 us, w128=5_000 us -> 10.8 ms per 4-rung lane.
    // Divergent follower costs must be ignored.
    reports[0].prefill_costs =
        super::PrefillRungCosts::from_medians([400, 5_000, 8_000, 12_000, 18_000, 35_000, 65_000]);
    reports[1].prefill_costs = super::PrefillRungCosts::from_medians([
        99_000, 99_000, 99_000, 99_000, 99_000, 99_000, 99_000,
    ]);
    let measured_work = planned(&reports);
    assert_eq!(
        measured_work.prefill.len(),
        16,
        "all 4x4 rungs fit in one boundary"
    );
    let spent: u64 = measured_work.prefill.iter().map(|turn| turn.cost_us).sum();
    assert_eq!(spent, 4 * (400 + 5_000 + 400 + 5_000));
    assert!(spent <= measured_work.budget.stall_us);
    assert_eq!(measured_work.budget.prefill_tokens, 4 * 256);
}

/// With `PREFILL_AHEAD_RUNGS = 7` and online measured rung costs, a six-rung
/// multi-chunk ladder fits in one boundary instead of truncating at four rungs.
#[test]
fn measured_costs_slice_six_rungs_in_one_boundary() {
    let ladder = [
        rung(0, 0),
        rung(0, 1_024),
        rung(1_024, 2_048),
        rung(2_048, 3_072),
        rung(3_072, 3_072),
        rung(3_072, 3_328),
    ];
    let mut reports = world(1, &[(4, 0, &ladder)]);
    reports[0].prefill_costs =
        super::PrefillRungCosts::from_medians([400, 5_000, 8_000, 12_000, 18_000, 35_000, 65_000]);
    let work = planned(&reports);
    assert_eq!(work.prefill.len(), 6, "{work:?}");
    let spent: u64 = work.prefill.iter().map(|turn| turn.cost_us).sum();
    assert_eq!(spent, 400 + 18_000 + 18_000 + 18_000 + 400 + 8_000);
    assert!(spent <= work.budget.stall_us);
}
