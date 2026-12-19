//! The deferred-host-return vote: span/origin identity and the all-Ready
//! promotion decision. Tested beside `launch_plan` because it is the same
//! report/plan vote a joining lane already uses, with one extra readiness
//! fact. The fixtures come from `launch_plan::tests`.

use super::tests::reports_with_decoding_rows;
use super::{plan_step, HostRestorePhase, PrefillFailure, StepFailure};

const SLOT: i64 = 4;

/// Four decoding rows and one joining lane at `SLOT`. Every rank starts from
/// the same ordinary staged ladder; the caller replaces the joining lane's
/// prefix/readiness facts.
fn host_reports(
    step: u64,
    span: usize,
    phases: [HostRestorePhase; 4],
    origins: [Option<[u8; 32]>; 4],
    launched: usize,
) -> Vec<super::StepReport> {
    let mut reports = reports_with_decoding_rows(step, 4, (0, 1_024));
    for (rank, report) in reports.iter_mut().enumerate() {
        if let Some(lane) = report.lanes.get_mut(&SLOT) {
            lane.prefix_len = span;
        }
        let prefill = report
            .prefill
            .get_mut(&SLOT)
            .expect("the joining lane is reported");
        prefill.prefix_len = span;
        // A deferred return has staged no ladder yet: it publishes no rung
        // until the all-Ready plan's post-pass stages it.
        prefill.next = None;
        prefill.ahead = [None; super::PREFILL_AHEAD_RUNGS];
        prefill.launched = launched;
        prefill.host_origin = origins[rank];
        prefill.host_restore = phases[rank];
    }
    reports
}

fn origin(byte: u8) -> Option<[u8; 32]> {
    Some([byte; 32])
}

/// A rank still uploading keeps the whole world waiting: no turn, no `ready`,
/// no promotion, even on the ranks that finished first.
#[test]
fn one_pending_upload_keeps_the_return_out_of_every_launch() {
    let reports = host_reports(
        7,
        64,
        [
            HostRestorePhase::Ready,
            HostRestorePhase::Ready,
            HostRestorePhase::Pending,
            HostRestorePhase::Ready,
        ],
        [origin(1); 4],
        0,
    );
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert_eq!(work.waiting, vec![SLOT], "{work:?}");
    assert!(work.stage_restore.is_empty(), "{work:?}");
    assert!(work.prefill.is_empty(), "{work:?}");
    assert!(work.ready.is_empty(), "{work:?}");
    assert!(work.restage.is_empty(), "{work:?}");
}

/// Only every-rank `Ready` authorises the post-plan promotion, and the plan
/// names it as a stage decision rather than a turn (the next plan prices the
/// staged rung).
#[test]
fn every_ready_rank_gets_one_stage_decision() {
    let reports = host_reports(8, 64, [HostRestorePhase::Ready; 4], [origin(9); 4], 0);
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert_eq!(work.stage_restore, vec![SLOT], "{work:?}");
    assert!(work.waiting.is_empty(), "{work:?}");
    assert!(work.prefill.is_empty(), "{work:?}");
    assert!(work.ready.is_empty(), "{work:?}");
    assert!(work.restage.is_empty(), "{work:?}");
}

/// A failed ticket is a world miss even when every other rank uploaded the
/// same bytes. The plan demotes the lane before any rung launches.
#[test]
fn one_failed_ticket_restages_the_whole_lane() {
    let reports = host_reports(
        9,
        64,
        [
            HostRestorePhase::Ready,
            HostRestorePhase::Failed,
            HostRestorePhase::Ready,
            HostRestorePhase::Ready,
        ],
        [origin(3); 4],
        0,
    );
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert_eq!(work.restage, vec![SLOT], "{work:?}");
    assert!(work.stage_restore.is_empty(), "{work:?}");
    assert!(work.prefill.is_empty(), "{work:?}");
}

/// Equal spans are not equal publications: a rank holding a different origin
/// makes the restore unusable, exactly as the wave admission vote decides.
#[test]
fn a_different_origin_restages_without_a_launch() {
    let mut origins = [origin(4); 4];
    origins[2] = origin(5);
    let reports = host_reports(10, 64, [HostRestorePhase::Ready; 4], origins, 0);
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert_eq!(work.restage, vec![SLOT], "{work:?}");
    assert!(work.stage_restore.is_empty(), "{work:?}");
}

/// A prefix span disagreement is the same world miss even when every rank's
/// ticket is ready.
#[test]
fn a_different_span_restages_without_a_launch() {
    let mut reports = host_reports(11, 64, [HostRestorePhase::Ready; 4], [origin(6); 4], 0);
    if let Some(lane) = reports[2].lanes.get_mut(&SLOT) {
        lane.prefix_len = 60;
    }
    if let Some(prefill) = reports[2].prefill.get_mut(&SLOT) {
        prefill.prefix_len = 60;
    }
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert_eq!(work.restage, vec![SLOT], "{work:?}");
    assert!(work.stage_restore.is_empty(), "{work:?}");
}

/// After a rung launched there is no second shape to stage: an origin
/// disagreement is the typed step failure, not a silent demotion.
#[test]
fn a_host_disagreement_after_a_launch_is_typed() {
    let mut origins = [origin(7); 4];
    origins[1] = origin(8);
    let reports = host_reports(12, 64, [HostRestorePhase::Ready; 4], origins, 1);
    let plan = plan_step(&reports);
    assert_eq!(
        plan.failure,
        Some(StepFailure::Prefill(PrefillFailure::HostRestore {
            slot: SLOT
        })),
        "{plan:?}"
    );
    assert!(
        plan.work
            .as_ref()
            .is_none_or(|work| work.stage_restore.is_empty()),
        "{plan:?}"
    );
}

/// The no-host joining path is byte-identical: its window still prices an
/// ordinary turn and none of the deferred fields are involved.
#[test]
fn an_ordinary_join_still_runs_its_rung() {
    let reports = reports_with_decoding_rows(13, 4, (0, 1_024));
    let work = plan_step(&reports).work.expect("a joining lane is planned");
    assert!(
        work.prefill.iter().any(|turn| turn.slot == SLOT),
        "{work:?}"
    );
    assert!(work.stage_restore.is_empty(), "{work:?}");
    assert!(work.waiting.is_empty(), "{work:?}");
}
