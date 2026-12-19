//! A join never meets a queued speculative round.
//!
//! A round queued behind the running one was chosen for the lane it follows
//! and is on the device before the next boundary's plan exists. A boundary
//! that adopted a join there would ask for the fallback board and then commit
//! the queued round instead of that board's: the same history would run a
//! different width than it does without a queue. So the boundary admits no
//! join while a round is queued, the step that drains the round queues no
//! other, and the join is adopted one boundary later, where the fallback
//! board is asked with nothing on the stream.
//!
//! The fixture (measured catalogue, seeded width controller, two-rung join)
//! follows the review reproduction at `agent-ember-tp4/ember@ad3b9062`.
use super::*;
use crate::contract_spec::SpecFrameOutcome;
use crate::mtp_serve::{RoundCosts, RoundPlan, VerificationPolicy};
use crate::serve::mtp::StagedBoundary;
use crate::serve::queued::SpecRoundRead;
use ember_core::completion::RecordLayout;
use ember_core::mtp::DeviceLane;
use std::collections::{BTreeSet, VecDeque};

/// The step identity the successor is prepared for (`spec_next_step`).
const STEP: u64 = 7;

/// Two completion frames: the running round writes 0, its successor 1.
const LAYOUT: [u64; 3] = [2, 16, 24];

/// One rank's serving state at the moment a successor may queue: a lone
/// speculative lane, the round the production chooser prepared for it, and
/// the plan that carries that round.
struct History {
    serving: Serving,
    lane: Live,
    device: DeviceLane,
    round: RoundPlan,
}

/// A cold width controller on the measured catalogue: the chooser starts at
/// the widest rung, and each committed round moves its next choice.
fn history() -> History {
    let catalog = mtp_seam_catalog();
    let costs = RoundCosts::new().with_ttl(Duration::MAX);
    let mut serving = replay_serving(false, &[], false);
    serving.rank = 0;
    serving.mtp = true;
    serving.mtp_policy = VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    serving.measured_round_costs = costs.clone();
    serving.mtp_round_costs = costs;
    serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    serving.spec_frame_probe = catalog
        .graphs()
        .iter()
        .map(|named| (named.name.clone(), Some(SpecFrameOutcome::Independent)))
        .collect();
    serving.mtp_catalog = Some(catalog);
    let (mut lane, device, _) = mtp_advanced_live(
        53,
        900,
        512,
        &[(vec![10, 11], 2, 12), (vec![13], 1, 14), (vec![15], 1, 16)],
    );
    lane.slot = 0;
    serving
        .prepare_step_plan(std::slice::from_ref(&lane), STEP, &BTreeSet::new())
        .expect("the chooser prepares the lone lane's next round");
    let round = serving
        .spec_round
        .take()
        .expect("the prepared plan carries the successor round");
    History {
        serving,
        lane,
        device,
        round,
    }
}

/// The launch record of `plan` for `lane`, writing completion frame `frame`.
fn record(lane: &Live, plan: &RoundPlan, frame: usize, queued: bool) -> StagedSpecRound {
    let sidecar = lane.mtp.as_ref().expect("the lane carries a sidecar");
    StagedSpecRound {
        plan: plan.clone(),
        graph: plan.named.name.clone(),
        sequence: 20 + frame as i64,
        frame,
        lengths: plan.lengths.clone(),
        slots: vec![usize::try_from(lane.slot).expect("a physical slot")],
        generations: vec![sidecar.lane.generation],
        pages_len: lane.pages.len(),
        exec: 200 + frame as u64,
        staged: None,
        zeros: Vec::new(),
        ticket: None,
        upload_event: None,
        upload_counts: Default::default(),
        stage_began: std::time::Instant::now(),
        launched_at: std::time::Instant::now(),
        plan_us: 0,
        stage_us: 0,
        builds_before: 0,
        queued,
        launch_us: 0,
        build_us: 0,
        gate_us: 0,
        gate_ns: 0,
        events: None,
        events_ok: false,
        wake_us: None,
        board_wait_us: 0,
        board_wake_us: 0,
        fence_before: (0, 0),
        split: None,
    }
}

/// Script the device's answer for one round of `plan` in `frame`: every
/// offered draft accepted, the outcome the queue gate reserves for.
fn script_widest(history: &mut History, frame: usize) {
    let length = history.round.lengths[0].expect("the lane is submitted");
    let limits = history.lane.mtp.as_ref().expect("a sidecar").limits.clone();
    let drafts: Vec<u32> = (0..length - 1).map(|index| 20 + index as u32).collect();
    let row = history.device.round(
        &history.round.named.graph,
        &limits,
        &drafts,
        length - 1,
        60 + length as u32,
    );
    let layout = RecordLayout::from_shape(&LAYOUT).expect("a two-frame layout");
    history
        .serving
        .spec_queue
        .test_reads
        .push_back(SpecRoundRead {
            layout,
            table: mtp_seam_record_table(layout, &[(frame, 0, row.clone())]).into(),
            pending: row.sampled,
            confidence: None,
            survival: None,
            read_us: 0,
        });
}

/// A lane mid-prefill with a rung still to run, which is what makes a
/// boundary plan ask for the fallback board.
fn joiner() -> Live {
    let mut ladder = pending_prefill_ladder(0, 64);
    ladder.reports[0].sample = true;
    ladder.reports.push(crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        bytes: 64,
        skipped: Vec::new(),
        sample: true,
        pending_input: false,
        prompt_start: 64,
        prompt_end: 128,
        frame: 0,
        sequence: 2,
        boundary: None,
    });
    let mut joiner = test_live(pair().0);
    joiner.slot = 4;
    joiner.ids = vec![1].into();
    joiner.budget = 64;
    joiner.pending = 0;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(ladder));
    joiner
}

/// The join boundary's plan: it names no speculative round and asks the
/// decode step for the fallback board.
fn plan_the_join(serving: &mut Serving, lane: &Live, step: u64) {
    let plan = serving
        .submit_step_plan(
            std::slice::from_ref(lane),
            std::slice::from_ref(&joiner()),
            step,
            true,
            &BTreeSet::new(),
        )
        .expect("the join boundary prices a plan");
    assert!(plan.fallback_round && plan.spec_round.is_none());
    assert!(serving.fallback_round, "the installed plan asks the step");
}

/// One real continuous boundary for a rank with `lives` and one held join
/// request. Returns how many lanes it admitted.
fn boundary(
    serving: &mut Serving,
    admission: &crate::continuous::WorldAdmission,
    held: &mut VecDeque<Job>,
    lives: &mut Vec<Live>,
    step: &mut u64,
) -> usize {
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission,
        rank: 0,
        wave: 2,
    };
    let mut admitted_here = 0usize;
    let mut oldest_admitted = None;
    let mut first_error = None;
    serving
        .continuous_boundary(
            held,
            lives,
            &mut joining,
            &mut deferred,
            &ctx,
            step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .expect("the boundary decides");
    assert!(first_error.is_none(), "{first_error:#?}");
    lives.append(&mut joining);
    admitted_here
}

/// The boundary that finds a queued round offers the world no free lane: the
/// announced join stays held, unrefused, and closes the queue for the step.
/// With the round drained, the next boundary adopts it.
#[test]
fn a_boundary_with_a_queued_round_admits_no_join() {
    const PAGE: usize = 16;
    let (body, _) = super::join::join_prompt(PAGE);
    let mut serving = super::join::join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 1, &[false])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("the rank enters");
    admission.set_live(0, 1);
    assert!(admission.announce_join(2, 1, &[false]), "the join");
    let key = crate::continuous::LaneKey::new(2, 0);

    let (mut lane, _, plan) = mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    lane.slot = 0;
    serving.spec_queue.round = Some(record(&lane, &plan, 1, true));
    let mut lives = vec![lane];
    let (server, _client) = pair();
    let mut held = VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body,
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    }]);
    let mut step = 0u64;

    assert!(serving.queued_round_holds_joins(lives.len()));
    let admitted = boundary(&mut serving, &admission, &mut held, &mut lives, &mut step);
    assert_eq!(admitted, 0, "no join is adopted behind a queued round");
    assert_eq!((held.len(), lives.len()), (1, 1), "the request waits");
    assert!(admission.is_pending_join(key), "waiting, not refused");
    assert!(
        serving.admission_join_active,
        "the waiting join stops the step from queueing another round"
    );

    // The step drained the round; a lane that ended would have dropped it.
    serving.spec_queue.round = None;
    step += 1;
    assert!(!serving.queued_round_holds_joins(lives.len()));
    let admitted = boundary(&mut serving, &admission, &mut held, &mut lives, &mut step);
    assert_eq!(admitted, 1, "the next boundary adopts the join");
    assert_eq!((held.len(), lives.len()), (0, 2));
}

/// A plan that asks for the fallback board is never answered by draining a
/// queued round: the step fails typed, the round's completion stays unread
/// and its tokens uncommitted, and the abort seam fences it.
#[test]
fn a_fallback_plan_refuses_the_queued_round_unread() {
    let mut history = history();
    plan_the_join(&mut history.serving, &history.lane, STEP);
    script_widest(&mut history, 1);
    history.serving.spec_queue.round = Some(record(&history.lane, &history.round, 1, true));
    let committed = history.lane.out.clone();

    let mut live = vec![history.lane];
    let Err(error) = history.serving.decode_step_ready(&mut live, 2) else {
        panic!("the step drained a round the fallback board did not price");
    };
    assert!(
        format!("{error:#}").contains("asks for the fallback board"),
        "{error:#}"
    );
    assert_eq!(live.len(), 1, "the lane is still the caller's to abort");
    assert_eq!(live[0].out, committed, "nothing of the round is committed");
    assert_eq!(
        history.serving.spec_queue.test_reads.len(),
        1,
        "the round's completion is never read"
    );
    assert!(history.serving.fence_all_inflight(), "the abort fences it");
    assert!(history.serving.spec_queue.round.is_none());
}

/// Commit the running round and its successor, the successor either queued
/// behind it or launched after it, then adopt a join at the next boundary.
/// Returns the round the fallback board names for the original lane, and the
/// lane's committed tokens.
fn fallback_after_two_rounds(queue: bool) -> (RoundPlan, Vec<u32>) {
    let mut history = history();
    let round = history.round.clone();

    // The running round. Its successor is prepared while it runs: launched
    // behind it, or kept staged for the launch after its commit.
    script_widest(&mut history, 0);
    history.serving.spec_inflight = true;
    history.serving.spec_inflight_round = Some(record(&history.lane, &round, 0, false));
    let successor = record(&history.lane, &round, 1, queue);
    let staged = if queue {
        history.serving.spec_queue.round = Some(successor);
        None
    } else {
        Some(successor)
    };
    let mut live = vec![history.lane];
    let done = history
        .serving
        .settle_spec_round(&mut live, 1, queue)
        .expect("the running round commits");
    assert!(done.is_empty(), "the lane continues");
    history.serving.spec_staged = staged;

    // The successor's boundary: no join is adopted (queued: held; staged: not
    // yet announced), so the prepared plan is reused and names the successor.
    let reused = history
        .serving
        .submit_step_plan(&live, &[], STEP, false, &BTreeSet::new())
        .expect("the prepared plan still fits");
    assert!(history.serving.spec_prepared_step_used);
    assert_eq!(reused.spec_round.as_ref(), Some(&round));
    assert!(!history.serving.fallback_round);
    let length = round.lengths[0].expect("the lane is submitted");
    let limits = live[0].mtp.as_ref().expect("a sidecar").limits.clone();
    let drafts: Vec<u32> = (0..length - 1).map(|index| 40 + index as u32).collect();
    let row = history.device.round(
        &round.named.graph,
        &limits,
        &drafts,
        length - 1,
        80 + length as u32,
    );
    let layout = RecordLayout::from_shape(&LAYOUT).expect("a two-frame layout");
    history
        .serving
        .spec_queue
        .test_reads
        .push_back(SpecRoundRead {
            layout,
            table: mtp_seam_record_table(layout, &[(1, 0, row.clone())]).into(),
            pending: row.sampled,
            confidence: None,
            survival: None,
            read_us: 0,
        });
    let done = if queue {
        history
            .serving
            .decode_step_ready(&mut live, 2)
            .expect("the queued step commits the successor")
    } else {
        let lane = &live[0];
        assert_eq!(
            history.serving.staged_boundary(lane),
            StagedBoundary::Launch
        );
        let staged = history
            .serving
            .take_staged_boundary(lane)
            .expect("the staged boundary")
            .expect("the boundary launches the staged successor");
        // What the launch does to the previous round's post-sync tail.
        history.serving.spec_post_sync_tail.launch().expect("read");
        history
            .serving
            .spec_post_sync_tail
            .reset()
            .expect("complete");
        history.serving.spec_inflight = true;
        history.serving.spec_inflight_round = Some(staged);
        history
            .serving
            .settle_spec_round(&mut live, 2, false)
            .expect("the staged successor commits")
    };
    assert!(done.is_empty(), "the lane continues");
    assert!(history.serving.spec_queue.round.is_none());

    // The join's boundary, with nothing on the stream in either schedule.
    let lane = live.pop().expect("the lane is live");
    plan_the_join(&mut history.serving, &lane, STEP + 1);
    history.serving.fallback_round = false;
    let fallback = history
        .serving
        .submit_fallback_plan(std::slice::from_ref(&lane), STEP + 1)
        .expect("the fallback board prices the original lane");
    let named = fallback
        .spec_round
        .clone()
        .expect("the board names the original lane's round");
    assert_eq!(history.serving.spec_round.as_ref(), Some(&named));
    (named, lane.out.clone())
}

/// The same committed history asks the same fallback board the same
/// question, queue or no queue: the join that waited one boundary gets the
/// round a join arriving at that boundary gets without a queue. The board
/// has moved off the rung the two committed rounds ran, so a round drained
/// in its place would have been a different width.
#[test]
fn a_join_held_behind_a_queued_round_takes_the_unqueued_fallback_round() {
    let (staged, staged_tokens) = fallback_after_two_rounds(false);
    let (queued, queued_tokens) = fallback_after_two_rounds(true);
    assert_eq!(queued_tokens, staged_tokens, "the committed prefix");
    assert_eq!(
        queued, staged,
        "same history: unqueued {} {:?} vs queued {} {:?}",
        staged.named.name, staged.lengths, queued.named.name, queued.lengths
    );
    let ran = history().round;
    assert_ne!(
        staged.lengths, ran.lengths,
        "the fallback board re-priced the lane: {}",
        staged.named.name
    );
}
