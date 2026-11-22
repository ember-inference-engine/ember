//! A speculative round launched behind the running one never moves the
//! committed prefix.
//!
//! The device may hold two launched rounds for one lane: R, which the host is
//! about to read, and Q, queued behind it on the other executable. Q is a
//! device fact before R's outcome is known, so every way R can end the lane
//! (a client that left, a stop, the stop id, the budget, a world abort) must
//! leave Q waited out and unread. The tests script both completion reads and
//! drive the production settle and step seams; a CPU replay has no launch.
use super::*;
use crate::serve::queued::{exec_behind, SpecRoundRead};

const LAYOUT: [u64; 3] = [2, 16, 24];

/// The lane `mtp_advanced_live` leaves after one committed round, at slot 0.
fn lane() -> (
    Live,
    ember_core::mtp::DeviceLane,
    crate::mtp_serve::RoundPlan,
) {
    let (mut lane, device, plan) = mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    lane.slot = 0;
    (lane, device, plan)
}

/// The launch record of one round of `plan` for `lane`, writing `frame`.
fn round_of(
    lane: &Live,
    plan: &crate::mtp_serve::RoundPlan,
    frame: usize,
    queued: bool,
) -> StagedSpecRound {
    let sidecar = lane.mtp.as_ref().expect("the lane carries a sidecar");
    StagedSpecRound {
        plan: plan.clone(),
        graph: plan.named.name.clone(),
        sequence: 6 + frame as i64,
        frame,
        lengths: plan.lengths.clone(),
        slots: vec![usize::try_from(lane.slot).expect("a physical slot")],
        generations: vec![sidecar.lane.generation],
        exec: 0,
        staged: None,
        zeros: Vec::new(),
        engram: None,
        ticket: None,
        upload_event: None,
        stage_began: std::time::Instant::now(),
        launched_at: std::time::Instant::now(),
        plan_us: 0,
        stage_us: 0,
        builds_before: 0,
        queued,
        launch_us: 0,
    }
}

/// What the device answers for one round: `accepted` of `drafts`, then
/// `sample`, in completion frame `frame`.
fn device_read(
    lane: &Live,
    device: &mut ember_core::mtp::DeviceLane,
    plan: &crate::mtp_serve::RoundPlan,
    frame: usize,
    drafts: &[u32],
    accepted: usize,
    sample: u32,
) -> SpecRoundRead {
    let limits = lane.mtp.as_ref().expect("a sidecar").limits.clone();
    let row = device.round(&plan.named.graph, &limits, drafts, accepted, sample);
    let layout = ember_core::completion::RecordLayout::from_shape(&LAYOUT).expect("a layout");
    SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(frame, 0, row.clone())]),
        pending: row.sampled,
        confidence: None,
        survival: None,
        read_us: 0,
    }
}

/// Put `round` in flight the way a launch leaves it.
fn in_flight(serving: &mut Serving, round: StagedSpecRound) {
    serving.spec_inflight = true;
    serving.spec_inflight_round = Some(round);
}

/// A streaming lane whose client closed before the first byte, so the lane's
/// next publication reads as a client that left.
fn gone_client(lane: &mut Live) {
    let (conn, client) = pair();
    drop(client);
    lane.streaming = true;
    lane.sink = LaneSink::new(conn).at_slot(0);
}

/// The schedule: R's publication finds the client gone while Q is already
/// on the device. Q is waited out and dropped; its completion is never read
/// and the committed prefix stays R's.
#[test]
fn a_cancel_with_a_round_queued_never_commits_it() {
    let mut serving = replay_serving(false, &[], false);
    let (mut lane, mut device, plan) = lane();
    gone_client(&mut lane);
    let running = round_of(&lane, &plan, 0, false);
    let queued = round_of(&lane, &plan, 1, true);
    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 6);
    let unread = device_read(&lane, &mut device, &plan, 1, &[7], 1, 8);
    in_flight(&mut serving, running);
    serving.spec_queue.round = Some(queued);
    serving.spec_queue.test_reads.push_back(read);

    let mut live = Vec::new();
    let mut done = serving
        .settle_spec_round(lane, &mut live, 1, true)
        .expect("a client that left is not a step failure");
    assert!(live.is_empty(), "the cancelled lane does not stay live");
    let lane = done.pop().expect("the cancelled lane is returned");
    assert!(lane.gone && lane.done);
    let prefix = lane.out.clone();
    let committed = lane.mtp.as_ref().expect("a sidecar").lane.generated;
    assert!(
        serving.spec_queue.round.is_some() && serving.spec_queue.drained,
        "the queued round was waited out and its record kept as this rank's step marker"
    );

    // The gone lane is held for the plan that retires it on every rank, so
    // this rank still enters the step its peers commit the queued round in.
    let held = serving
        .finish_done_lane(lane, &mut None)
        .expect("a gone lane is held for its plan");
    assert!(serving.spec_queue.round.is_some());
    serving.spec_queue.test_reads.push_back(unread);
    let mut live = vec![held];
    let mut done = serving
        .decode_step_ready(&mut live, 2)
        .expect("the queued step drops the round");
    let lane = done.pop().expect("the lane is still this rank's to hold");
    assert_eq!(lane.out, prefix, "a cancelled lane commits nothing after R");
    assert_eq!(
        lane.mtp.as_ref().expect("a sidecar").lane.generated,
        committed
    );
    assert!(serving.spec_queue.round.is_none() && !serving.spec_queue.drained);
    assert_eq!(
        serving.spec_queue.test_reads.len(),
        1,
        "the queued round's completion is never read"
    );
    assert!(!serving.spec_inflight && serving.spec_inflight_round.is_none());
}

/// A lane a host stop closed at R (`stopped`, not gone) drops the queued
/// round the same way: it is not held, so the record goes when the lane is
/// answered, before its pages are released.
#[test]
fn a_stopped_lane_drops_the_round_queued_behind_it() {
    let mut serving = replay_serving(false, &[], false);
    let (mut lane, mut device, plan) = lane();
    lane.stopped = true;
    lane.done = true;
    let prefix = lane.out.clone();
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    serving
        .spec_queue
        .test_reads
        .push_back(device_read(&lane, &mut device, &plan, 1, &[7], 1, 8));

    let mut live = vec![lane];
    let mut done = serving
        .decode_step_ready(&mut live, 2)
        .expect("the queued step drops the round");
    let lane = done.pop().expect("the stopped lane is returned");
    assert_eq!(lane.out, prefix);
    assert!(serving.spec_queue.round.is_none());
    assert_eq!(serving.spec_queue.test_reads.len(), 1);
}

/// The stop id sampled at R ends the lane with Q queued: Q is waited out, and
/// answering the lane drops its record.
#[test]
fn a_lane_that_ends_at_its_round_drops_the_queued_round() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, mut device, plan) = lane();
    let running = round_of(&lane, &plan, 0, false);
    let queued = round_of(&lane, &plan, 1, true);
    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 248044);
    in_flight(&mut serving, running);
    serving.spec_queue.round = Some(queued);
    serving.spec_queue.test_reads.push_back(read);

    let mut live = Vec::new();
    let mut done = serving
        .settle_spec_round(lane, &mut live, 1, true)
        .expect("the stop id is a normal end");
    let lane = done.pop().expect("the ended lane is returned");
    assert!(lane.done, "the stop id ends the lane");
    assert!(serving.spec_queue.round.is_some() && serving.spec_queue.drained);
    let prefix = lane.out.clone();
    assert!(
        serving.finish_done_lane(lane, &mut None).is_none(),
        "an ended lane is answered, not held"
    );
    assert!(
        serving.spec_queue.round.is_none() && !serving.spec_queue.drained,
        "answering the lane drops the queued round before its pages go"
    );
    assert!(!prefix.is_empty());
}

/// The budget is the one end the host can rule out before it queues: a round
/// is launched behind R only when it fits what R's widest outcome leaves.
#[test]
fn a_round_is_not_queued_past_what_the_running_round_can_spend() {
    let mut serving = replay_serving(false, &[], false);
    let (mut lane, _device, plan) = lane();
    let width = plan.lengths[0].expect("the lane is submitted");
    let running = round_of(&lane, &plan, 0, false);
    let mut successor = round_of(&lane, &plan, 1, false);
    // The twin a same-graph successor launches on.
    successor.exec = 11;
    let mut running_on_primary = running;
    running_on_primary.exec = 11;
    serving.spec_queue.twins.insert(plan.named.name.clone(), 12);
    assert!(
        serving.queued_launch_legal(&lane, &running_on_primary, &successor),
        "a lane with budget for both rounds queues"
    );
    // Leave room for R's widest outcome and one token less than Q reserves.
    let generated = lane.mtp.as_ref().expect("a sidecar").lane.generated;
    let sidecar = lane.mtp.as_mut().expect("a sidecar");
    sidecar.limits.max_new_tokens = generated + 2 * width - 1;
    assert!(
        !serving.queued_launch_legal(&lane, &running_on_primary, &successor),
        "R can leave fewer tokens than the successor verifies"
    );
    let sidecar = lane.mtp.as_mut().expect("a sidecar");
    sidecar.limits.max_new_tokens = generated + 2 * width;
    assert!(serving.queued_launch_legal(&lane, &running_on_primary, &successor));
    serving.spec_queue.twins.clear();
    assert!(
        !serving.queued_launch_legal(&lane, &running_on_primary, &successor),
        "the running executable is never launched again behind itself"
    );
}

/// One lane's committed tokens after R then Q, read serially (each round read
/// before the next exists) or with Q queued behind R.
fn committed_tokens(queue: bool, rounds: &[(Vec<u32>, usize, u32); 2]) -> (Vec<u32>, usize, i64) {
    let mut serving = replay_serving(false, &[], false);
    let (lane, mut device, plan) = lane();
    let mut live = Vec::new();
    let first = device_read(
        &lane,
        &mut device,
        &plan,
        0,
        &rounds[0].0,
        rounds[0].1,
        rounds[0].2,
    );
    let second = device_read(
        &lane,
        &mut device,
        &plan,
        1,
        &rounds[1].0,
        rounds[1].1,
        rounds[1].2,
    );
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    if queue {
        serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    }
    serving.spec_queue.test_reads.push_back(first);
    let done = serving
        .settle_spec_round(lane, &mut live, 1, queue)
        .expect("R commits");
    assert!(done.is_empty(), "the lane continues after R");
    serving.spec_queue.test_reads.push_back(second);
    let done = if queue {
        serving
            .decode_step_ready(&mut live, 2)
            .expect("the queued step commits Q")
    } else {
        let lane = live.pop().expect("the lane is live");
        // What the next launch does to the previous round's post-sync tail.
        serving.spec_post_sync_tail.launch().expect("R was read");
        serving.spec_post_sync_tail.reset().expect("R is complete");
        in_flight(&mut serving, round_of(&lane, &plan, 1, false));
        serving
            .settle_spec_round(lane, &mut live, 2, false)
            .expect("Q commits")
    };
    assert!(done.is_empty(), "the lane continues after Q");
    assert!(serving.spec_queue.round.is_none() && serving.spec_queue.test_reads.is_empty());
    let lane = live.pop().expect("the lane is live");
    let sidecar = lane.mtp.as_ref().expect("a sidecar");
    (lane.out.clone(), sidecar.lane.generated, lane.pending)
}

/// The queued schedule reads the same two records in the same order, so it
/// commits the serial schedule's tokens for every acceptance outcome.
#[test]
fn the_queued_schedule_commits_the_serial_schedules_tokens() {
    let (_, _, plan) = lane();
    let drafts = plan.named.graph.drafts;
    let all: Vec<u32> = (0..drafts as u32).map(|i| 20 + i).collect();
    let cases = [
        [(all.clone(), drafts, 40), (all.clone(), drafts, 41)],
        [(vec![5], 0, 6), (vec![7], 0, 8)],
        [(all.clone(), 1, 40), (vec![7, 9], 2, 8)],
    ];
    for rounds in &cases {
        let serial = committed_tokens(false, rounds);
        let queued = committed_tokens(true, rounds);
        assert_eq!(queued, serial, "acceptance {rounds:?}");
        assert!(serial.0.ends_with(&[rounds[1].2]), "{serial:?}");
    }
}

/// The step that commits a queued round ran a speculative round, and its
/// `[ round ]` line says so: a reader counts speculative rounds by that arm.
#[test]
fn a_queued_round_is_traced_as_a_speculative_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    let (lane, mut device, plan) = lane();
    let mut live = Vec::new();
    let first = device_read(&lane, &mut device, &plan, 0, &[5], 0, 6);
    let second = device_read(&lane, &mut device, &plan, 1, &[7], 0, 8);
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    serving.spec_queue.test_reads.push_back(first);
    let done = serving
        .settle_spec_round(lane, &mut live, 1, true)
        .expect("R commits");
    assert!(done.is_empty(), "the lane continues after R");
    serving.spec_queue.test_reads.push_back(second);

    serving.begin_world_round(&live, 2);
    let step = serving.decode_step_ready(&mut live, 2);
    serving.finish_world_round(step.is_ok());
    step.expect("the queued step commits Q");
    let line = crate::serve::round_trace::take_last_round_line().expect("the round is traced");
    assert!(
        line.contains(" step 2 lanes 1 arm spec graph ") && line.contains(" ok=1 lane 0 "),
        "{line}"
    );
}

/// A joiner's prefill stages the planes the queued round reads. It waits one
/// step, exactly as it does behind a prefetched dense step, and the wait
/// stops the queued step from queueing again.
#[test]
fn a_joiner_waits_one_step_behind_a_queued_round() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    assert!(serving.step_prefetched());
    let mut joiner = test_live(pair().0);
    joiner.slot = 4;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let mut joining = vec![joiner];
    let mut lives = vec![lane];
    let step = super::join::work_plan(vec![super::join::planned_turn(4, 0, 64)], Vec::new(), false);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &step, &mut None)
        .expect("the join is deferred, not failed");
    assert_eq!(joining.len(), 1, "the joiner did not prefill");
    assert_eq!(lives.len(), 1);
    assert!(serving.admission_join_active);
    assert_eq!(
        serving.queue_refusal(&lives[0]),
        Some("a joining lane needs the boundary's plan")
    );
}

/// A failed step after a queued launch leaves two launched rounds. The abort
/// fence drops both records and clears both Engram tickets before a lane's
/// pages are released.
#[test]
fn an_abort_after_a_queued_launch_drops_both_rounds_and_their_tickets() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let mut running = round_of(&lane, &plan, 0, false);
    running.ticket = Some(delivery.arm_for_test("running"));
    let mut queued = round_of(&lane, &plan, 1, true);
    queued.ticket = Some(delivery.arm_for_test("queued"));
    serving.engram_delivery = Some(delivery);
    in_flight(&mut serving, running);
    serving.spec_queue.round = Some(queued);

    assert!(serving.fence_all_inflight());

    assert!(serving.spec_queue.round.is_none() && !serving.spec_queue.drained);
    assert!(!serving.spec_inflight && serving.spec_inflight_round.is_none());
    let delivery = serving.engram_delivery.as_ref().expect("delivery");
    assert_eq!(delivery.pending_graph_for_test(), None);
    assert!(!serving.fence_all_inflight(), "nothing is left to fence");
}

/// A queued launch that fails must not free the successor's record: its host
/// frames are the source of copies already queued on the staging stream. The
/// record stays the rank's, marked unlaunched, and the failed step's fence
/// keeps the bytes until the staging event is proved, which a CPU replay
/// never does.
#[test]
fn a_failed_queued_launch_keeps_the_staged_bytes() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    let mut successor = round_of(&lane, &plan, 1, false);
    successor.upload_event = Some(7);
    // No twin was built, and the running round holds the graph's executable.
    let error = serving
        .launch_queued_round(successor, &lane)
        .expect_err("no executable is free");
    assert!(
        format!("{error:#}").contains("no executable free to queue on"),
        "{error:#}"
    );
    let held = serving
        .spec_queue
        .round
        .as_ref()
        .expect("the failed launch still owns the record");
    assert!(!held.queued, "the record never launched");
    assert_eq!(serving.spec_queue.launches, 0);

    assert!(serving.fence_all_inflight(), "the failed step fences it");
    assert!(serving.spec_queue.round.is_none() && serving.spec_inflight_round.is_none());
    assert_eq!(
        serving.spec_fenced.len(),
        1,
        "the bytes wait for the staging event"
    );
}

/// The fault that killed was a launch of the executable the running
/// round holds. The alternation never names it.
#[test]
fn the_successor_never_launches_the_running_executable() {
    let (primary, twin) = (11, 12);
    assert_eq!(exec_behind(primary, primary, Some(twin)), Some(twin));
    assert_eq!(exec_behind(twin, primary, Some(twin)), Some(primary));
    assert_eq!(exec_behind(primary, primary, None), None);
    // Another graph's executable is free whatever runs.
    assert_eq!(exec_behind(7, primary, None), Some(primary));
    let mut running = primary;
    for _ in 0..8 {
        let next = exec_behind(running, primary, Some(twin)).expect("a twin exists");
        assert_ne!(next, running);
        running = next;
    }
}

/// A queued launch is a second launched round, never a first one.
#[test]
#[should_panic(expected = "a round queues only behind a running one")]
fn a_queued_launch_needs_a_round_in_flight() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    let successor = round_of(&lane, &plan, 1, false);
    let _ = serving.launch_queued_round(successor, &lane);
}

/// At most two launched, unread rounds exist: one running, one queued.
#[test]
#[should_panic(expected = "a round queues only behind a running one")]
fn a_third_round_never_queues() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    let successor = round_of(&lane, &plan, 0, false);
    let _ = serving.launch_queued_round(successor, &lane);
}

/// The first launch of a step keeps exactly-one-in-flight: it may not start
/// while a queued round is still unread.
#[test]
#[should_panic(expected = "exactly one speculative round may be in flight")]
fn a_fresh_launch_never_overtakes_a_queued_round() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    let staged = round_of(&lane, &plan, 0, false);
    let _ = serving.launch_staged_spec_round(staged, &lane);
}

/// A boot that could not build every twin queues nothing, and says why; so
/// does a step with no announced successor boundary.
#[test]
fn a_boot_without_every_twin_never_queues() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, _plan) = lane();
    serving.spec_next_step = Some(3);
    assert_eq!(
        serving.queue_refusal(&lane),
        Some("this boot did not build every speculative twin")
    );
    serving.spec_queue.twins_complete = true;
    assert_eq!(serving.queue_refusal(&lane), None);
    serving.spec_next_step = None;
    assert_eq!(
        serving.queue_refusal(&lane),
        Some("no next boundary step was announced")
    );
}

/// tp4's schedule, with a client that closed in
/// place of its failed writer: one rank finds the client gone at R while
/// three peers stay healthy, with Q already launched on all four. The gone
/// rank drops Q and still answers the step's vote; the peers commit Q, and
/// nobody queues or prepares another round, so the next boundary's plan
/// retires the lane on every rank from the same launch stream.
#[test]
fn one_gone_client_in_four_ranks_keeps_the_world_on_one_schedule() {
    const RANKS: usize = 4;
    const GONE: usize = 2;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a world");
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.generation = 9;
                    serving.test_world = Some(world);
                    // Every rank could queue again; only the vote stops it.
                    serving.spec_queue.twins_complete = true;
                    serving.spec_next_step = Some(3);
                    let (mut lane, mut device, plan) = lane();
                    if rank == GONE {
                        gone_client(&mut lane);
                    }
                    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 6);
                    let next = device_read(&lane, &mut device, &plan, 1, &[7], 1, 8);
                    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
                    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
                    serving.spec_queue.test_reads.push_back(read);
                    let mut live = Vec::new();
                    let done = serving
                        .settle_spec_round(lane, &mut live, 1, true)
                        .expect("R settles on every rank");
                    for lane in done {
                        let held = serving
                            .finish_done_lane(lane, &mut None)
                            .expect("only the gone lane ends, and it is held");
                        live.push(held);
                    }
                    let after_r = live[0].out.clone();
                    serving.spec_queue.test_reads.push_back(next);
                    let done = serving
                        .decode_step_ready(&mut live, 2)
                        .expect("the queued step runs on every rank");
                    let lane = done
                        .into_iter()
                        .chain(live)
                        .next()
                        .expect("the lane survives the step");
                    (
                        lane.gone,
                        after_r,
                        lane.out.clone(),
                        serving.spec_queue.round.is_some(),
                        serving.spec_staged.is_some() || serving.prepared_step_plan.is_some(),
                        serving.spec_queue.test_reads.len(),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect::<Vec<_>>()
    });
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    let healthy = results[0].2.clone();
    for (rank, (gone, after_r, out, queued, prepared, unread)) in results.iter().enumerate() {
        assert_eq!(*gone, rank == GONE, "rank {rank}");
        assert!(!queued, "rank {rank} holds no queued round after the step");
        assert!(
            !prepared,
            "rank {rank} prepared no successor: the vote was no"
        );
        if rank == GONE {
            assert_eq!(out, after_r, "the gone rank commits nothing after R");
            assert_eq!(*unread, 1, "and never reads the queued round");
        } else {
            assert_eq!(out, &healthy, "rank {rank} commits the queued round");
            assert!(out.len() > after_r.len() && out.ends_with(&[8]));
            assert_eq!(*unread, 0);
        }
    }
}

/// The copy a relaxed-ordering host can read before the round's row landed:
/// `fresh` with the frame-0 row's sequence still the previous round's.
fn previous_sequence(fresh: &SpecRoundRead, lane: &Live) -> SpecRoundRead {
    let last = lane
        .mtp
        .as_ref()
        .expect("a sidecar")
        .lane
        .last_sequence
        .expect("the lane committed a round");
    let mut row = ember_core::completion::read_record(&fresh.table, &fresh.layout, 0, 0)
        .expect("the fresh row reads");
    row.sequence = last;
    SpecRoundRead {
        layout: fresh.layout,
        table: mtp_seam_record_table(fresh.layout, &[(0, 0, row)]),
        pending: fresh.pending,
        confidence: None,
        survival: None,
        read_us: 0,
    }
}

/// Settle one round whose first `copies` reads are `copy(fresh)` and whose
/// next read is `fresh`. Returns the lane's committed text and count, or its
/// failure, and how many scripted reads were never taken.
fn settle_with(
    queue: bool,
    copies: usize,
    copy: impl Fn(&SpecRoundRead, &Live) -> SpecRoundRead,
) -> (Result<(Vec<u32>, usize), String>, usize) {
    let mut serving = replay_serving(false, &[], false);
    let (lane, mut device, plan) = lane();
    let fresh = device_read(&lane, &mut device, &plan, 0, &[5], 1, 6);
    for _ in 0..copies {
        let early = copy(&fresh, &lane);
        serving.spec_queue.test_reads.push_back(early);
    }
    serving.spec_queue.test_reads.push_back(fresh);
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    if queue {
        serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    }
    let mut live = Vec::new();
    let mut done = serving
        .settle_spec_round(lane, &mut live, 1, queue)
        .expect("a refused round fails its lane, not the step");
    let left = serving.spec_queue.test_reads.len();
    if let Some(lane) = done.pop() {
        let failure = lane
            .failure
            .map_or_else(String::new, |error| format!("{error:#}"));
        return (Err(failure), left);
    }
    let lane = live.pop().expect("the lane is live");
    let generated = lane.mtp.as_ref().expect("a sidecar").lane.generated;
    (Ok((lane.out.clone(), generated)), left)
}

/// With relaxed ordering on, a lane failed with `submission
/// sequence 1293 did not advance past 1293`, the previous round's row. A copy
/// that shows the previous sequence is copied again, and the round commits
/// what a clean read commits, with or without a round queued behind it.
#[test]
fn a_copy_that_shows_the_previous_sequence_is_copied_again_and_commits() {
    for queue in [false, true] {
        let (clean, _) = settle_with(queue, 0, previous_sequence);
        let clean = clean.expect("a clean read commits");
        for copies in [1, 3] {
            let (settled, left) = settle_with(queue, copies, previous_sequence);
            assert_eq!(settled, Ok(clean.clone()), "queue={queue} copies={copies}");
            assert_eq!(left, 0, "the fresh copy was the one read");
        }
    }
}

/// A row that never advances is refused exactly as before, after the bound:
/// one read and `RECOPY_LIMIT` copies, and the next read is never taken.
#[test]
fn a_row_that_never_advances_is_refused_after_the_recopy_bound() {
    let limit = usize::try_from(crate::session::RECOPY_LIMIT).expect("a small bound");
    for queue in [false, true] {
        let (settled, left) = settle_with(queue, limit + 1, previous_sequence);
        let failure = settled.expect_err("the stale row is refused");
        assert!(failure.contains("did not advance past"), "{failure}");
        assert_eq!(left, 1, "queue={queue}");
    }
}

/// A queued round's pending word is a pinned copy that starts as
/// `PENDING_UNLANDED`. A read that finds it there is read again until the
/// copy lands; a word that never lands reads as the staged -1, as before.
#[test]
fn a_pending_word_that_has_not_landed_is_read_again() {
    let unlanded = |fresh: &SpecRoundRead, _: &Live| SpecRoundRead {
        layout: fresh.layout,
        table: fresh.table.clone(),
        pending: crate::serve::queued::PENDING_UNLANDED,
        confidence: None,
        survival: None,
        read_us: 0,
    };
    let (clean, _) = settle_with(true, 0, unlanded);
    let (settled, left) = settle_with(true, 2, unlanded);
    assert_eq!(settled, clean);
    assert!(settled.is_ok());
    assert_eq!(left, 0);
}
