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
use std::io::BufRead;

const LAYOUT: [u64; 3] = [2, 16, 24];

fn trace_commits(serving: &mut Serving, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "ember-queued-step-{tag}-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    serving.step_log = Some(crate::profile::StepLog::open(&path, 0).unwrap());
    path
}

fn recorded_steps(path: std::path::PathBuf) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// A clean planner-ledger fixture for the custody seam. The writer lives on
/// this test thread; `finish` seals the stream before the rows are read.
fn open_ledger(tag: &str) -> (std::path::PathBuf, crate::planner_ledger::Recording) {
    let dir = std::env::temp_dir().join(format!(
        "ember-queued-ledger-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("ledger fixture directory");
    let sha = "1".repeat(64);
    let manifest = serde_json::json!({
        "main": {"sha": "1".repeat(40)},
        "merged_tree": "2".repeat(40),
        "build": {"sha256": sha, "dirty": false, "skipped": false},
    });
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).expect("manifest");
    let writer =
        crate::planner_ledger::open_at(&dir, 0, serde_json::json!({"fixture": true}), &sha)
            .expect("open fixture ledger");
    (dir, writer)
}

fn read_ledger_rows(dir: &std::path::Path) -> Vec<serde_json::Value> {
    std::io::BufReader::new(std::fs::File::open(dir.join("rank-0.jsonl")).expect("rank stream"))
        .lines()
        .map(|line| serde_json::from_str(&line.expect("line")).expect("row"))
        .collect()
}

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

#[test]
fn a_decoded_stop_attaches_to_the_last_commit_not_a_new_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::new(wire_tokenizer());
    let path = trace_commits(&mut serving, "decoded-stop");
    let (mut live, _, _) = lane();
    let (conn, _client) = pair();
    live.sink = LaneSink::new(conn).at_slot(0);
    live.streaming = false;
    live.out = vec![1, 2]; // "hi there"
    live.req = serde_json::json!({"stop": [" there"]}).into();
    let committed = &live.mtp.as_ref().unwrap().lane;
    let (generation, sequence) = (committed.generation, committed.last_sequence.unwrap());
    let mut failure = None;
    assert!(serving.finish_lane(live, &mut failure).is_none());
    assert!(failure.is_none(), "{failure:?}");
    assert_eq!(
        recorded_steps(path),
        [
            serde_json::json!({"profile":"ledger_end", "rank":0, "slot":0,
            "generation":generation, "sequence":sequence, "end":"stop_string",
            "reason":"decoded_stop"})
        ]
    );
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
        pages_len: lane.pages.len(),
        exec: 0,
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
        table: mtp_seam_record_table(layout, &[(frame, 0, row.clone())]).into(),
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
    close_client(&conn, client);
    lane.streaming = true;
    lane.sink = LaneSink::new(conn).at_slot(0);
}

/// The #783 schedule: R's publication finds the client gone while Q is already
/// on the device. Q is waited out and dropped; its completion is never read
/// and the committed prefix stays R's.
#[test]
fn a_cancel_with_a_round_queued_never_commits_it() {
    let mut serving = replay_serving(false, &[], false);
    let path = trace_commits(&mut serving, "disconnect");
    let (mut lane, mut device, plan) = lane();
    gone_client(&mut lane);
    let running = round_of(&lane, &plan, 0, false);
    let queued = round_of(&lane, &plan, 1, true);
    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 6);
    let unread = device_read(&lane, &mut device, &plan, 1, &[7], 1, 8);
    in_flight(&mut serving, running);
    serving.spec_queue.round = Some(queued);
    serving.spec_queue.test_reads.push_back(read);

    let mut live = vec![lane];
    let mut done = serving
        .settle_spec_round(&mut live, 1, true)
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

    let steps = recorded_steps(path);
    let mut rows = steps
        .iter()
        .filter_map(|step| step["ledger"].as_array())
        .flatten();
    assert_eq!(rows.next().unwrap()["end"], "disconnect", "R committed");
    assert!(rows.next().is_none(), "Q retired without a commit");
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

/// A queued round whose page row no longer matches the lane is fenced, not
/// committed into a live lane.
///
/// The queued launch was issued before the boundary could grow a pooled lane's
/// page table. If a later boundary appended ids anyway, the frame on the
/// stream carries a short row; the step must fail closed after fencing it,
/// before the abort releases the lane's pages or cache checkpoint.
#[test]
fn a_page_grown_queued_round_is_fenced_before_a_live_lane_continues() {
    let mut serving = replay_serving(false, &[], false);
    let (mut lane, _device, plan) = lane();
    let queued = round_of(&lane, &plan, 1, true);
    lane.pages.push(1);
    serving.spec_queue.round = Some(queued);

    let mut live = vec![lane];
    let error = serving
        .decode_step_ready(&mut live, 2)
        .err()
        .expect("a short page row is a typed step failure");
    assert!(
        error.to_string().contains("page row is shorter"),
        "{error:#}"
    );
    assert!(
        serving.spec_queue.round.is_none(),
        "the launch is fenced before the abort releases anything"
    );
    assert_eq!(live.len(), 1, "the lane stays live for the abort authority");
}

#[test]
fn queued_read_failure_keeps_the_lease_and_answers_the_client_on_abort() {
    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(crate::rank_group::RankWorld::new(vec![0]).unwrap());
    let (mut lane, _, plan) = lane();
    let (conn, client) = pair();
    lane.sink = LaneSink::new(conn).at_slot(lane.slot);
    lane.streaming = true;
    lane.sink.begin_sse().unwrap();
    let pool = PagePool::new(1);
    let lease = pool.lease(1).unwrap();
    lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
    lane.pool_lease = Some(lease);
    serving.kv_pool = Some(pool);
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));

    // No completion for the launched round. The real settle returns the
    // replay read error; it must not close the socket or return the page.
    let mut live = vec![lane];
    let error = serving.decode_queued_step(&mut live, 2).err().unwrap();
    assert!(
        error.to_string().contains("scripted no completion"),
        "{error:#}"
    );
    assert_eq!(pool_free(&serving), Some(0));
    serving.abandon_wave_and_clear(&mut live, [], Vec::new(), &error, false, true);
    drop(live);
    assert_eq!(pool_free(&serving), Some(1));
    let reply = read_reply(client);
    assert_eq!(reply.matches("data: {\"error\"").count(), 1, "{reply}");
    assert!(!reply.contains("[DONE]"), "{reply}");
}

/// The stop id sampled at R ends the lane with Q queued: Q is waited out, and
/// answering the lane drops its record.
#[test]
fn a_lane_that_ends_at_its_round_drops_the_queued_round() {
    let mut serving = replay_serving(false, &[], false);
    let (lane, mut device, plan) = lane();
    // A checkpoint stored by an earlier turn is not part of this turn's
    // speculative state: the truncated terminal must drop Q before the cache
    // finalizer, and it must not retire or rewrite that entry.
    serving.session_cache = true;
    serving.cached.push_back(cached(&[7u32; 16], 7, 0, 1));
    let running = round_of(&lane, &plan, 0, false);
    let queued = round_of(&lane, &plan, 1, true);
    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 248044);
    in_flight(&mut serving, running);
    serving.spec_queue.round = Some(queued);
    serving.spec_queue.test_reads.push_back(read);

    let mut live = vec![lane];
    let mut done = serving
        .settle_spec_round(&mut live, 1, true)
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
    assert_eq!(
        serving.cached.len(),
        1,
        "the truncated terminal leaves the earlier checkpoint resident"
    );
    assert_eq!(
        serving.cached[0].slot, 7,
        "the discarded speculative round did not re-stamp the checkpoint row"
    );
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
    assert_eq!(
        serving.queued_launch_refusal(&lane, &running_on_primary, &successor),
        None,
        "a lane with budget for both rounds queues"
    );
    // Leave room for R's widest outcome and one token less than Q reserves.
    let generated = lane.mtp.as_ref().expect("a sidecar").lane.generated;
    let sidecar = lane.mtp.as_mut().expect("a sidecar");
    sidecar.limits.max_new_tokens = generated + 2 * width - 1;
    assert_eq!(
        serving.queued_launch_refusal(&lane, &running_on_primary, &successor),
        Some(QueueRefusal::LengthOverCeiling),
        "R can leave fewer tokens than the successor verifies"
    );
    let sidecar = lane.mtp.as_mut().expect("a sidecar");
    sidecar.limits.max_new_tokens = generated + 2 * width;
    assert_eq!(
        serving.queued_launch_refusal(&lane, &running_on_primary, &successor),
        None
    );
    serving.spec_queue.twins.clear();
    assert_eq!(
        serving.queued_launch_refusal(&lane, &running_on_primary, &successor),
        Some(QueueRefusal::ExecBusy),
        "the running executable is never launched again behind itself"
    );
}

/// #998 (MAILBOX TIMEOUT): a `max_tokens` 16 lane's first round R leaves less
/// than the successor S reserves, so S is refused behind R
/// (`LengthOverCeiling`) and stays staged for the next boundary. S must not
/// hold an Engram ticket then: a ticket armed for a graph nobody launched
/// parks the table's mailbox worker on the ring until `MAILBOX_TIMEOUT`, and
/// S's own launch at the next step reports that timeout and aborts the world.
#[test]
fn a_successor_refused_behind_the_running_round_holds_no_engram_ticket() {
    let mut serving = replay_serving(false, &[], false);
    serving.engram_mode = crate::engram_delivery::EngramMode::Full;
    serving.spec_queue.twins_complete = true;
    serving.spec_next_step = Some(3);
    let catalog = mtp_seam_catalog();
    let (mut lane, mut device, plan) = lane();
    serving.spec_queue.twins.insert(plan.named.name.clone(), 12);
    let width = plan.lengths[0].expect("the lane is submitted");
    let generated = lane.mtp.as_ref().expect("a sidecar").lane.generated;
    // R's widest outcome leaves one token less than S reserves.
    let budget = generated + 2 * width - 1;
    assert!(
        generated + catalog.max_drafts() + 1 < budget,
        "the budget leaves room to prepare a successor"
    );
    lane.budget = u32::try_from(budget).expect("a small budget");
    lane.mtp.as_mut().expect("a sidecar").limits.max_new_tokens = budget;

    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let mut running = round_of(&lane, &plan, 0, false);
    running.exec = 11;
    running.ticket = Some(delivery.arm_for_test(&plan.named.name));
    serving.engram_delivery = Some(delivery);
    in_flight(&mut serving, running);
    let mut successor = round_of(&lane, &plan, 1, false);
    successor.exec = 11;
    serving.spec_queue.test_successor = Some(successor);
    serving
        .spec_queue
        .test_reads
        .push_back(device_read(&lane, &mut device, &plan, 0, &[5], 1, 6));

    let mut live = vec![lane];
    serving
        .finish_spec_round(&mut live, Some(&catalog), 1, false)
        .expect("R settles");

    assert!(
        serving.spec_queue.round.is_none(),
        "S was not queued behind R"
    );
    assert!(
        serving.spec_staged.is_some(),
        "S stays staged for the next boundary's launch"
    );
    let delivery = serving.engram_delivery.as_ref().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "R's ticket is finished and the unlaunched successor holds none"
    );
}

/// One lane's committed tokens after R then Q, read serially (each round read
/// before the next exists) or with Q queued behind R.
fn committed_tokens(queue: bool, rounds: &[(Vec<u32>, usize, u32); 2]) -> (Vec<u32>, usize, i64) {
    let mut serving = replay_serving(false, &[], false);
    let (lane, mut device, plan) = lane();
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
    let mut live = vec![lane];
    let done = serving
        .settle_spec_round(&mut live, 1, queue)
        .expect("R commits");
    assert!(done.is_empty(), "the lane continues after R");
    serving.spec_queue.test_reads.push_back(second);
    let done = if queue {
        serving
            .decode_step_ready(&mut live, 2)
            .expect("the queued step commits Q")
    } else {
        // What the next launch does to the previous round's post-sync tail.
        serving.spec_post_sync_tail.launch().expect("R was read");
        serving.spec_post_sync_tail.reset().expect("R is complete");
        in_flight(&mut serving, round_of(&live[0], &plan, 1, false));
        serving
            .settle_spec_round(&mut live, 2, false)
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

/// CPU replay of the C1 post-wait path. The scripted device and frame setup
/// are outside both probes. Measure allocator traffic and wall time on
/// separate passes so allocation counting is never inside the clock.
#[test]
#[ignore = "C1 pipeline settle receipt; run optimized with --ignored --nocapture"]
fn c1_pipeline_settle_cost() {
    // Four published tokens per round. Sample 64 rounds near short, medium
    // and long real completions rather than pricing every round at 8k.
    const START: [usize; 3] = [0, 256, 1344];
    const WINDOW: usize = 64;
    for count in [true, false] {
        let mut serving = replay_serving(false, &[], false);
        serving.test_world = Some(crate::rank_group::RankWorld::new(vec![0]).unwrap());
        let (mut lane, mut device, plan) = mtp_advanced_live(8, 1, 8192, &[]);
        lane.slot = 0;
        lane.mtp.as_mut().unwrap().limits.context_tokens = 8192;
        let mut live = vec![lane];
        let mut bytes = [0u64; 3];
        let mut calls = [0u64; 3];
        let mut ns = [0u128; 3];
        for step in 0..START[2] + WINDOW {
            if step != 0 {
                serving.spec_post_sync_tail.launch().unwrap();
                serving.spec_post_sync_tail.reset().unwrap();
            }
            let frame = step % 2;
            let lane = &live[0];
            let read = device_read(lane, &mut device, &plan, frame, &[2, 3, 4], 3, 5);
            in_flight(&mut serving, round_of(lane, &plan, frame, false));
            serving.spec_queue.test_reads.push_back(read);
            let mut settle = || serving.settle_spec_round(&mut live, step as i64, false);
            let result = match START.iter().position(|&s| (s..s + WINDOW).contains(&step)) {
                Some(bin) if count => {
                    let (alloc, result) = super::alloc_probe::count_allocations(settle);
                    bytes[bin] += alloc.bytes;
                    calls[bin] += alloc.allocations;
                    result
                }
                Some(bin) => {
                    let clock = std::time::Instant::now();
                    let result = settle();
                    ns[bin] += clock.elapsed().as_nanos();
                    result
                }
                None => settle(),
            };
            assert!(result.unwrap().is_empty());
        }
        let tokens = &live[0].out;
        assert_eq!(tokens[0], 1);
        assert_eq!(tokens.len(), 1 + 4 * (START[2] + WINDOW));
        assert!(tokens[1..].chunks_exact(4).all(|row| row == [2, 3, 4, 5]));
        for (bin, start) in START.iter().enumerate() {
            let history = 1 + 4 * start;
            if count {
                println!(
                    "history_start={history} calls/round={:.2} requested_B/round={:.1}",
                    calls[bin] as f64 / WINDOW as f64,
                    bytes[bin] as f64 / WINDOW as f64
                );
            } else {
                println!(
                    "history_start={history} ns/round={:.1}",
                    ns[bin] as f64 / WINDOW as f64
                );
            }
        }
    }
}

/// The step that commits a queued round ran a speculative round, and its
/// `[ round ]` line says so: a reader counts speculative rounds by that arm.
#[test]
fn a_queued_round_is_traced_as_a_speculative_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    let path = trace_commits(&mut serving, "progress");
    let (lane, mut device, plan) = lane();
    let first = device_read(&lane, &mut device, &plan, 0, &[5], 0, 6);
    let second = device_read(&lane, &mut device, &plan, 1, &[7, 9], 1, 8);
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    serving.spec_queue.test_reads.push_back(first);
    let mut live = vec![lane];
    let done = serving
        .settle_spec_round(&mut live, 1, true)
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
    assert!(
        line.contains("successor_queued=") && line.contains(" queue_reason="),
        "a successful C1 round names both its launch and its reason: {line}"
    );

    // Q was prepared before R committed. Its ledger must use Q's completion
    // frame and post-commit budget, not R's record or the projected budget.
    let records = recorded_steps(path);
    assert_eq!(records.len(), 2);
    for (step, (offered, accepted, emitted)) in records.iter().zip([(1, 0, 1), (2, 1, 2)]) {
        let [row] = step["ledger"].as_array().unwrap().as_slice() else {
            panic!("expected only the committed lane in {step}");
        };
        assert_eq!(row["p"], plan.named.graph.packed);
        assert_eq!(row["offered"], offered);
        assert_eq!(row["accepted"], accepted);
        assert_eq!(row["emitted"], emitted);
        assert_eq!(row["end"], "continuing");
    }
    let sidecar = live[0].mtp.as_ref().unwrap();
    let remaining = |index: usize| {
        records[index]["ledger"][0]["remaining_output"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(remaining(1), sidecar.lane.remaining(&sidecar.limits) as u64);
    assert_eq!(
        remaining(0) - remaining(1),
        2,
        "Q spends only its two committed tokens"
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
        Some(QueueRefusal::JoinPending)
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

/// The fault that killed #613 was a launch of the executable the running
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

/// A boot with no legacy mailbox table need not access the session at all
/// when staging speculative decode. The replay's empty SessionSlot panics on
/// dereference, so it also catches a per-round package metadata re-probe.
#[test]
fn absent_boot_ple_table_needs_no_session_for_speculative_rounds() {
    let mut serving = replay_serving(false, &[], false);
    assert!(serving.table.is_none());
    for width in [1, 8, 1] {
        serving.mtp_fetch_ple(width).unwrap();
    }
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
        Some(QueueRefusal::TwinsIncomplete)
    );
    serving.spec_queue.twins_complete = true;
    assert_eq!(serving.queue_refusal(&lane), None);
    serving.spec_next_step = None;
    assert_eq!(serving.queue_refusal(&lane), Some(QueueRefusal::NoNextStep));
}

/// tp4's schedule (`david/ember#603` c39079), with a client that closed in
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
                    let mut live = vec![lane];
                    let done = serving
                        .settle_spec_round(&mut live, 1, true)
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

/// R's publication loses one rank's client after Q's plan was prepared.
/// Exercise the admission and finalization *between* R and Q: a drained
/// launch record still owes a world vote before the waiting join may run.
#[test]
fn a_gone_client_with_a_queued_successor_keeps_the_held_join_world_aligned() {
    use crate::continuous::WorldAdmission;
    use crate::launch_plan::RetireReason;
    use std::sync::Arc;

    const RANKS: usize = 4;
    const GONE: usize = 0;
    const PAGE: usize = 16;
    const WAVE: u64 = 1;

    let (body, _) = super::join::join_prompt(PAGE);
    let timeout = Duration::from_secs(5);
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], timeout)
        .expect("a four-rank world");
    let admission = WorldAdmission::with_timeout(RANKS, timeout);
    admission.announce_initial(WAVE, 1, &[false]).unwrap();
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let admission = &admission;
            scope.spawn(move || admission.enter_wave(rank, WAVE).unwrap());
        }
    });
    for rank in 0..RANKS {
        admission.set_live(rank, 1);
    }
    assert!(admission.announce_join(2, 1, &[false]));

    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                let admission = &admission;
                let body = body.clone();
                scope.spawn(move || -> anyhow::Result<()> {
                    let mut serving = super::join::join_restore_serving(PAGE);
                    serving.max_batch = 4;
                    serving.kv_pool = Some(ember_core::PagePool::new(256));
                    serving.join_preadmit = false;
                    serving.world = true;
                    serving.rank = rank;
                    serving.generation = WAVE;
                    serving.test_world = Some(world);
                    let catalog = mtp_seam_catalog();
                    serving.mtp = true;
                    serving.mtp_policy = mtp_seam_policy(&catalog);
                    serving.mtp_catalog = Some(catalog);

                    let (mut lane, mut device, plan) = lane();
                    if rank == GONE {
                        gone_client(&mut lane);
                    }
                    let projection = serving.prepare_step_plan(
                        std::slice::from_ref(&lane),
                        0,
                        &Default::default(),
                    )?;
                    let queued = projection.spec_round.as_ref().expect("priced successor");
                    let read = device_read(&lane, &mut device, &plan, 0, &[5], 1, 6);
                    let next = device_read(&lane, &mut device, queued, 1, &[7], 1, 8);
                    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
                    serving.spec_queue.round = Some(round_of(&lane, queued, 1, true));
                    serving.spec_queue.test_reads.extend([read, next]);
                    let mut live = vec![lane];
                    let done = serving.settle_spec_round(&mut live, 1, true)?;
                    for lane in done {
                        if let Some(held) = serving.finish_done_lane(lane, &mut None) {
                            live.push(held);
                        }
                    }
                    assert_eq!(live[0].gone, rank == GONE);
                    let after_r = live[0].out.len();
                    let (server, _client) = pair();
                    let mut held = std::collections::VecDeque::from([Job {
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
                    let ctx = WaveAdmissionContext {
                        admission,
                        rank,
                        wave: WAVE,
                    };
                    let mut boundary = |serving: &mut Serving,
                                        live: &mut Vec<Live>,
                                        mut step,
                                        expected|
                     -> anyhow::Result<_> {
                        let mut joining = Vec::new();
                        let mut count = 0;
                        let mut error = None;
                        serving.continuous_boundary(
                            &mut held,
                            live,
                            &mut joining,
                            &mut DeferredWave::default(),
                            &ctx,
                            &mut step,
                            &mut count,
                            &mut None,
                            &mut error,
                        )?;
                        assert_eq!(count, expected, "rank {rank}, admission step {step}");
                        let plan = serving.submit_step_plan(
                            live,
                            &joining,
                            step,
                            !joining.is_empty(),
                            &Default::default(),
                        )?;
                        serving.apply_planned_refusals(&plan, live, &mut joining);
                        serving.retire_planned_lanes(live, &mut error, &plan);
                        serving.retire_planned_lanes(&mut joining, &mut error, &plan);
                        serving.sweep_done_lanes(live, &mut error);
                        if let Some(error) = error {
                            return Err(error);
                        }
                        Ok(plan)
                    };
                    let first = boundary(&mut serving, &mut live, 0, 0)?;
                    assert!(Arc::ptr_eq(&first, &projection), "reuse the pre-loss plan");
                    // Batch runs a step only with a nonempty live set. Base
                    // rank 0 is empty here; the peers still wait at the
                    // queued-stage key and answer the live timeout.
                    if !live.is_empty() {
                        let done = serving.decode_step_ready(&mut live, 2)?;
                        for lane in done {
                            if let Some(held) = serving.finish_done_lane(lane, &mut None) {
                                live.push(held);
                            }
                        }
                    }
                    assert!(serving.spec_queue.round.is_none(), "rank {rank}: Q drained");
                    assert_eq!(
                        serving.spec_queue.test_reads.len(),
                        usize::from(rank == GONE)
                    );
                    if let Some(lane) = live.first() {
                        if rank == GONE {
                            assert_eq!(lane.out.len(), after_r, "discard Q unread");
                        } else {
                            assert!(lane.out.len() > after_r, "commit the FIFO head once");
                        }
                    }
                    admission.set_live(rank, live.len());
                    let next = boundary(&mut serving, &mut live, 1, 1)?;
                    assert_eq!(next.retire.get(&0), Some(&RetireReason::Client));
                    assert!(live.iter().all(|lane| lane.slot != 0));
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect::<Vec<_>>()
    });

    assert!(results.iter().all(Result::is_ok), "{results:#?}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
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
        table: mtp_seam_record_table(fresh.layout, &[(0, 0, row)]).into(),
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
    let mut live = vec![lane];
    let mut done = serving
        .settle_spec_round(&mut live, 1, queue)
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

/// EMBER 5 on #603: with relaxed ordering on, a lane failed with `submission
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
        pending: crate::session::PENDING_UNLANDED,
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

/// One pooled lonely C1 lane at a one-step page-funding edge.
///
/// Without a configured page table the lane's `generated` position is the
/// committed token count: `lane_committed` reads `max(steps, generated)`.
fn pooled_edge_lane(serving: &mut Serving, slot: i64, pages: usize, generated: usize) -> Live {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = slot;
    lane.budget = 4096;
    lane.pending = 0;
    lane.streaming = false;
    lane.ids = vec![1; 91].into();
    lane.generated = generated;
    lane.mtp = Some(mtp_test_sidecar());
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pooled boot")
        .lease(pages)
        .expect("the lane's owned pages");
    lane.pages = lease.pages().iter().map(|page| *page as i32).collect();
    lane.pool_lease = Some(lease);
    lane
}

fn pooled_c1_serving(pool_pages: usize) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.kv_pool = Some(PagePool::new(pool_pages));
    let mut catalog = mtp_seam_catalog();
    // The fixture predates the official K7 ladder; use the graph from c48334.
    let name = "packed-speculative1x8-drafts7-tokens8";
    let mut graphs = catalog.graphs().to_vec();
    graphs.push(crate::mtp_serve::NamedSpecGraph {
        graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
        name: name.into(),
        device_prefix: true,
        ..catalog.graphs[0].clone()
    });
    catalog.graphs = graphs.into();
    serving.mtp_catalog = Some(catalog);
    serving.spec_queue.twins_complete = true;
    serving
}

/// This serving's own free pool count: a one-rank world's plan minimum.
fn pool_free(serving: &Serving) -> Option<usize> {
    serving.kv_pool.as_ref().map(|pool| pool.free_pages())
}

/// One rank's boundary page work in production order: the ordinary growth,
/// a one-rank step plan from this rank's report, then the successor pre-fund
/// from the plan's world free count.
fn grow_and_prefund(
    serving: &mut Serving,
    live: &mut [Live],
    joining: usize,
) -> std::collections::BTreeSet<i64> {
    let exhausted = serving.grow_planned_decode_pages(live);
    let report = serving.plan_report(live, &[], 1, false, &exhausted);
    let plan = crate::launch_plan::plan_step(&[report]);
    serving.prefund_planned_c1_successor(live, joining, &plan, &exhausted);
    exhausted
}

/// c48334's recorded page-edge hole, entered from a wide boundary.
///
/// Recorded from `REPAIR-ee52b095.tgz` (fresh queued `server.log`, wave 1):
/// prompt 91 tokens, 128-token pages, max width 8, and the leader's successor
/// refusal runs from step 430 (1046 decode emissions after the admission
/// token, so committed 1047) through step 435 (`emitted` 1,1,1,1,1,2), with
/// `successor_queued=1` resuming at step 436.
///
/// Inferred, not observed in the trace: the survivor owned nine pages. The
/// page arithmetic is the only source (91 prompt + 1047 committed + 8 max
/// width fits nine 128-token pages; the successor's second step needs ten).
///
/// Constructed for this test: the wide phase is four pooled lanes (the
/// receipt was C32) and the survivor is one of them at nonzero slot 3, with
/// its page table sized to the inferred nine pages.
#[test]
fn a_lone_c1_lane_prefunds_the_recorded_page_edge_after_a_wide_boundary() {
    const RECORDED_PROMPT: usize = 91;
    const RECORDED_COMMITTED: usize = 1047;
    const WIDE_LANES: usize = 4;
    const SURVIVOR_SLOT: i64 = 3;

    let mut serving = pooled_c1_serving(64);
    assert_eq!(
        serving.mtp_catalog.as_ref().expect("catalog").max_width(),
        8,
        "recorded max width"
    );
    let wide_phase = |serving: &mut Serving| -> Vec<Live> {
        (0..WIDE_LANES as i64)
            .map(|slot| {
                if slot == SURVIVOR_SLOT {
                    pooled_edge_lane(serving, slot, 9, RECORDED_COMMITTED)
                } else {
                    // Constructed peers; only the survivor's state is recorded.
                    pooled_edge_lane(serving, slot, 2, 0)
                }
            })
            .collect()
    };

    // A wide boundary with four live lanes: one lane is not the pipeline
    // shape, so the safe pre-fund must not touch any page table. The ordinary
    // one-step growth is still what funds the wide round.
    let mut wide = wide_phase(&mut serving);
    assert_eq!(wide[SURVIVOR_SLOT as usize].slot, SURVIVOR_SLOT);
    assert_eq!(
        serving.pooled_spec_refusal(&wide[SURVIVOR_SLOT as usize]),
        Some(QueueRefusal::PooledPage)
    );
    let before: Vec<usize> = wide.iter().map(|lane| lane.pages.len()).collect();
    let exhausted = grow_and_prefund(&mut serving, &mut wide, 0);
    assert!(exhausted.is_empty());
    assert_eq!(
        wide.iter().map(|lane| lane.pages.len()).collect::<Vec<_>>(),
        before,
        "a multi-lane boundary is never pre-funded"
    );

    // The peers drain; the survivor is retained in place (not a new lane) and
    // keeps its nonzero slot at the recorded position and inferred pages.
    wide.retain(|lane| lane.slot == SURVIVOR_SLOT);
    let mut live = wide;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].ids.len(), RECORDED_PROMPT);
    assert_eq!(live[0].slot, SURVIVOR_SLOT);
    assert_eq!(
        serving.lane_pages_needed_for(&live[0], 1),
        9,
        "the recorded step fits the nine owned pages"
    );
    assert_eq!(
        serving.lane_pages_needed_for(&live[0], 2),
        10,
        "the successor needs a tenth page"
    );
    assert_eq!(
        serving.pooled_spec_refusal(&live[0]),
        Some(QueueRefusal::PooledPage)
    );

    // Without recovery the ordinary growth funds only this step. The recorded
    // emissions then take six boundaries to cross the page; each one refuses
    // the successor even though the pool has a free page.
    for (round, emitted) in [1usize, 1, 1, 1, 1, 2].into_iter().enumerate() {
        let exhausted = serving.grow_planned_decode_pages(&mut live);
        assert!(exhausted.is_empty(), "round {round}");
        assert_eq!(
            serving.pooled_spec_refusal(&live[0]),
            Some(QueueRefusal::PooledPage),
            "round {round} refused before {emitted} more committed token(s)"
        );
        live[0].generated += emitted;
    }
    serving.grow_planned_decode_pages(&mut live);
    assert_eq!(
        serving.pooled_spec_refusal(&live[0]),
        None,
        "the recorded hole closes only once the current step crosses the page"
    );

    // The safe-boundary pre-fund opens the same recorded state at the first
    // boundary, from a page the pool already had free.
    let mut wide = wide_phase(&mut serving);
    let exhausted = grow_and_prefund(&mut serving, &mut wide, 0);
    assert!(exhausted.is_empty());
    wide.retain(|lane| lane.slot == SURVIVOR_SLOT);
    let mut live = wide;
    assert_eq!(live[0].pages.len(), 9, "the wide boundary left it alone");
    let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();
    let exhausted = grow_and_prefund(&mut serving, &mut live, 0);
    assert!(exhausted.is_empty(), "a pre-funded lane is never exhausted");
    assert_eq!(live[0].pages.len(), 10, "the successor's page is funded");
    assert_eq!(
        serving.kv_pool.as_ref().expect("pool").free_pages(),
        free_before - 1,
        "exactly the missing page is leased"
    );
    assert_eq!(serving.pooled_spec_refusal(&live[0]), None);
}

/// The pre-fund never touches a round already queued, drained or staged on
/// the stream, nor a lane whose page table another rank's boundary is about
/// to fund.
#[test]
fn prefunding_leaves_a_queued_drained_or_staged_successor_alone() {
    let mut serving = pooled_c1_serving(64);
    let (side_lane, _device, plan) = lane();
    let cases = ["queued", "drained", "staged", "inflight"];
    for case in cases {
        let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
        match case {
            "queued" => serving.spec_queue.round = Some(round_of(&side_lane, &plan, 1, true)),
            "drained" => serving.spec_queue.drained = true,
            "staged" => serving.spec_staged = Some(round_of(&side_lane, &plan, 0, false)),
            "inflight" => serving.spec_inflight = true,
            _ => unreachable!(),
        }
        let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();
        grow_and_prefund(&mut serving, &mut live, 0);
        assert_eq!(live[0].pages.len(), 9, "{case}: page table unchanged");
        assert_eq!(
            serving.kv_pool.as_ref().expect("pool").free_pages(),
            free_before,
            "{case}: no page was leased"
        );
        serving.spec_queue.round = None;
        serving.spec_queue.drained = false;
        serving.spec_staged = None;
        serving.spec_inflight = false;
    }
}

/// A serial-only boot, a joining boundary, a short pool or an ineligible lane
/// keeps the serial page boundary: no eviction, no exhausted lane, no lease.
#[test]
fn prefunding_skips_serial_only_or_unfundable_boundaries() {
    let mut serving = pooled_c1_serving(64);
    for twins in [false, true] {
        serving.spec_queue.twins_complete = twins;
        let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();
        let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
        let after_lane = serving.kv_pool.as_ref().expect("pool").free_pages();
        assert_eq!(after_lane, free_before - 9);
        let free = pool_free(&serving);
        serving.prefund_lone_c1_successor(&mut live, 0, &Default::default(), free);
        assert_eq!(
            live[0].pages.len(),
            if twins { 10 } else { 9 },
            "twins_complete={twins}"
        );
        assert_eq!(
            serving.kv_pool.as_ref().expect("pool").free_pages(),
            after_lane - usize::from(twins),
            "only the useful shape leases a page"
        );
    }

    serving.spec_queue.twins_complete = true;

    // A forced-width-one sidecar never enters the pipeline.
    let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
    live[0].mtp.as_mut().expect("a sidecar").force_width_one = true;
    let free = pool_free(&serving);
    serving.prefund_lone_c1_successor(&mut live, 0, &Default::default(), free);
    assert_eq!(live[0].pages.len(), 9, "width-one pinned lane");
    drop(live);

    // A join closes the queue at this boundary: an adopted joiner, or the
    // world's join fact with no lane in the joining vector.
    for flag in ["joining", "world"] {
        let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
        let joining = match flag {
            "joining" => 1,
            "world" => {
                serving.world_join_pending = true;
                0
            }
            _ => unreachable!(),
        };
        let free = pool_free(&serving);
        serving.prefund_lone_c1_successor(&mut live, joining, &Default::default(), free);
        assert_eq!(live[0].pages.len(), 9, "{flag}: join keeps the page");
        serving.world_join_pending = false;
        drop(live);
    }

    // This rank's pre-boundary join sample is not the world's fact: on its
    // own it neither blocks nor grants the page (#998 cause (a)).
    serving.admission_join_active = true;
    let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
    let free = pool_free(&serving);
    serving.prefund_lone_c1_successor(&mut live, 0, &Default::default(), free);
    assert_eq!(
        live[0].pages.len(),
        10,
        "a local sample alone is not a join"
    );
    serving.admission_join_active = false;
    drop(live);

    // The world free count, not this rank's: a peer short of the page keeps
    // this rank's table too (#998 cause (b)).
    let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
    serving.prefund_lone_c1_successor(&mut live, 0, &Default::default(), Some(0));
    assert_eq!(live[0].pages.len(), 9, "a short peer keeps the page");
    serving.prefund_lone_c1_successor(&mut live, 0, &Default::default(), None);
    assert_eq!(
        live[0].pages.len(),
        9,
        "a peer without a pool keeps the page"
    );
    drop(live);

    // Free physical pages do not extend the package's page-table row.
    serving.page_table_reach = 9;
    let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
    assert!(grow_and_prefund(&mut serving, &mut live, 0).is_empty());
    assert_eq!(live[0].pages.len(), 9);

    // A pool with no free page is not raided and the lane is not retired.
    let mut short = pooled_c1_serving(9);
    let mut live = vec![pooled_edge_lane(&mut short, 5, 9, 1047)];
    let exhausted = grow_and_prefund(&mut short, &mut live, 0);
    assert!(exhausted.is_empty(), "a short pool never retires the lane");
    assert_eq!(live[0].pages.len(), 9, "no eviction for the successor page");
}

/// #998 cause (b): #1031's successor pre-fund read this rank's free page
/// count, so on a world where one rank's pool was short only the ranks with a
/// spare page grew the lone lane's table. Those ranks then voted the pipelined
/// round and the short rank refused it with `PooledPage`: a pipelining split,
/// and page rows that differ in the dense inputs the vote compares.
///
/// Four ranks run the boundary in production order (ordinary growth, the
/// real plan board, the pre-fund from the plan's world free count). With
/// rank 2 short every rank keeps nine pages and refuses `PooledPage`; with a
/// page everywhere every rank funds the tenth and refuses nothing.
#[test]
fn four_ranks_prefund_the_successor_page_together_or_not_at_all() {
    const RANKS: usize = 4;
    let run = |short_rank: Option<usize>| {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            (0..RANKS as i32).collect(),
            std::time::Duration::from_secs(10),
        )
        .expect("a four-rank world");
        let rows: Vec<(usize, Option<QueueRefusal>, Option<usize>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..RANKS)
                .map(|rank| {
                    let world = std::sync::Arc::clone(&world);
                    scope.spawn(move || {
                        // Nine pages fit the lane exactly: the short rank
                        // has none spare after the ordinary growth.
                        let pages = if short_rank == Some(rank) { 9 } else { 64 };
                        let mut serving = pooled_c1_serving(pages);
                        serving.world = true;
                        serving.rank = rank;
                        serving.generation = 3;
                        serving.test_world = Some(world);
                        let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
                        let exhausted = serving.grow_planned_decode_pages(&mut live);
                        let plan = serving
                            .submit_step_plan(&live, &[], 1, false, &exhausted)
                            .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                        serving.prefund_planned_c1_successor(&mut live, 0, &plan, &exhausted);
                        (
                            live[0].pages.len(),
                            serving.pooled_spec_refusal(&live[0]),
                            plan.free_pages,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
        assert_eq!(world.abort_reason(), None);
        rows
    };

    let short = run(Some(2));
    for (rank, row) in short.iter().enumerate() {
        assert_eq!(
            *row,
            (9, Some(QueueRefusal::PooledPage), Some(0)),
            "rank {rank}: a short peer keeps every rank's table"
        );
    }
    let funded = run(None);
    for (rank, row) in funded.iter().enumerate() {
        assert_eq!(
            *row,
            (10, None, Some(55)),
            "rank {rank}: every rank funds the successor page"
        );
    }
}

/// The successor of `running` for an edge lane, on the running graph's twin.
fn twin_rounds(
    serving: &mut Serving,
    lane: &Live,
    plan: &crate::mtp_serve::RoundPlan,
) -> (StagedSpecRound, StagedSpecRound) {
    let mut running = round_of(lane, plan, 0, false);
    running.exec = 11;
    let mut successor = round_of(lane, plan, 1, false);
    successor.exec = 11;
    serving.spec_queue.twins.insert(plan.named.name.clone(), 12);
    (running, successor)
}

/// #998 one-lane window: a lane whose round is queued crosses the recorded
/// page edge without leaving the queue.
///
/// The boundary pre-fund is off while a round is queued, so the successor
/// used to refuse `PooledPage` until the one-step growth crossed the page.
/// The window now leases the page between the successor's board and its
/// frame: the successor's row holds the running round's widest outcome and
/// its own reservation, the queued launch is legal, and the next boundary's
/// ordinary growth has nothing to add, so the queued round is not fenced.
#[test]
fn a_queued_lane_at_a_page_edge_funds_its_successor_in_the_window() {
    let mut serving = pooled_c1_serving(64);
    let (side, _device, plan) = lane();
    let mut edge = pooled_edge_lane(&mut serving, 5, 9, 1047);
    // The sidecar whose rounds `plan` prices, so the launch ceiling admits them.
    edge.mtp = side.mtp.clone();
    serving.spec_queue.round = Some(round_of(&edge, &plan, 1, true));
    grow_and_prefund(&mut serving, std::slice::from_mut(&mut edge), 0);
    assert_eq!(edge.pages.len(), 9, "no pre-fund behind a queued round");
    serving.spec_queue.round = None;
    assert_eq!(
        serving.pooled_spec_refusal(&edge),
        Some(QueueRefusal::PooledPage)
    );
    assert_eq!(
        serving.pooled_window_refusal(&edge),
        None,
        "the window can fund the edge, so the queue does not refuse it"
    );
    assert_eq!(serving.window_page_deficit(&edge), Some(1));

    let (running, short) = twin_rounds(&mut serving, &edge, &plan);
    assert_eq!(
        serving.queued_launch_refusal(&edge, &running, &short),
        Some(QueueRefusal::PooledPage),
        "a successor staged on the short row never queues"
    );
    let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();
    serving
        .fund_window_pages(&mut edge, pool_free(&serving))
        .expect("the world funds the page");
    assert_eq!(edge.pages.len(), 10, "the successor's page is leased");
    assert_eq!(
        serving.kv_pool.as_ref().expect("pool").free_pages(),
        free_before - 1
    );
    let (running, successor) = twin_rounds(&mut serving, &edge, &plan);
    assert_eq!(successor.pages_len, 10);
    assert_eq!(
        serving.queued_launch_refusal(&edge, &running, &successor),
        None
    );

    // The running round commits its widest outcome; the boundary's one-step
    // growth then finds the row already long enough, so the queued round's
    // row still matches the lane and the queued step does not fence it.
    edge.generated += 8;
    let exhausted = serving.grow_planned_decode_pages(std::slice::from_mut(&mut edge));
    assert!(exhausted.is_empty());
    assert_eq!(edge.pages.len(), 10, "the boundary grows nothing more");
    assert!(successor.page_row_fits(&edge));
}

/// The window funds nothing the world cannot pay for, and keeps the serial
/// page boundary where funding would wait on the device or pass the row.
#[test]
fn the_window_page_fails_closed_when_the_world_cannot_fund_it() {
    let mut serving = pooled_c1_serving(64);
    let (_side, _device, plan) = lane();
    for (world_free, case) in [(Some(0), "a short peer"), (None, "a peer without a pool")] {
        let mut edge = pooled_edge_lane(&mut serving, 5, 9, 1047);
        let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();
        serving
            .fund_window_pages(&mut edge, world_free)
            .expect("a short world is not a failure");
        assert_eq!(edge.pages.len(), 9, "{case}");
        assert_eq!(
            serving.kv_pool.as_ref().expect("pool").free_pages(),
            free_before,
            "{case}: nothing leased"
        );
        let (running, successor) = twin_rounds(&mut serving, &edge, &plan);
        assert_eq!(
            serving.queued_launch_refusal(&edge, &running, &successor),
            Some(QueueRefusal::PooledPage),
            "{case}: the short row stays staged for the boundary"
        );
    }

    // Strict hygiene clears a new lease behind a serving-stream fence, which
    // would wait out the round in flight.
    serving.hygiene = ember_core::KvHygiene::Strict;
    let mut edge = pooled_edge_lane(&mut serving, 5, 9, 1047);
    assert_eq!(serving.window_page_deficit(&edge), None);
    assert_eq!(
        serving.pooled_window_refusal(&edge),
        Some(QueueRefusal::PooledPage)
    );
    let free = pool_free(&serving);
    serving
        .fund_window_pages(&mut edge, free)
        .expect("no deficit to fund");
    assert_eq!(edge.pages.len(), 9, "strict hygiene keeps the serial edge");
    serving.hygiene = ember_core::KvHygiene::Off;
    drop(edge);

    // The package's page-table row is the context end, not a deficit.
    serving.page_table_reach = 9;
    let edge = pooled_edge_lane(&mut serving, 5, 9, 1047);
    assert_eq!(
        serving.pooled_window_refusal(&edge),
        Some(QueueRefusal::PooledPage)
    );
}

/// Four ranks run the successor's window board in production order (the
/// board, then the funding from its world free count): with one rank short
/// every rank keeps nine pages, and with a page everywhere every rank leases
/// the tenth. A rank that funded alone would stage a row its peers do not
/// have and the queued-launch vote would split.
#[test]
fn four_ranks_fund_the_window_page_together_or_not_at_all() {
    const RANKS: usize = 4;
    let run = |short_rank: Option<usize>| {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            (0..RANKS as i32).collect(),
            std::time::Duration::from_secs(10),
        )
        .expect("a four-rank world");
        let rows: Vec<(usize, Option<usize>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..RANKS)
                .map(|rank| {
                    let world = std::sync::Arc::clone(&world);
                    scope.spawn(move || {
                        let pages = if short_rank == Some(rank) { 9 } else { 64 };
                        let mut serving = pooled_c1_serving(pages);
                        serving.world = true;
                        serving.rank = rank;
                        serving.generation = 3;
                        serving.test_world = Some(world);
                        serving.spec_inflight = true;
                        let mut live = vec![pooled_edge_lane(&mut serving, 5, 9, 1047)];
                        let plan = serving
                            .prepare_step_plan(&live, 1, &Default::default())
                            .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                        serving
                            .fund_window_pages(&mut live[0], plan.free_pages)
                            .unwrap_or_else(|error| panic!("rank {rank}: {error:#}"));
                        (live[0].pages.len(), plan.free_pages)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
        assert_eq!(world.abort_reason(), None);
        rows
    };

    for (rank, row) in run(Some(2)).iter().enumerate() {
        assert_eq!(
            *row,
            (9, Some(0)),
            "rank {rank}: a short peer keeps every row"
        );
    }
    for (rank, row) in run(None).iter().enumerate() {
        assert_eq!(
            *row,
            (10, Some(55)),
            "rank {rank}: every rank leases the page"
        );
    }
}

/// The round line pairs `successor_queued=1` with `queue_reason=none`, and a
/// lone dense fallback reports both its zero and its reason.
#[test]
fn a_lone_dense_round_and_a_queued_c1_round_carry_their_queue_reason() {
    let mut serving = replay_serving(false, &[], false);
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    let (conn, _client) = pair();
    let mut dense = test_live(conn);
    dense.slot = 0;
    let live = vec![dense];
    serving.begin_world_round(&live, 1);
    serving.finish_world_round(true);
    let line = crate::serve::round_trace::take_last_round_line().expect("dense round traced");
    assert!(
        line.contains("successor_queued=0 queue_reason=dense_lane"),
        "{line}"
    );

    serving.begin_world_round(&live, 2);
    serving.note_c1_phases(crate::serve::round_trace::C1Phases {
        plan_us: 1,
        stage_us: 2,
        read_us: 3,
        commit_us: 4,
        successor_queued: true,
    });
    serving.note_queue_reason("none");
    serving.finish_world_round(true);
    let line = crate::serve::round_trace::take_last_round_line().expect("queued round traced");
    assert!(
        line.contains("successor_queued=1 queue_reason=none"),
        "{line}"
    );
}

/// The production lane-end seam owns the queued attempt: after the prior
/// round ends, `end_spec_pipeline` waits the launched successor out and
/// records one factual terminal before the later `discard_queued_round`
/// releases its record. The test drives the real custody methods, not the
/// ledger helper directly, so a missing lifecycle hook fails it.
#[test]
fn end_spec_pipeline_records_the_queued_attempt_it_retires() {
    let (dir, writer) = open_ledger("pipeline-end");
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    let sequence = 7;
    let slot = lane.slot;
    let generation = lane
        .mtp
        .as_ref()
        .expect("the lane carries a sidecar")
        .lane
        .generation;
    let staged = crate::serve::mtp::executor_ledger::stage(
        "spec",
        &plan,
        sequence,
        Some(9),
        Some("primary"),
        None,
        Some(1),
        crate::serve::mtp::executor_ledger::next_round(),
        slot,
        generation,
        false,
        0,
        0,
        true,
    )
    .expect("the fixture ledger is active");
    let identity = crate::serve::mtp::executor_ledger::launch_from_stage_single(
        staged,
        &plan,
        sequence,
        slot,
        generation,
        plan.lengths.first().copied().flatten().unwrap_or(1),
        false,
        0,
        0,
        true,
    )
    .expect("a queued launch identity");
    serving.spec_queue.round = Some(round_of(&lane, &plan, 1, true));
    serving
        .spec_post_sync_tail
        .read()
        .expect("one completion read");
    serving
        .spec_post_sync_tail
        .commit()
        .expect("one commit after the read");
    serving
        .end_spec_pipeline()
        .expect("the lane end waits out the queued round");
    assert!(
        serving.spec_queue.round.is_some() && serving.spec_queue.drained,
        "the queued record stays as this step's marker until the answer drops it"
    );
    serving.discard_queued_round("lane_ended");
    assert!(serving.spec_queue.round.is_none());
    writer.finish().expect("seal the fixture ledger");

    let rows = read_ledger_rows(&dir);
    let launches: Vec<_> = rows.iter().filter(|row| row["kind"] == "launch").collect();
    let outcomes: Vec<_> = rows.iter().filter(|row| row["kind"] == "outcome").collect();
    let terminals: Vec<_> = rows
        .iter()
        .filter(|row| row["kind"] == "terminal")
        .collect();
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0]["data"]["queued"], true);
    assert_eq!(outcomes.len(), 0, "the queued round was never read");
    assert_eq!(terminals.len(), 1, "the lane-end seam records one terminal");
    assert_eq!(terminals[0]["data"]["attempt"], identity.attempt);
    assert_eq!(terminals[0]["data"]["reason"], "pipeline_end");
    assert_eq!(terminals[0]["data"]["disposition"], "retired");
    assert_eq!(terminals[0]["data"]["queued"], true);
    std::fs::remove_dir_all(dir).expect("ledger fixture cleanup");
}

/// The staged-only negative: a successor whose launch never produced a launch
/// row is fenced, not terminal. Calling the same discard seam must not invent
/// an observed attempt or a retirement.
#[test]
fn discarding_an_unlaunched_staged_successor_records_only_a_fence() {
    let (dir, writer) = open_ledger("staged-only");
    let mut serving = replay_serving(false, &[], false);
    let (lane, _device, plan) = lane();
    let sequence = 9;
    let generation = lane
        .mtp
        .as_ref()
        .expect("the lane carries a sidecar")
        .lane
        .generation;
    let staged = crate::serve::mtp::executor_ledger::stage(
        "spec",
        &plan,
        sequence,
        Some(11),
        Some("primary"),
        None,
        Some(1),
        crate::serve::mtp::executor_ledger::next_round(),
        lane.slot,
        generation,
        false,
        0,
        0,
        true,
    )
    .expect("the fixture ledger is active");
    let mut queued = round_of(&lane, &plan, 1, false);
    queued.sequence = sequence;
    serving.spec_queue.round = Some(queued);
    serving.discard_queued_round("lane_ended");
    assert!(serving.spec_queue.round.is_none());
    // The other staged-only custody path: an armed successor in `spec_staged`
    // never produced a launch row and is abandoned by the same lane end.
    let armed = crate::serve::mtp::executor_ledger::stage(
        "spec",
        &plan,
        sequence + 1,
        Some(12),
        Some("primary"),
        None,
        Some(1),
        crate::serve::mtp::executor_ledger::next_round(),
        lane.slot,
        generation,
        false,
        0,
        0,
        true,
    )
    .expect("the fixture ledger is active");
    let mut staged_round = round_of(&lane, &plan, 2, false);
    staged_round.sequence = sequence + 1;
    serving.spec_staged = Some(staged_round);
    serving.abandon_prepared_successor();
    writer.finish().expect("seal the fixture ledger");

    let rows = read_ledger_rows(&dir);
    let fences: Vec<_> = rows.iter().filter(|row| row["kind"] == "fence").collect();
    let terminals: Vec<_> = rows
        .iter()
        .filter(|row| row["kind"] == "terminal")
        .collect();
    assert_eq!(rows.iter().filter(|row| row["kind"] == "launch").count(), 0);
    assert_eq!(terminals.len(), 0, "nothing launched, so nothing retired");
    assert_eq!(fences.len(), 2, "both staged frames are fenced");
    assert_eq!(fences[0]["data"]["stage"], staged.stage);
    assert_eq!(fences[0]["data"]["reason"], "queued_discarded");
    assert_eq!(fences[1]["data"]["stage"], armed.stage);
    assert_eq!(fences[1]["data"]["reason"], "prepared_unused");
    std::fs::remove_dir_all(dir).expect("ledger fixture cleanup");
}

/// Build an ABI-6 split C1 catalog (`packed-proposal1x8-drafts7` +
/// `packed-verify1x8-drafts7-tokens{2,3,4,6,8}` + fused anchor) with calibrated
/// Export-6 (`package-p1387s60`) verify timings on `serving`.
fn split_c1_catalog_and_graphs() -> (
    crate::mtp_serve::SpeculativeCatalog,
    crate::mtp_serve::NamedSpecGraph,
    Vec<crate::mtp_serve::NamedSpecGraph>,
) {
    let make_abi6 = |name: &str, device_prefix: bool| {
        let mut inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
            .iter()
            .filter(|required| {
                matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29)
                    || (required.source == 14 && required.buffer == "page_tables")
            })
            .map(|required| ember_core::ContractInput {
                name: required.buffer.to_string(),
                source: required.source,
                indexing: required.indexing,
                value_offset: 0,
                padding: required.padding,
                tensor: None,
            })
            .collect();
        if device_prefix {
            inputs.push(ember_core::ContractInput {
                name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
                source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        } else {
            inputs.push(ember_core::ContractInput {
                name: "query_lengths".to_string(),
                source: 5,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        }
        ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(1),
            inputs,
        }
    };
    let model = ember_core::ModelContract {
        version: 4,
        vocabulary: 129_280,
        vision: Default::default(),
        cache: ember_core::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: Default::default(),
        audio: None,
        graphs: vec![
            make_abi6("speculative1x1", false),
            make_abi6("packed-speculative1x8-drafts7-tokens8", true),
            make_abi6("packed-proposal1x8-drafts7", true),
            make_abi6("packed-verify1x8-drafts7-tokens2", true),
            make_abi6("packed-verify1x8-drafts7-tokens3", true),
            make_abi6("packed-verify1x8-drafts7-tokens4", true),
            make_abi6("packed-verify1x8-drafts7-tokens6", true),
            make_abi6("packed-verify1x8-drafts7-tokens8", true),
        ],
    };
    let crate::mtp_serve::PackageEligibility::Eligible(cat) =
        crate::mtp_serve::SpeculativeCatalog::classify(&model)
    else {
        panic!("split C1 model must classify as eligible");
    };
    let proposal = cat.split_proposals()[0].clone();
    let verifiers = cat.split_verifiers().to_vec();
    (cat, proposal, verifiers)
}

fn split_proposal_staged(
    lane: &Live,
    proposal: &crate::mtp_serve::NamedSpecGraph,
    verifiers: &[crate::mtp_serve::NamedSpecGraph],
    frame: usize,
    sequence: i64,
    exec: u64,
    queued: bool,
) -> StagedSpecRound {
    let plan = crate::mtp_serve::RoundPlan {
        named: proposal.clone(),
        lengths: vec![Some(8)],
        submitted: vec![0],
        total_rows: 8,
        width_reason: Some(crate::mtp_width::WidthReason::Score),
        probe: false,
        ledger_decision: None,
    };
    let mut round = round_of(lane, &plan, frame, queued);
    round.sequence = sequence;
    round.exec = exec;
    round.split = Some(crate::serve::lanes::StagedSplitRound {
        proposal: proposal.clone(),
        verifiers: verifiers.to_vec(),
        round_started_at: std::time::Instant::now(),
        draft_us: 0,
        mid_us: 0,
        reason: crate::mtp_serve::split_depth::SplitVerifyReason::Dinkelbach,
        verify_launched: false,
        confidence: None,
    });
    round
}

fn configure_split_c1_serving(
    serving: &mut Serving,
    cat: &crate::mtp_serve::SpeculativeCatalog,
    proposal: &crate::mtp_serve::NamedSpecGraph,
    verifiers: &[crate::mtp_serve::NamedSpecGraph],
) {
    serving.mtp_catalog = Some(cat.clone());
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        max_verification_tokens: 0,
        adaptive: true,
        alpha: 1.0,
    };
    serving.mtp_split_enabled = true;
    serving.mtp_confidence = true;
    serving.spec_queue.twins_complete = true;
    serving.spec_next_step = Some(1);
    serving.generation = 1;
    // Register distinct fake executables for proposal and each verifier so
    // `ensure_built` and `exec_behind` match a real pre-instantiated boot.
    serving.built.insert(proposal.name.clone(), 100);
    for (idx, v) in verifiers.iter().enumerate() {
        serving.built.insert(v.name.clone(), 200 + idx as u64);
    }
    // Seed calibrated p1387s60 C1 verify timings with enough weight that a
    // single 0-us CPU test round cannot distort `P=2` relative to `P=3..8`.
    for &(packed, verify_us) in &[
        (2usize, 4_731u64),
        (3, 5_110),
        (4, 5_512),
        (6, 6_304),
        (8, 7_254),
    ] {
        for _ in 0..32 {
            serving
                .mtp_split_depth
                .observe_round(1, packed, 525, 4, verify_us, true, 4, &[]);
        }
    }
}

/// Regression for david/ember#998 (c91987): pipelined split C1 queues
/// `packed-proposal(t+1)` behind `packed-verify(t)` on `self.stream`, selects
/// narrow `P=2` on low draft confidence and wide `P=8` on high draft
/// confidence at each round's midpoint, and drains any queued split proposal
/// cleanly unread when round `t` ends on EOS.
#[test]
fn pipelined_split_c1_queues_proposal_behind_verify_and_selects_depth_by_confidence() {
    let (cat, proposal, verifiers) = split_c1_catalog_and_graphs();
    let world = crate::rank_group::RankWorld::new(vec![0]).unwrap();
    let launches = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let hooks = crate::serve::sim4::Hooks {
        world: std::sync::Arc::clone(&world),
        rank: 0,
        ordinal: 0,
        launches: std::sync::Arc::clone(&launches),
        prefill_delay: std::time::Duration::ZERO,
        decode_delay: std::sync::Arc::new(|_| std::time::Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };

    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(std::sync::Arc::clone(&world));
    configure_split_c1_serving(&mut serving, &cat, &proposal, &verifiers);
    serving.eos = vec![99];

    let (mut lane, mut device, _) = lane();
    lane.budget = 64;
    lane.mtp.as_mut().unwrap().limits.eos_ids = vec![99];
    let p2_plan = crate::mtp_serve::RoundPlan {
        named: verifiers
            .iter()
            .find(|v| v.graph.packed == 2)
            .unwrap()
            .clone(),
        lengths: vec![Some(8)],
        submitted: vec![0],
        total_rows: 8,
        width_reason: Some(crate::mtp_width::WidthReason::Score),
        probe: false,
        ledger_decision: None,
    };
    let p8_plan = crate::mtp_serve::RoundPlan {
        named: verifiers
            .iter()
            .find(|v| v.graph.packed == 8)
            .unwrap()
            .clone(),
        lengths: vec![Some(8)],
        submitted: vec![0],
        total_rows: 8,
        width_reason: Some(crate::mtp_width::WidthReason::Score),
        probe: false,
        ledger_decision: None,
    };

    crate::serve::sim4::with_hooks(hooks, || {
        // Round 1: low draft confidence -> selects narrow P=2 (`tokens2`),
        // queues Round 2's `packed-proposal1x8-drafts7` behind Round 1's verify.
        serving
            .spec_queue
            .test_split_confidences
            .push_back(vec![0.05; 7]);
        let r1_staged = split_proposal_staged(&lane, &proposal, &verifiers, 0, 10, 100, false);
        serving
            .launch_staged_spec_round(r1_staged, &lane)
            .expect("round 1 split launch");
        assert_eq!(
            serving
                .spec_inflight_round
                .as_ref()
                .map(|r| r.graph.as_str()),
            Some("packed-verify1x8-drafts7-tokens2"),
            "low confidence must select narrow P=2 verifier"
        );
        let r1_read = device_read(&lane, &mut device, &p2_plan, 0, &[5], 1, 6);
        serving.spec_queue.test_reads.push_back(r1_read);
        let r2_successor = split_proposal_staged(&lane, &proposal, &verifiers, 1, 11, 100, false);
        serving.spec_queue.test_successor = Some(r2_successor);
        let mut live = vec![lane];
        let done = serving
            .finish_spec_round(&mut live, Some(&cat), 1, false)
            .expect("round 1 settle");
        assert!(
            done.is_empty(),
            "round 1 ended unexpectedly: done={:?} failure={:?} stopped={:?} gone={:?}",
            done.first().map(|l| l.done),
            done.first().and_then(|l| l.failure.as_ref()),
            done.first().map(|l| l.stopped),
            done.first().map(|l| l.gone)
        );
        assert_eq!(
            serving.spec_queue.launches, 1,
            "round 2 packed-proposal must queue behind round 1 packed-verify"
        );
        let queued_r2 = serving
            .spec_queue
            .round
            .as_ref()
            .expect("round 2 split proposal queued");
        assert_eq!(queued_r2.graph, "packed-proposal1x8-drafts7");
        assert!(
            queued_r2.split.as_ref().is_some_and(|s| !s.verify_launched),
            "queued round 2 is phase 1 only until midpoint runs"
        );

        // Round 2: enters `decode_queued_step`, reads high confidence ->
        // selects wide P=8 (`tokens8`), queues Round 3's `packed-proposal`,
        // then settles Round 2 on EOS (`99`) and drains Round 3 unread.
        serving
            .spec_queue
            .test_split_confidences
            .push_back(vec![0.96; 7]);
        let r2_read = device_read(
            &live[0],
            &mut device,
            &p8_plan,
            1,
            &[11, 12, 13, 14, 15, 16, 17],
            3,
            99,
        );
        serving.spec_queue.test_reads.push_back(r2_read);
        let r3_successor =
            split_proposal_staged(&live[0], &proposal, &verifiers, 0, 12, 100, false);
        serving.spec_queue.test_successor = Some(r3_successor);
        let done = serving
            .decode_queued_step(&mut live, 2)
            .expect("round 2 queued split step");
        assert!(live.is_empty(), "EOS ends the lane on round 2");
        assert_eq!(done.len(), 1);
        assert!(done[0].done);
        assert_eq!(
            serving.spec_queue.launches, 2,
            "round 3 packed-proposal queued behind round 2 packed-verify before EOS settled"
        );
        assert!(
            serving.spec_queue.drained,
            "EOS must drain round 3's queued split proposal unread"
        );
        serving.discard_queued_round("boundary_mismatch");
        assert!(serving.spec_queue.round.is_none());
        assert!(
            serving.spec_queue.test_split_confidences.is_empty(),
            "both scripted phase-1 confidence rows must be consumed by the midpoint"
        );
    });

    let launched_graphs: Vec<String> = launches
        .lock()
        .unwrap()
        .iter()
        .map(|(_, _, g)| g.clone())
        .collect();
    assert_eq!(
        launched_graphs,
        vec![
            "packed-proposal1x8-drafts7",
            "packed-verify1x8-drafts7-tokens2",
            "packed-proposal1x8-drafts7",
            "packed-verify1x8-drafts7-tokens8",
            "packed-proposal1x8-drafts7",
        ],
        "expected interleaved proposal/verify sequence ending cleanly without round 3 verify"
    );
}

/// Multi-rank lockstep safety for pipelined split C1: if rank 0's client
/// disconnects (`lane.gone = true`) while a split `packed-proposal` is queued
/// on all four ranks, `complete_queued_split_step` vetoes phase 2 across all
/// ranks via `agree_split_verify_or_discard` without deadlock or abort.
#[test]
fn pipelined_split_c1_lockstep_discards_queued_proposal_when_one_rank_lane_is_gone() {
    let (cat, proposal, verifiers) = split_c1_catalog_and_graphs();
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();

    let outcomes: Vec<(usize, usize, usize, bool, bool)> = std::thread::scope(|scope| {
        (0..4)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                let cat = cat.clone();
                let proposal = proposal.clone();
                let verifiers = verifiers.clone();
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.rank = rank;
                    serving.world = true;
                    serving.test_world = Some(world);
                    configure_split_c1_serving(&mut serving, &cat, &proposal, &verifiers);

                    let (mut lane, _, _) = lane();
                    if rank == 0 {
                        gone_client(&mut lane);
                        lane.gone = true;
                    }
                    let queued =
                        split_proposal_staged(&lane, &proposal, &verifiers, 1, 11, 100, true);
                    serving.spec_queue.round = Some(queued);
                    serving
                        .spec_queue
                        .test_split_confidences
                        .push_back(vec![0.95; 7]);

                    let mut live = vec![lane];
                    let done = serving
                        .decode_queued_step(&mut live, 2)
                        .expect("lockstep split discard must not error or deadlock");
                    (
                        rank,
                        live.len(),
                        done.len(),
                        serving.spec_queue.round.is_some(),
                        serving.spec_inflight,
                    )
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    });

    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    for (rank, live_len, done_len, has_queued, inflight) in outcomes {
        assert!(!has_queued, "rank {rank} must discard the queued proposal");
        assert!(!inflight, "rank {rank} must not launch phase 2 verify");
        if rank == 0 {
            assert_eq!((live_len, done_len), (0, 1), "rank 0 retires its gone lane");
        } else {
            assert_eq!(
                (live_len, done_len),
                (1, 0),
                "follower rank {rank} retains its lane for the next boundary plan"
            );
        }
    }
}

/// Regression for david/ember#998 (`c91987` `1b-At`'s 1,920 `survival depth 0
/// is -1` lines): `settle_spec_round` must read `completion_speculative_survival`
/// at physical `lane.slot`, not hardcoded row 0.
#[test]
fn settle_spec_round_reads_survival_from_lanes_physical_slot_not_row_zero() {
    let mut serving = replay_serving(false, &[], false);
    let (mut lane, mut device, plan) = mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    lane.slot = 2;
    let limits = lane.mtp.as_ref().unwrap().limits.clone();
    let row = device.round(&plan.named.graph, &limits, &[5, 6, 7], 1, 8);
    let layout = ember_core::completion::RecordLayout::from_shape(&LAYOUT).expect("a layout");
    let mut read = SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(0, 2, row.clone())]).into(),
        pending: row.sampled,
        confidence: None,
        // Slot 0 and 1 are unoccupied (`-1.0` sentinel); slot 2 holds valid GPU survival.
        survival: Some(crate::session::FeedbackMatrix::from_rows(&[
            &[-1.0, -1.0, -1.0],
            &[-1.0, -1.0, -1.0],
            &[0.90, 0.80, 0.70],
        ])),
        read_us: 0,
    };
    let mut running = round_of(&lane, &plan, 0, false);
    running.slots = vec![2];
    in_flight(&mut serving, running);
    let baseline_depth1 = lane.mtp.as_ref().unwrap().survival.mean_at(1);
    serving.spec_queue.test_reads.push_back(read);
    let mut live = vec![lane];
    let done = serving
        .settle_spec_round(&mut live, 1, false)
        .expect("settle slot 2");
    assert!(done.is_empty());
    let learned_depth1 = live[0].mtp.as_ref().unwrap().survival.mean_at(1);

    // Compare against a control run with no survival matrix (pure binary fallback:
    // depth 1 rejected -> observes 0.0 instead of slot 2's 0.80).
    let mut ctrl_serving = replay_serving(false, &[], false);
    let (mut ctrl_lane, mut ctrl_device, ctrl_plan) =
        mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    ctrl_lane.slot = 2;
    let ctrl_row = ctrl_device.round(&ctrl_plan.named.graph, &limits, &[5, 6, 7], 1, 8);
    read = SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(0, 2, ctrl_row.clone())]).into(),
        pending: ctrl_row.sampled,
        confidence: None,
        survival: None,
        read_us: 0,
    };
    let mut ctrl_running = round_of(&ctrl_lane, &ctrl_plan, 0, false);
    ctrl_running.slots = vec![2];
    in_flight(&mut ctrl_serving, ctrl_running);
    ctrl_serving.spec_queue.test_reads.push_back(read);
    let mut ctrl_live = vec![ctrl_lane];
    ctrl_serving
        .settle_spec_round(&mut ctrl_live, 1, false)
        .expect("control settle");
    let binary_depth1 = ctrl_live[0].mtp.as_ref().unwrap().survival.mean_at(1);

    assert!(
        learned_depth1 > binary_depth1 + 0.01,
        "slot 2 must learn continuous survival 0.80 ({learned_depth1:.4}) rather than rejecting \
         slot 0's -1.0 sentinel and falling back to binary 0.0 ({binary_depth1:.4}, baseline {baseline_depth1:.4})"
    );
}

/// Regression for david/ember#998 (`c91987`'s remaining EOS-bonus `survival
/// invalid` lines): when the rejected/bonus target token is EOS, published
/// `round_tokens == accepted` while `device_emitted == accepted + 1`. The host
/// must use `device_emitted > accepted` so `rejected == true` matches the GPU's
/// full `0..offered` survival extent.
#[test]
fn settle_spec_round_treats_eos_bonus_token_as_rejected_for_survival_extent() {
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let (mut lane, mut device, plan) = mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    lane.slot = 0;
    lane.mtp.as_mut().unwrap().limits.eos_ids = vec![99];
    let limits = lane.mtp.as_ref().unwrap().limits.clone();
    // 3 drafts offered, 1 accepted, and the rejected correction/bonus token is EOS (99):
    // `device_emitted == 2 > accepted == 1`, while published `round_tokens == 1`.
    // GPU populates survival across all 3 offered depths.
    let row = device.round(&plan.named.graph, &limits, &[5, 6, 7], 1, 99);
    let layout = ember_core::completion::RecordLayout::from_shape(&LAYOUT).expect("a layout");
    let read = SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(0, 0, row.clone())]).into(),
        pending: row.sampled,
        confidence: None,
        survival: Some(crate::session::FeedbackMatrix::from_rows(&[&[
            0.90, 0.82, 0.74,
        ]])),
        read_us: 0,
    };
    in_flight(&mut serving, round_of(&lane, &plan, 0, false));
    serving.spec_queue.test_reads.push_back(read);
    let mut live = vec![lane];
    let done = serving
        .settle_spec_round(&mut live, 1, false)
        .expect("EOS bonus settle");
    assert_eq!(done.len(), 1);
    assert!(done[0].done, "EOS bonus terminates the lane");
    let learned_depth1 = done[0].mtp.as_ref().unwrap().survival.mean_at(1);

    // Control without survival matrix (binary fallback observes 0.0 at depth 1).
    let mut ctrl_serving = replay_serving(false, &[], false);
    ctrl_serving.eos = vec![99];
    let (mut ctrl_lane, mut ctrl_device, ctrl_plan) =
        mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    ctrl_lane.slot = 0;
    ctrl_lane.mtp.as_mut().unwrap().limits.eos_ids = vec![99];
    let ctrl_row = ctrl_device.round(&ctrl_plan.named.graph, &limits, &[5, 6, 7], 1, 99);
    let ctrl_read = SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(0, 0, ctrl_row.clone())]).into(),
        pending: ctrl_row.sampled,
        confidence: None,
        survival: None,
        read_us: 0,
    };
    in_flight(
        &mut ctrl_serving,
        round_of(&ctrl_lane, &ctrl_plan, 0, false),
    );
    ctrl_serving.spec_queue.test_reads.push_back(ctrl_read);
    let mut ctrl_live = vec![ctrl_lane];
    let ctrl_done = ctrl_serving
        .settle_spec_round(&mut ctrl_live, 1, false)
        .expect("EOS bonus control settle");
    let binary_depth1 = ctrl_done[0].mtp.as_ref().unwrap().survival.mean_at(1);

    assert!(
        learned_depth1 > binary_depth1 + 0.01,
        "EOS bonus must keep rejected=true (extent=offered=3) and validate depth 1 survival 0.82 \
         ({learned_depth1:.4}) instead of rejecting depth 1 past accepted=1 ({binary_depth1:.4})"
    );
}
