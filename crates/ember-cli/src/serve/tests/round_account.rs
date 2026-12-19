//! ROUND ACCOUNT (#998 "name the rest"): one multi-lane round's step record
//! partitions the host wall between two completion returns into named spans.
//!
//! Four real ranks over one [`crate::rank_group::RankWorld`] run legacy exact
//! rounds on the CPU replay (`replay_exact_round`: the real step-plan board,
//! stage agreement, cohort vote and launch gate) at 4, 8, 16 and 32 lanes.
//! Every record's `acct_*_us` fields sum to its `acct_wall_us` and each
//! boundary closes exactly one cycle. Scripted clock samples on the last
//! round distinguish local agreement work from time awaiting a late peer.
//! `--nocapture` prints rank 0's steady medians from the unmodified clocks.
use super::gate_degrade::{catalog_of, matrix_lane, rank_hooks, world_serving, LaunchLog};
use super::*;
use crate::serve::round_account::{RoundClock, SPANS};
use crate::serve::sim4::with_hooks;
use crate::serve::RoundSpan;
use std::collections::BTreeSet;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

const RANKS: usize = 4;
const ROUNDS: i64 = 8;
const BOARD_TIMEOUT: Duration = Duration::from_secs(10);
/// Hold this rank back only after every peer has submitted its stage intent.
const DELAYED_RANK: usize = 2;
const DELAYED: i64 = ROUNDS;
const DELAY: Duration = Duration::from_millis(50);

fn clock(serving: &Serving) -> &RoundClock {
    &serving.step_log.as_ref().expect("the step timeline").clock
}

fn run_rank(
    world: Arc<crate::rank_group::RankWorld>,
    rank: usize,
    lanes: usize,
    ready: &Barrier,
    stage_start: Instant,
) -> Vec<serde_json::Value> {
    let path = std::env::temp_dir().join(format!(
        "ember-round-account-{}-{lanes}-{rank}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let log: LaunchLog = Arc::new(Mutex::new(Vec::new()));
    with_hooks(rank_hooks(&world, rank, &log), || {
        let catalog = catalog_of(&[
            format!("speculative{lanes}x1"),
            "packed-speculative1x8-drafts7-tokens8".to_string(),
            format!("packed-speculative{lanes}x8-drafts7-tokens{}", lanes * 8),
        ]);
        let mut serving = world_serving(rank, catalog, lanes * 8, &world);
        // No dense decode graph: the carried exact round is the only
        // executable decision. The planner carries it as a legacy round at 4
        // lanes and as one full-wave cohort group from 8; the replay runs
        // either as one exact round (`replay_exact_round`).
        serving.contracts.model.graphs.clear();
        serving.dense_decode = false;
        serving.mtp_costs.wide_cohort = true;
        serving.step_log = Some(crate::profile::StepLog::open(&path, rank).expect("step timeline"));
        let mut lives: Vec<Live> = (0..lanes).map(|slot| matrix_lane(slot, true)).collect();
        // The first plan's liveness window starts after every rank built its lanes.
        ready.wait();
        for step in 1..=ROUNDS {
            // The batch loop's boundary spans around the two calls it makes.
            serving.acct(RoundSpan::Plan);
            serving
                .submit_step_plan(&lives, &[], step as u64, false, &BTreeSet::new())
                .expect("the boundary plan decides");
            serving.acct(RoundSpan::Ready);
            if step == DELAYED {
                // One tick of agreement work encloses the board wait. The
                // board's arrival clock stays still until only rank 2 is missing.
                clock(&serving).set_test_tick(DELAY);
                world.set_stage_test_time(stage_start);
            }
            if rank == DELAYED_RANK && step == DELAYED {
                world.wait_for_stage_peers(rank);
                world.set_stage_test_time(stage_start + DELAY);
            }
            let cuts = clock(&serving).cuts();
            let done = serving
                .decode_step_ready(&mut lives, step)
                .expect("the round runs");
            assert_eq!(clock(&serving).cuts(), cuts + 1, "rank {rank} step {step}");
            assert!(done.is_empty(), "rank {rank} step {step}: a lane ended");
        }
    });
    let text = std::fs::read_to_string(&path).expect("timeline read");
    let _ = std::fs::remove_file(&path);
    text.lines()
        .map(|line| serde_json::from_str(line).expect("a JSON line"))
        .collect()
}

fn field(record: &serde_json::Value, key: &str) -> u64 {
    record[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{key} missing: {record}"))
}

fn check_lanes(lanes: usize) {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], BOARD_TIMEOUT)
        .expect("a four-rank world");
    let ready = Barrier::new(RANKS);
    let stage_start = Instant::now();
    let runs: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                let ready = &ready;
                scope.spawn(move || run_rank(world, rank, lanes, ready, stage_start))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank"))
            .collect()
    });
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    for (rank, run) in runs.iter().enumerate() {
        let at = format!("{lanes} lanes, rank {rank}");
        assert_eq!(run.len(), ROUNDS as usize, "{at}: one record per round");
        for (index, record) in run.iter().enumerate() {
            assert_eq!(field(record, "lanes"), lanes as u64, "{at}: {record}");
            let spans: Vec<u64> = RoundSpan::ALL
                .iter()
                .map(|span| field(record, span.key()))
                .collect();
            assert_eq!(spans.len(), SPANS);
            assert_eq!(
                spans.iter().sum::<u64>(),
                field(record, "acct_wall_us"),
                "{at} round {}: the spans do not sum to the wall: {record}",
                index + 1
            );
            // The first cycle starts at the timeline's open, not at a round.
            assert_eq!(record["acct_steady"], index > 0, "{at}: {record}");
        }
        // All ranks did the same scripted agreement work. The late arrival
        // pays it locally; exactly one tick on every peer belongs to the
        // stage-board wait instead. Neither value measures thread scheduling.
        let delayed = &run[DELAYED as usize - 1];
        let wait = if rank == DELAYED_RANK {
            0
        } else {
            DELAY.as_micros() as u64
        };
        assert_eq!(field(delayed, "acct_stage_wait_us"), wait, "{at}");
        let last = &runs[DELAYED_RANK][DELAYED as usize - 1];
        assert_eq!(
            field(delayed, "acct_stage_agree_us") + wait,
            field(last, "acct_stage_agree_us"),
            "{at}: the peer skew was not carved out of agreement"
        );
    }
    // Rank 0's steady medians, the delayed round excluded: the shape the
    // builder's GPU table is read against.
    let steady = &runs[0][1..DELAYED as usize - 1];
    let median = |key: &str| {
        let mut values: Vec<u64> = steady.iter().map(|record| field(record, key)).collect();
        values.sort_unstable();
        values[values.len() / 2]
    };
    let named: Vec<String> = RoundSpan::ALL
        .iter()
        .map(|span| (span.key(), median(span.key())))
        .filter(|(_, us)| *us > 0)
        .map(|(key, us)| format!("{key}={us}"))
        .collect();
    println!(
        "round account {lanes} lanes: acct_wall_us={} {}",
        median("acct_wall_us"),
        named.join(" ")
    );
}

#[test]
fn a_rounds_named_spans_sum_to_its_wall_and_carry_peer_skew() {
    for lanes in [4, 8, 16, 32] {
        check_lanes(lanes);
    }
}

/// The lane the pipelined one-lane round advances, at slot 0, and its device
/// position.
fn pipelined_lane() -> (
    Live,
    ember_core::mtp::DeviceLane,
    crate::mtp_serve::RoundPlan,
) {
    let (mut lane, device, plan) = mtp_advanced_live(8, 1, 64, &[(vec![2], 1, 4)]);
    lane.slot = 0;
    (lane, device, plan)
}

/// The launch record of one round of `plan` for `lane`, writing completion
/// frame 0.
fn pipelined_round(lane: &Live, plan: &crate::mtp_serve::RoundPlan) -> StagedSpecRound {
    let sidecar = lane.mtp.as_ref().expect("the lane carries a sidecar");
    StagedSpecRound {
        plan: plan.clone(),
        graph: plan.named.name.clone(),
        sequence: 6,
        frame: 0,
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
        queued: false,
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
/// `sample`, in completion frame 0.
fn pipelined_read(
    lane: &Live,
    device: &mut ember_core::mtp::DeviceLane,
    plan: &crate::mtp_serve::RoundPlan,
) -> crate::serve::queued::SpecRoundRead {
    let limits = lane.mtp.as_ref().expect("a sidecar").limits.clone();
    let row = device.round(&plan.named.graph, &limits, &[5], 1, 6);
    let layout = ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("a layout");
    crate::serve::queued::SpecRoundRead {
        layout,
        table: mtp_seam_record_table(layout, &[(0, 0, row.clone())]).into(),
        pending: row.sampled,
        confidence: None,
        survival: None,
        read_us: 0,
    }
}

/// The one-lane pipelined round is the steady C1 shape on the card: a lone
/// lane in a continuous-batching world queues its successor behind the round
/// in flight, and the boundary that finds it (`decode_queued_step`) settles it
/// through `finish_spec_round` → `settle_spec_round`, whose completion wait is
/// the round account's cut, and records it through `record_pipeline_round`.
///
/// The CPU harness cannot execute that path end to end. The pipeline bit is
/// refused on a replay (`spec_pipeline_refusal` → `QueueRefusal::CpuReplay`),
/// and every seam past it needs a device: `stage_spec_round` enqueues the
/// frame and `submit_spec_round` records `spec_consumer_event`, both through
/// `self.s.cuda`, and `read_spec_round` scripts its readback instead of
/// reading one. The four-rank harness at one lane takes SIM4's lone-lane
/// rehearsal (`replay_one_plan`) before the batch dispatch and writes no step
/// record at all, so it cannot carry the account either.
///
/// The nearest reachable seam is the pipeline's host half, which is what
/// writes the card's one-lane row: the boundary's settle of the queued round
/// (the cut) and its successor decision. This drives that seam for eight
/// rounds on a real `Serving`, with real sidecars and the production commit,
/// and checks every record's account.
#[test]
fn a_one_lane_pipelined_round_names_its_spans() {
    let path = std::env::temp_dir().join(format!(
        "ember-one-lane-account-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let mut serving = replay_serving(false, &[], false);
    // A serving without its own world votes in the process-wide installed one
    // (`rank_world`), which another test in this binary owns. Give this replay
    // a one-rank world so every vote is local and no shared barrier is entered.
    serving.test_world =
        Some(crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world"));
    serving.step_log = Some(crate::profile::StepLog::open(&path, 0).expect("step timeline"));
    let (mut lane, mut device, plan) = pipelined_lane();
    // The successor decision needs the catalog even when it refuses before
    // the board (`spec_next_step` is unset, so it prices nothing).
    let catalog = mtp_seam_catalog();
    for step in 1..=ROUNDS {
        serving
            .spec_queue
            .test_reads
            .push_back(pipelined_read(&lane, &mut device, &plan));
        // The final cycle includes the preceding round's commit tail. Give
        // these two rounds a fixed cost per span; the earlier cycles remain
        // real samples for the optional receipt below.
        if step == ROUNDS - 1 {
            clock(&serving).set_test_tick(Duration::from_micros(1));
        }
        let mut live = Vec::new();
        let cuts = clock(&serving).cuts();
        let done = if step == 1 {
            // The wave's first round is staged on the serving stream and
            // launched by the boundary itself.
            serving.spec_inflight = true;
            serving.spec_inflight_round = Some(pipelined_round(&lane, &plan));
            live.push(lane);
            serving.finish_spec_round(&mut live, Some(&catalog), step, false)
        } else {
            // Every later boundary finds its round queued behind the one
            // before it: `decode_queued_step` takes it as the round in flight
            // and settles it, which is the steady C1 shape.
            serving.spec_queue.round = Some(pipelined_round(&lane, &plan));
            live.push(lane);
            serving.decode_queued_step(&mut live, step)
        }
        .expect("the boundary settles one round");
        assert!(done.is_empty(), "step {step}: the lane ended");
        lane = live.pop().expect("the lane stays live");
        assert_eq!(clock(&serving).cuts(), cuts + 1, "step {step}");
    }
    let text = std::fs::read_to_string(&path).expect("timeline read");
    let _ = std::fs::remove_file(&path);
    let records: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON line"))
        .collect();
    assert_eq!(
        records.len(),
        ROUNDS as usize,
        "one record per round: {text}"
    );
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["lanes"], 1, "round {}: {record}", index + 1);
        // The account is written only by a round that carries one; without it
        // the record has no `acct_wall_us` at all.
        assert!(
            record.get("acct_wall_us").is_some(),
            "round {} carries no account: {record}",
            index + 1
        );
        let spans: Vec<u64> = RoundSpan::ALL
            .iter()
            .map(|span| field(record, span.key()))
            .collect();
        assert_eq!(
            spans.iter().sum::<u64>(),
            field(record, "acct_wall_us"),
            "round {}: the spans do not sum to the wall: {record}",
            index + 1
        );
        // The first cycle starts at the timeline's open, not at a round; a
        // queued step is the steady shape, so every later one is steady.
        assert_eq!(
            record["acct_steady"],
            index > 0,
            "round {}: {record}",
            index + 1
        );
        // The one-lane split: the first round stages itself at the boundary
        // (no prior window), so it carries no split; every later round is
        // taken from the queue and names `queued` with the no-refusal token.
        if index == 0 {
            assert!(
                record.get("acct_queued").is_none(),
                "round {}: a boundary-staged round names no split: {record}",
                index + 1
            );
        } else {
            assert_eq!(record["acct_queued"], true, "round {}: {record}", index + 1);
            assert_eq!(
                record["acct_queue_reason"],
                "none",
                "round {}: {record}",
                index + 1
            );
        }
    }
    // The cycle names the pipeline's host half, not just the waits: the
    // successor decision and the commit/learn/publish/record tail it settled.
    let scripted = records.last().expect("the scripted cycle");
    assert!(
        [
            "acct_successor_us",
            "acct_commit_us",
            "acct_learn_us",
            "acct_publish_us",
            "acct_record_us",
        ]
        .iter()
        .any(|key| field(scripted, key) != 0),
        "the scripted cycle names no host work: {scripted}"
    );
    // `--nocapture` prints the shape the builder's C1 table is read against.
    let median = |key: &str| {
        let mut values: Vec<u64> = records[1..records.len() - 2]
            .iter()
            .map(|record| field(record, key))
            .collect();
        values.sort_unstable();
        values[values.len() / 2]
    };
    let named: Vec<String> = RoundSpan::ALL
        .iter()
        .map(|span| (span.key(), median(span.key())))
        .filter(|(_, us)| *us > 0)
        .map(|(key, us)| format!("{key}={us}"))
        .collect();
    println!(
        "round account 1 lane, pipelined: acct_wall_us={} {}",
        median("acct_wall_us"),
        named.join(" ")
    );
}
