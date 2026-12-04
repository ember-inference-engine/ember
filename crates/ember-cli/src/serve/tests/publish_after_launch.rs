//! A grouped speculative round applies each streaming lane's state at its
//! commit and makes the stream write after the next round's launch
//! (`RoundSpan::Handoff`).
//!
//! The four-rank replay pins the owed and hand-off shape on every rank; a
//! paired single-lane run proves the deferred batch is the inline bytes in
//! order, and two further single-lane cases pin the hang-up and back-pressure
//! rules: a client that leaves while its write is owed is never revived, and
//! a full queue cancels its own lane only.
use super::gate_degrade::{catalog_of, matrix_lane, rank_hooks, world_serving, LaunchLog};
use super::*;
use crate::serve::sim4::with_hooks;
use crate::serve::RoundSpan;
use std::collections::BTreeSet;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

const RANKS: usize = 4;
const ROUNDS: i64 = 6;

type Frames = Arc<Mutex<Vec<Vec<u8>>>>;

/// Give the lane a live socket and a writer; the returned client end keeps
/// the peer open for as long as the test holds it.
fn attach_writer(
    live: &mut Live,
    capacity: usize,
    write: impl FnMut(&[u8]) -> std::io::Result<()> + Send + 'static,
) -> std::net::TcpStream {
    let (conn, client) = pair();
    live.sink = LaneSink::new(conn).at_slot(live.slot);
    live.sink.set_writer(StreamOut::spawn_with(capacity, write));
    client
}

fn record_frames(live: &mut Live, capacity: usize) -> (Frames, std::net::TcpStream) {
    let frames: Frames = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&frames);
    let client = attach_writer(live, capacity, move |frame: &[u8]| {
        sink.lock().expect("the test records").push(frame.to_vec());
        Ok(())
    });
    (frames, client)
}

struct RankRun {
    /// Every lane's frames, in the order its writer wrote them.
    frames: Vec<Vec<Vec<u8>>>,
    records: Vec<serde_json::Value>,
    /// Whether every lane still owed its round when each round returned.
    owed_after: Vec<bool>,
    /// Batches handed to the publication thread over the run.
    handed_off: u64,
}

fn run_rank(world: Arc<crate::rank_group::RankWorld>, rank: usize, lanes: usize) -> RankRun {
    let path = std::env::temp_dir().join(format!(
        "ember-publish-after-launch-{}-{lanes}-{rank}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let log: LaunchLog = Arc::new(Mutex::new(Vec::new()));
    let (records_of, owed_after, handed_off) = with_hooks(rank_hooks(&world, rank, &log), || {
        let catalog = catalog_of(&[
            format!("speculative{lanes}x1"),
            "packed-speculative1x8-drafts7-tokens8".to_string(),
            format!("packed-speculative{lanes}x8-drafts7-tokens{}", lanes * 8),
        ]);
        let mut serving = world_serving(rank, catalog, lanes * 8, &world);
        serving.contracts.model.graphs.clear();
        serving.dense_decode = false;
        serving.mtp_costs.wide_cohort = true;
        serving.step_log = Some(crate::profile::StepLog::open(&path, rank).expect("step timeline"));
        let mut lives: Vec<Live> = (0..lanes).map(|slot| matrix_lane(slot, true)).collect();
        let mut frames = Vec::new();
        let mut clients = Vec::new();
        for live in &mut lives {
            live.streaming = true;
            // Every rank's frames are compared byte for byte: pin the two
            // per-request fields that are drawn at admission.
            live.chunk.id = format!("chatcmpl-lane-{}", live.slot);
            live.chunk.created = 1;
            let (recorded, client) = record_frames(live, 512);
            frames.push(recorded);
            clients.push(client);
        }
        let mut owed_after = Vec::new();
        for step in 1..=ROUNDS {
            serving.acct(RoundSpan::Plan);
            serving
                .submit_step_plan(&lives, &[], step as u64, false, &BTreeSet::new())
                .expect("the boundary plan decides");
            serving.acct(RoundSpan::Ready);
            let done = serving
                .decode_step_ready(&mut lives, step)
                .expect("the round runs");
            assert!(done.is_empty(), "rank {rank} step {step}: a lane ended");
            owed_after.push(lives.iter().all(|live| live.sink.owes_publication()));
        }
        // The finish seam settles what the last round still owes.
        serving
            .settle_owed_publications(&mut lives)
            .expect("the last round publishes");
        assert!(lives.iter().all(|live| !live.sink.owes_publication()));
        let handed_off = serving.round_publisher.handed_off;
        // Dropping the writers drains and joins them.
        drop(lives);
        drop(clients);
        let frames: Vec<Vec<Vec<u8>>> = frames
            .iter()
            .map(|frames| frames.lock().expect("recorded").clone())
            .collect();
        (frames, owed_after, handed_off)
    });
    let text = std::fs::read_to_string(&path).expect("timeline read");
    let _ = std::fs::remove_file(&path);
    let records = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON line"))
        .collect();
    RankRun {
        frames: records_of,
        records,
        owed_after,
        handed_off,
    }
}

fn run_world(lanes: usize) -> Vec<RankRun> {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank world");
    let runs = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || run_rank(world, rank, lanes))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank"))
            .collect()
    });
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    runs
}

fn field(record: &serde_json::Value, key: &str) -> u64 {
    record[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{key} missing: {record}"))
}

#[test]
fn deferred_publication_writes_each_round_in_order() {
    for lanes in [4, 8] {
        let ranks = run_world(lanes);
        for (rank, run) in ranks.iter().enumerate() {
            let at = format!("{lanes} lanes, rank {rank}");
            assert!(
                run.owed_after.iter().all(|owed| *owed),
                "{at}: every round leaves its stream write for the next launch"
            );
            // Round one launches with nothing owed; every later round hands
            // all its lanes' frames off in one send.
            assert_eq!(
                run.handed_off,
                ROUNDS as u64 - 1,
                "{at}: one hand-off per round, not one per lane"
            );
            assert_eq!(run.frames.len(), lanes, "{at}: one writer per lane");
            for (lane, frames) in run.frames.iter().enumerate() {
                assert_eq!(
                    frames.len(),
                    ROUNDS as usize,
                    "{at} lane {lane}: one frame per committed round"
                );
                assert!(
                    frames.iter().all(|frame| !frame.is_empty()),
                    "{at} lane {lane}: a round wrote no frame"
                );
            }
            for record in &run.records {
                let spans: u64 = RoundSpan::ALL
                    .iter()
                    .map(|span| field(record, span.key()))
                    .sum();
                assert_eq!(
                    spans,
                    field(record, "acct_wall_us"),
                    "{at}: the spans do not sum to the wall: {record}"
                );
                assert!(record.get("acct_handoff_us").is_some(), "{at}: {record}");
                assert!(record.get("acct_render_us").is_some(), "{at}: {record}");
            }
        }
    }
}

/// The deferred batch is the inline publication's bytes in the same order.
///
/// The inline commit is the path a non-group round still takes: it applies
/// the same outcome through the same transform and writes immediately. The
/// deferred lane must leave each round owing its frame and produce the same
/// bytes once the batch is handed off.
#[test]
fn deferred_frames_are_the_inline_bytes_in_order() {
    let (mut serving, mut deferred, mut deferred_device, deferred_plan) = one_lane();
    let (_inline_serving, mut inline, mut inline_device, inline_plan) = one_lane();
    for live in [&mut deferred, &mut inline] {
        live.chunk.id = "chatcmpl-lane-0".to_string();
        live.chunk.created = 1;
    }
    let (deferred_frames, _deferred_client) = record_frames(&mut deferred, 512);
    let (inline_frames, _inline_client) = record_frames(&mut inline, 512);
    for round in 1..=ROUNDS {
        commit_round_with(
            &mut serving,
            &mut deferred,
            &mut deferred_device,
            &deferred_plan,
            round,
            true,
        );
        commit_round_with(
            &mut serving,
            &mut inline,
            &mut inline_device,
            &inline_plan,
            round,
            false,
        );
        assert!(deferred.sink.owes_publication(), "the grouped round defers");
        assert!(
            !inline.sink.owes_publication(),
            "the non-group round publishes inline"
        );
        serving
            .hand_off_publications(std::slice::from_mut(&mut deferred))
            .expect("the deferred frame is handed off");
    }
    serving
        .settle_owed_publications(&mut [deferred, inline])
        .expect("nothing is left owed");
    let deferred_frames = deferred_frames.lock().expect("deferred frames").clone();
    let inline_frames = inline_frames.lock().expect("inline frames").clone();
    assert_eq!(
        deferred_frames.len(),
        inline_frames.len(),
        "the deferred lane wrote a different number of frames"
    );
    assert_eq!(
        deferred_frames, inline_frames,
        "the deferred frames differ from the inline bytes"
    );
}

/// One lane with a real commit per round, outside any world.
fn one_lane() -> (
    Serving,
    Live,
    ember_core::mtp::DeviceLane,
    crate::mtp_serve::RoundPlan,
) {
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = Arc::new(wire_tokenizer());
    let (mut live, device, plan) = mtp_advanced_live(8, 1, 1_000_000, &[]);
    live.streaming = true;
    (serving, live, device, plan)
}

fn commit_round(
    serving: &mut Serving,
    live: &mut Live,
    device: &mut ember_core::mtp::DeviceLane,
    plan: &crate::mtp_serve::RoundPlan,
    round: i64,
) {
    commit_round_with(serving, live, device, plan, round, true);
}

fn commit_round_with(
    serving: &mut Serving,
    live: &mut Live,
    device: &mut ember_core::mtp::DeviceLane,
    plan: &crate::mtp_serve::RoundPlan,
    round: i64,
    defer: bool,
) {
    let graph = plan.named.graph;
    let limits = live.mtp.as_ref().expect("the sidecar").limits.clone();
    let record = device.round(&graph, &limits, &[1, 2, 3, 4, 5, 6, 1], 7, 1);
    let outcome = live
        .mtp
        .as_mut()
        .expect("the sidecar")
        .commit(&graph, graph.width, &record, 1)
        .expect("the round commits");
    serving
        .apply_mtp_commit(live, &outcome, round, &plan.named.name, defer)
        .expect("the commit applies");
}

/// A full queue is this lane's hang-up: the publication thread marks the
/// lane's writer failed, the lane's next render cancels the lane, and the
/// round that committed meanwhile keeps it ended.
#[test]
fn a_full_queue_at_the_handoff_ends_its_lane_without_revival() {
    let (mut serving, mut live, mut device, plan) = one_lane();
    let (entered_tx, entered) = mpsc::channel::<()>();
    let (release, release_rx) = mpsc::channel::<()>();
    let writes = Arc::new(Mutex::new(0usize));
    let counted = Arc::clone(&writes);
    // One queue slot; the writer takes the first frame and parks on it.
    let _client = attach_writer(&mut live, 1, move |_frame: &[u8]| {
        *counted.lock().expect("count") += 1;
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
        Ok(())
    });
    commit_round(&mut serving, &mut live, &mut device, &plan, 1);
    assert!(live.sink.owes_publication());
    serving
        .hand_off_publications(std::slice::from_mut(&mut live))
        .expect("hands off");
    entered
        .recv_timeout(Duration::from_secs(30))
        .expect("the writer holds the first frame");
    // The second frame fills the queue; the third finds it full.
    commit_round(&mut serving, &mut live, &mut device, &plan, 2);
    serving
        .hand_off_publications(std::slice::from_mut(&mut live))
        .expect("hands off");
    commit_round(&mut serving, &mut live, &mut device, &plan, 3);
    serving
        .hand_off_publications(std::slice::from_mut(&mut live))
        .expect("hands off");
    serving.round_publisher.drain();
    // The publication thread found the queue full; the round thread learns
    // it at the lane's next render, as it learns a failed writer.
    assert!(!live.gone);
    commit_round(&mut serving, &mut live, &mut device, &plan, 4);
    serving
        .hand_off_publications(std::slice::from_mut(&mut live))
        .expect("a hang-up is no error");
    assert!(
        live.gone && live.done && live.stopped,
        "the lane is cancelled"
    );
    // The round already launched commits after the hang-up: it keeps the lane
    // ended, owes nothing and writes nothing.
    commit_round(&mut serving, &mut live, &mut device, &plan, 5);
    assert!(live.gone && live.done && live.stopped, "no revival");
    assert!(!live.sink.owes_publication());
    serving
        .settle_owed_publication(&mut live)
        .expect("nothing is owed");
    drop(release);
    drop(live);
    // The parked frame and at most the one queued behind it; never the third.
    assert!(
        *writes.lock().expect("count") <= 2,
        "only the queued frames"
    );
}

/// One lane's slow client cannot stall another: the hand-off and the
/// publication thread never block on a writer, and the other lane's frames
/// all arrive.
#[test]
fn a_slow_client_cancels_only_its_own_lane() {
    let (mut serving, mut slow, mut slow_device, plan) = one_lane();
    let (_, mut fast, mut fast_device, fast_plan) = one_lane();
    slow.slot = 0;
    fast.slot = 1;
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (entered_tx, entered) = mpsc::channel();
    let mut parked = Some(release_rx);
    let _slow_client = attach_writer(&mut slow, 1, move |_frame: &[u8]| {
        if let Some(release) = parked.take() {
            entered_tx.send(()).expect("the first frame is observed");
            release
                .recv_timeout(Duration::from_secs(30))
                .expect("the round thread was stuck behind the parked writer");
        }
        Ok(())
    });
    let (fast_frames, _fast_client) = record_frames(&mut fast, 512);
    let mut lives = vec![slow, fast];
    // Drop the release handle before the writers even on assertion failure.
    let release = release_tx;
    for round in 1..=8 {
        let [slow, fast] = lives.as_mut_slice() else {
            unreachable!("two lanes")
        };
        if !slow.done {
            commit_round(&mut serving, slow, &mut slow_device, &plan, round);
        }
        commit_round(&mut serving, fast, &mut fast_device, &fast_plan, round);
        serving
            .hand_off_publications(&mut lives)
            .expect("a hang-up is no error");
        if round == 1 {
            entered
                .recv_timeout(Duration::from_secs(30))
                .expect("the slow writer holds its first frame");
        }
        // Each batch has reached both writer queues before the next render.
        // The slow writer is still parked, so round two fills its only slot
        // and round three reports the full queue, independent of scheduling.
        serving.round_publisher.drain();
    }
    // All eight hand-offs and drains completed without releasing the slow writer.
    assert!(lives[0].gone && lives[0].done, "the slow lane is cancelled");
    assert!(
        !lives[1].gone && !lives[1].done,
        "the fast lane keeps going"
    );
    // The finish seam: every batch delivered before the writers close.
    serving
        .settle_owed_publications(&mut lives)
        .expect("the last round publishes");
    let fast = lives.pop().expect("the fast lane");
    let published = fast.out.clone();
    drop(fast);
    release.send(()).expect("the slow writer is still parked");
    drop(lives);
    let frames = fast_frames.lock().expect("recorded");
    assert!(frames.len() >= 8, "a frame every round: {published:?}");
}
