//! A lane-local failure on one rank must not make the ranks answer different
//! bytes for the lane: the world front compares a continuous lane's terminal
//! body across ranks and aborts the world on any difference
//! (`world_proxy/lane_verdict.rs`). `RetireReason::Lost` is the partial-loss
//! case — every rank that still holds the lane, the faulting rank included,
//! answers the same typed `lane_retired` terminal and the faulting rank's own
//! cause is logged and replaced. `RetireReason::Failed` is the every-rank
//! case — each rank keeps its own deterministic refusal, whose typed code the
//! client must see.
//!
//! The partial-loss failure injected here is the exact one the
//! `exact-resume` GPU card reported: `ember_core::mtp::RoundFault::Width`
//! inside `mtp_batch::WaveRefusal::Round`, which `error_response` maps to a
//! generic `500 internal_error` on the faulting rank alone. The every-rank
//! case uses a named deterministic refusal (`sampling_no_publication`) so the
//! test proves that a typed local code survives. Two ranks drive the real
//! step board and the production `retire_planned_lanes`/socket writers.
use super::protocol::status_line;
use super::*;
use crate::launch_plan::RetireReason;

const RANKS: usize = 2;
const FAULTING: usize = 1;
const FAULTED: i64 = 0;
/// The surviving lane is the next request on the same boot.
const SURVIVOR: i64 = 1;
const GENERATION: u64 = 21;

/// What each rank's faulted lane carries at the boundary.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Loss {
    /// The card: one rank's packed speculative round read a width-1 record.
    OneRank,
    /// Every rank observed the same deterministic lane-local refusal.
    EveryRank,
}

impl Loss {
    fn reason(self) -> RetireReason {
        match self {
            Self::OneRank => RetireReason::Lost,
            Self::EveryRank => RetireReason::Failed,
        }
    }

    fn failure(self) -> anyhow::Error {
        match self {
            Self::OneRank => {
                // The completion record read at frame 1 / physical slot 0
                // carried width 1 while the packed graph bakes width 8.
                anyhow::Error::new(crate::mtp_batch::WaveRefusal::Round {
                    lane: 0,
                    at: crate::mtp_batch::PhysicalSlot { frame: 1, slot: 0 },
                    fault: ember_core::mtp::RoundFault::Width {
                        record: 1,
                        graph: 8,
                    },
                })
            }
            Self::EveryRank => anyhow::Error::new(SamplingNoPublication::decode(FAULTED)),
        }
    }
}

/// One rank's boundary: the faulted lane is live here, and rank [`FAULTING`]
/// carries the lane-local failure (`loss` selects the partial or every-rank
/// case). The plan retires the lane, the surviving lane is served by the next
/// boundary on the same world, and the faulted lane's socket bytes are
/// returned.
fn drive_rank(world: &Arc<crate::rank_group::RankWorld>, rank: usize, loss: Loss) -> String {
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = rank;
    serving.test_world = Some(Arc::clone(world));
    serving.generation = GENERATION;

    let (conn, faulted_client) = pair();
    let mut faulted = test_live(conn);
    faulted.slot = FAULTED;
    faulted.budget = 8;
    if loss == Loss::EveryRank || rank == FAULTING {
        faulted.failure = Some(loss.failure());
    }
    let (conn, _survivor_client) = pair();
    let mut survivor = test_live(conn);
    survivor.slot = SURVIVOR;
    survivor.budget = 8;
    let mut lives = vec![faulted, survivor];

    // The real step board: both ranks report the same lane set, and the
    // injected failure is the `lost` fact the plan classifies.
    let report = serving.plan_report(&lives, &[], 1, false, &Default::default());
    let plan = world
        .plan_step(rank, 1, report)
        .expect("one ordered boundary plan");
    assert_eq!(
        plan.retire_reason(FAULTED),
        Some(loss.reason()),
        "rank {rank}: the loss classification"
    );
    assert!(
        plan.launches_lane(SURVIVOR),
        "rank {rank}: the sibling keeps its step"
    );

    let mut first_error = None;
    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
    assert_eq!(lives.len(), 1, "rank {rank}: one lane was retired");
    assert_eq!(lives[0].slot, SURVIVOR, "rank {rank}: the sibling survives");

    // The next request on the same boot is served: the same two ranks take
    // another boundary, the surviving lane is launched and nothing is
    // retired. A world abort would have ended the board here.
    let report = serving.plan_report(&lives, &[], 2, false, &Default::default());
    let plan = world
        .plan_step(rank, 2, report)
        .expect("the world serves its next boundary");
    assert_eq!(plan.lanes, vec![SURVIVOR], "rank {rank}: the next request");
    assert!(
        !plan.retires(SURVIVOR),
        "rank {rank}: the surviving lane is not retired"
    );
    assert!(plan.failure.is_none(), "rank {rank}: no step failure");
    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
    assert_eq!(lives.len(), 1, "rank {rank}: the next request stays live");

    read_reply(faulted_client)
}

fn drive_world(loss: Loss) -> Vec<String> {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a two-rank test world");
    let replies: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || drive_rank(&world, rank, loss))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(
        world.abort_reason(),
        None,
        "the world must not abort on a lane-local failure"
    );
    replies
}

/// One rank's lane-local failure is the world's retirement: the faulting rank
/// answers the same `lane_retired` terminal as its peers (not its own
/// `internal_error`), so the front's byte comparison agrees and the world
/// keeps serving its next request.
#[test]
fn a_lane_lost_on_one_rank_answers_the_same_terminal_on_every_rank() {
    let replies = drive_world(Loss::OneRank);
    assert_eq!(
        replies[0], replies[1],
        "the world front compares the lane's terminal bytes"
    );
    assert_eq!(
        status_line(&replies[0]),
        "HTTP/1.1 503 Service Unavailable",
        "the retirement is the typed service refusal: {}",
        replies[0]
    );
    let body = json_body(&replies[0]);
    assert_eq!(body["error"]["code"], "lane_retired");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("a rank lost lane 0")),
        "the terminal names the lane without naming the lost rank: {}",
        replies[0]
    );
    assert!(
        !replies[0].contains("record width"),
        "the faulting rank's local cause must be replaced, not published: {}",
        replies[0]
    );
}

/// A lane every rank lost has no survivor to answer for the world: each rank
/// keeps its own deterministic refusal, so its named code reaches the client
/// instead of being replaced by the world retirement. The bytes agree because
/// the refusal is identical, so the front still does not abort.
#[test]
fn a_lane_lost_on_every_rank_keeps_its_own_typed_refusal() {
    let replies = drive_world(Loss::EveryRank);
    assert_eq!(
        replies[0], replies[1],
        "a deterministic refusal is the same bytes on every rank"
    );
    assert_eq!(
        status_line(&replies[0]),
        "HTTP/1.1 500 Internal Server Error",
        "the local refusal is the answer: {}",
        replies[0]
    );
    let body = json_body(&replies[0]);
    assert_eq!(
        body["error"]["code"], "sampling_no_publication",
        "the lane-local typed code reaches the client: {}",
        replies[0]
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("decode step published no token")),
        "the typed local cause reaches the client: {}",
        replies[0]
    );
    assert!(
        !replies[0].contains("\"lane_retired\""),
        "an every-rank loss is not a world retirement: {}",
        replies[0]
    );
}

/// The post-decode seam: a decode step returns a lane `done` carrying a
/// lane-local failure (a grouped speculative refuse, a settled no-publication,
/// a dense commit refusal). On a multi-rank world the lane must wait in the
/// joining set for the next step plan; answering it at the seam wrote the
/// faulting rank's `internal_error` while its peers wrote `lane_retired`.
#[test]
fn a_failed_done_lane_waits_for_the_plan_at_the_decode_seam() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a two-rank test world");
    let replies: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(Arc::clone(&world));
                    serving.generation = GENERATION;
                    let (conn, mut client) = pair();
                    let mut lane = test_live(conn);
                    lane.slot = FAULTED;
                    lane.budget = 8;
                    let mut lives = Vec::new();
                    let mut joining = Vec::new();
                    let mut first_error = None;
                    if rank == FAULTING {
                        // Exactly what the decode step leaves behind: the
                        // refusal is the lane's local status and it is done.
                        lane.failure = Some(Loss::OneRank.failure());
                        lane.stopped = true;
                        lane.done = true;
                        serving.settle_decoded_lanes(
                            vec![lane],
                            &mut lives,
                            &mut joining,
                            &mut first_error,
                        );
                        assert!(lives.is_empty(), "rank {rank}: not a decode lane");
                        assert_eq!(joining.len(), 1, "rank {rank}: the lane waits");
                        assert!(
                            first_error.is_none(),
                            "rank {rank}: the seam answers nothing: {first_error:#?}"
                        );
                        assert_no_bytes(&mut client);
                    } else {
                        // This rank's step committed nothing and the lane is
                        // still live; it reports the lane healthy.
                        lives.push(lane);
                    }

                    let report =
                        serving.plan_report(&lives, &joining, 1, false, &Default::default());
                    let plan = world
                        .plan_step(rank, 1, report)
                        .expect("one ordered boundary plan");
                    assert_eq!(
                        plan.retire_reason(FAULTED),
                        Some(RetireReason::Lost),
                        "rank {rank}: one rank lost the lane"
                    );
                    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                    serving.retire_planned_lanes(&mut joining, &mut first_error, &plan);
                    assert!(
                        lives.is_empty() && joining.is_empty(),
                        "rank {rank}: the plan ended the lane"
                    );
                    read_reply(client)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(
        world.abort_reason(),
        None,
        "the world must not abort on a lane-local failure"
    );
    assert_eq!(
        replies[0], replies[1],
        "the world front compares the lane's terminal bytes"
    );
    assert_eq!(
        status_line(&replies[0]),
        "HTTP/1.1 503 Service Unavailable",
        "{}",
        replies[0]
    );
    assert_eq!(json_body(&replies[0])["error"]["code"], "lane_retired");
}

/// A single-rank boot has no peer to disagree with: a failed lane is answered
/// at the seam exactly as before (the plan cannot change its bytes).
#[test]
fn a_failed_done_lane_is_answered_immediately_on_a_single_rank_boot() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0], Duration::from_secs(5))
        .expect("a one-rank world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = GENERATION;
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.slot = FAULTED;
    lane.budget = 8;
    lane.failure = Some(Loss::OneRank.failure());
    lane.stopped = true;
    lane.done = true;
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut first_error = None;
    serving.settle_decoded_lanes(vec![lane], &mut lives, &mut joining, &mut first_error);
    assert!(
        lives.is_empty() && joining.is_empty(),
        "a lone rank answers its own failure now"
    );
    assert!(first_error.is_some(), "the local refusal is the answer");
    let reply = read_reply(client);
    assert_eq!(
        status_line(&reply),
        "HTTP/1.1 500 Internal Server Error",
        "{}",
        reply
    );
    assert_eq!(json_body(&reply)["error"]["code"], "internal_error");
}

/// The continuous-prefill seam: a joining lane's last rung publishes no token
/// on one rank and finishes the lane with its typed failure. The seam must not
/// answer it: the peer completed the same rung successfully and is ready to
/// decode, so the next step plan retires the lane on every rank and both write
/// the same `lane_retired` terminal.
#[test]
fn a_failed_joiner_waits_for_the_plan_at_the_continuous_prefill_seam() {
    use super::join::{planned_turn, work_plan};

    const LANE: i64 = 3;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a two-rank test world");
    let replies: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(Arc::clone(&world));
                    serving.generation = GENERATION;
                    let (conn, mut client) = pair();
                    let mut lane = test_live(conn);
                    lane.slot = LANE;
                    lane.streaming = false;
                    lane.budget = 8;
                    let mut state = pending_prefill_ladder(0, 64);
                    state.reports[0].sample = true;
                    lane.prefill = Some(Box::new(state));
                    if rank != FAULTING {
                        // The peer publishes its token; the failing rank's
                        // script has no entry, which is the sampler's
                        // fail-closed no-publication return.
                        serving
                            .scripted
                            .as_mut()
                            .expect("a replay serving")
                            .prefill_publications
                            .push((0, LANE, vec![11], 11));
                    }
                    let mut joining = vec![lane];
                    let mut lives = Vec::new();
                    let mut first_error = None;
                    let plan = work_plan(vec![planned_turn(LANE, 0, 64)], Vec::new(), false);
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("the planned turn runs");
                    assert!(
                        first_error.is_none(),
                        "rank {rank}: the seam answers nothing: {first_error:#?}"
                    );
                    if rank == FAULTING {
                        assert!(lives.is_empty(), "rank {rank}: not a decode lane");
                        assert_eq!(joining.len(), 1, "rank {rank}: the lane waits");
                        assert_no_bytes(&mut client);
                    } else {
                        assert!(joining.is_empty(), "rank {rank}: the ladder finished");
                        assert_eq!(lives.len(), 1, "rank {rank}: the peer is ready");
                    }

                    // The next boundary plan is the lane's first chance to be
                    // retired on every rank.
                    let report =
                        serving.plan_report(&lives, &joining, 2, false, &Default::default());
                    let plan = world
                        .plan_step(rank, 1, report)
                        .expect("one ordered boundary plan");
                    assert_eq!(
                        plan.retire_reason(LANE),
                        Some(RetireReason::Lost),
                        "rank {rank}: one rank lost the lane"
                    );
                    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                    serving.retire_planned_lanes(&mut joining, &mut first_error, &plan);
                    assert!(
                        lives.is_empty() && joining.is_empty(),
                        "rank {rank}: the plan ended the lane"
                    );
                    read_reply(client)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(
        world.abort_reason(),
        None,
        "the world must not abort on a lane-local failure"
    );
    assert_eq!(
        replies[0], replies[1],
        "the world front compares the lane's terminal bytes"
    );
    assert_eq!(
        status_line(&replies[0]),
        "HTTP/1.1 503 Service Unavailable",
        "{}",
        replies[0]
    );
    assert_eq!(json_body(&replies[0])["error"]["code"], "lane_retired");
}
