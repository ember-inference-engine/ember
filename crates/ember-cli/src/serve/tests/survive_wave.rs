//! A wave-scoped launch-gate failure fails its wave, never the world.
//!
//! `david/ember#998` step 1 (PR-A): one rank entering a barrier with a graph no
//! peer names used to poison the whole launch gate and stop every rank. The
//! gate now fails only that generation: every rank takes the same typed
//! failure, the failed generation is skipped, and the next wave opens a fresh
//! barrier. This file is the world-state proof of that claim on four real rank
//! threads driving the real `handle_batch` wave loop:
//!
//! * every lane of the failed wave is answered `503 launch_gate_wave_failed`;
//! * the world is not aborted and the failed generation is closed;
//! * the page pool, the snapshot ring, the state-row geometry, the plan board
//!   and the prefix leases are back to their pre-wave ownership (the digest
//!   below);
//! * the next wave answers the same bodies and gates the same relative launch
//!   transcript as a control world that never failed.
//!
//! The fault is injected through the production seam (`arm_gate_skew`), which
//! `EMBER_DEBUG_GATE_SKEW` drives in a `fault-injection` build.

use super::*;
use crate::serve::gate_skew::GateSkew;
use crate::serve::sim4::{with_hooks, Hooks};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

const RANKS: usize = 4;
const LANES: usize = 2;
const WAVE_1: u64 = 1;
const WAVE_2: u64 = 2;
const WAVE_3: u64 = 3;
const MAX_TOKENS: u32 = 3;
/// The replay package backs 64 KV pages; every wave leases a handful.
const POOL_PAGES: usize = 64;

type LaunchLog = Arc<Mutex<Vec<(u64, u64, String)>>>;

/// What one rank's `Serving` owns after a wave: the equality half of the
/// world-state digest.
///
/// Only ownership is compared. These fields are deliberately **not** in the
/// digest, with the reason each is not world state:
///
/// * `next_slot` — the snapshot ring's monotonic cursor. A failed wave's
///   admissions advance it (their rows are released but never rewound); the
///   test asserts the exact advance instead (`LANES` rows per wave).
/// * `generations` / `last_admitted_epoch` — the per-request-slot state-row
///   epoch issuer. A failed wave legitimately consumes one epoch per admitted
///   slot; the test asserts exactly one advance per slot per wave.
/// * `PagePoolStats` monotonic counters (`leases`, `pages_leased`, `refusals`,
///   `watermark`, `pages_cleared_on_reuse`, `alias_pages_cleared`),
///   `ServingPrefixHook` monotonic counters (`hits`, `misses`, `stores`,
///   `evictions`, `invalidations`, `releases`, `hook_faults`) and
///   `tracked_tickets` — operation counts and a bounded tombstone registry, not
///   ownership. The gauges that would expose a leak (`free` ids, `in_use`,
///   `open_tickets`, `live_entries`) are included.
/// * `launch_fingerprint` — the current wave's staged launch shape; the next
///   wave's admission vote recomputes it. The next wave's transcript equality
///   proves it was re-armed.
/// * `engram` — always `None` on a CPU replay. The abandon path calls
///   `abort_engram` (serve/pages.rs), but no GPU Engram ledger can be built
///   without a device, so the GPU-ledger half of this claim stays unproven.
#[derive(Debug, PartialEq)]
struct WorldState {
    pages: Option<PageState>,
    snapshot_rows: SnapshotRows,
    state_rows: StateRows,
    engram: Option<()>,
    plan: PlanState,
    leases: LeaseState,
    gate_failure_open: bool,
    gate_aborted: bool,
    context_dead: bool,
    admission: AdmissionState,
}

#[derive(Debug, PartialEq)]
struct PageState {
    capacity: usize,
    in_use: usize,
    /// The exact id set: a count would hide a returned-and-released page
    /// swapped for a leaked one.
    free: Vec<u64>,
    reserved_pages: usize,
    frozen: bool,
}

#[derive(Debug, PartialEq)]
struct SnapshotRows {
    slot_lo: i64,
    slot_hi: i64,
    snapshot_row_lo: i64,
    /// The aliased KV page ranges, per ring row.
    aliases: Vec<(u32, u32)>,
    /// Rows allocated to live requests. Must be empty between waves.
    reserved: BTreeSet<i64>,
}

#[derive(Debug, PartialEq)]
struct StateRows {
    block_rows: i64,
    /// The state row each request slot addresses (`Live::state_slot`).
    row_by_slot: Vec<(i64, i64)>,
}

#[derive(Debug, PartialEq)]
struct PlanState {
    /// A round the board still holds *without every rank's report*. A decided
    /// round is retained for the next key's rendezvous and is normal; its
    /// monotonic key is a rendezvous counter, not world state, so it is not
    /// compared.
    undecided: Option<(u64, Vec<usize>)>,
    aborted: bool,
}

#[derive(Debug, PartialEq)]
struct LeaseState {
    open_tickets: u64,
    live_entries: u64,
    /// The cached prefixes and the pages/rows each still owns.
    cached: Vec<CachedLease>,
}

#[derive(Debug, PartialEq)]
struct CachedLease {
    slot: i64,
    pages: Vec<i32>,
    stored_pages: usize,
    snapshot_pages: (u32, u32),
    in_use: bool,
    shared_readers: u32,
    poisoned: bool,
    row_reuse_inflight: bool,
}

#[derive(Debug, PartialEq)]
struct AdmissionState {
    epoch: u64,
    pending_joins: usize,
    aborted: Option<String>,
}

impl WorldState {
    fn capture(serving: &Serving, world: &crate::rank_group::RankWorld) -> Self {
        let pages = serving.kv_pool.as_ref().map(|pool| {
            let stats = pool.stats();
            PageState {
                capacity: stats.capacity,
                in_use: stats.in_use,
                free: pool.free_ids(),
                reserved_pages: stats.reserved_pages,
                frozen: pool.frozen(),
            }
        });
        let snapshot_rows = SnapshotRows {
            slot_lo: serving.slot_lo,
            slot_hi: serving.slot_hi,
            snapshot_row_lo: serving.snapshot_row_lo,
            aliases: serving
                .snapshot_pages
                .iter()
                .map(|range| (range.start, range.end))
                .collect(),
            reserved: serving.reserved_snapshots.clone(),
        };
        let state_rows = StateRows {
            block_rows: serving.state_block_rows,
            row_by_slot: (0..LANES as i64)
                .map(|slot| (slot, serving.live_state_slot(slot)))
                .collect(),
        };
        let plan = PlanState {
            undecided: world
                .plan_pending()
                .filter(|(_, missing)| !missing.is_empty()),
            aborted: world.plan_aborted(),
        };
        let lease_metrics = serving.prefix_hook.metrics();
        let leases = LeaseState {
            open_tickets: lease_metrics.open_tickets,
            live_entries: lease_metrics.live_entries,
            cached: serving
                .cached
                .iter()
                .map(|entry| CachedLease {
                    slot: entry.slot,
                    pages: entry.pages.clone(),
                    stored_pages: entry.stored_pages,
                    snapshot_pages: (entry.snapshot_pages.start, entry.snapshot_pages.end),
                    in_use: entry.in_use,
                    shared_readers: entry.shared_readers,
                    poisoned: entry.poisoned,
                    row_reuse_inflight: entry.row_reuse_inflight,
                })
                .collect(),
        };
        let gate = world.gate();
        let admission = world.admission();
        WorldState {
            pages,
            snapshot_rows,
            state_rows,
            // A CPU replay has no Engram delivery ledger; see the type doc.
            engram: None,
            plan,
            leases,
            gate_failure_open: gate.failure_open(),
            gate_aborted: gate.is_aborted(),
            context_dead: serving.context_dead,
            admission: AdmissionState {
                epoch: admission.epoch(),
                pending_joins: admission.pending_joins(),
                aborted: admission.aborted_reason(),
            },
        }
    }
}

/// The monotonic values a digest cannot compare across two waves; each is
/// asserted to have advanced by exactly the failed wave's own admissions.
struct Monotonic {
    next_slot: i64,
    generations: BTreeMap<i64, i64>,
    last_admitted_epoch: BTreeMap<i64, i64>,
    gate_generation: u64,
}

impl Monotonic {
    fn capture(serving: &Serving, world: &crate::rank_group::RankWorld) -> Self {
        Self {
            next_slot: serving.next_slot,
            generations: serving
                .generations
                .iter()
                .map(|(slot, epoch)| (*slot, *epoch))
                .collect(),
            last_admitted_epoch: serving
                .last_admitted_epoch
                .iter()
                .map(|(slot, epoch)| (*slot, *epoch))
                .collect(),
            gate_generation: world.gate().generation(),
        }
    }
}

struct StepSnapshot {
    state: WorldState,
    monotonic: Monotonic,
}

/// One rank's typed wave failure, classified exactly as the dispatch loop does.
struct WaveFailure {
    text: String,
    wave_scoped: bool,
    aborts_world: bool,
}

struct WaveReply {
    wave: u64,
    failure: Option<WaveFailure>,
    replies: Vec<String>,
    /// An untagged `GET /health` this rank answered after the wave, when the
    /// wave was one the admission-refusal test armed. It proves a request
    /// outside the failed wave never observes that failure.
    health: Option<String>,
}

struct RankOutcome {
    rank: usize,
    waves: Vec<WaveReply>,
    steps: Vec<StepSnapshot>,
    log: Vec<(u64, u64, String)>,
}

struct ScenarioRun {
    world: Arc<crate::rank_group::RankWorld>,
    outcomes: Vec<RankOutcome>,
}

fn scenario_world() -> Arc<crate::rank_group::RankWorld> {
    crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(10),
    )
    .expect("a four-rank test world")
}

fn scenario_serving(
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
    tokens: &[u32],
) -> Serving {
    let mut serving = replay_serving(false, tokens, false);
    serving.world = true;
    serving.rank = rank;
    serving.test_world = Some(Arc::clone(world));
    serving.max_batch = LANES;
    serving.kv_pool = Some(ember_core::page_pool::PagePool::new(POOL_PAGES));
    serving
}

fn scenario_hooks(
    world: &Arc<crate::rank_group::RankWorld>,
    rank: usize,
    log: &LaunchLog,
) -> Hooks {
    Hooks {
        world: Arc::clone(world),
        rank,
        ordinal: 0,
        launches: Arc::clone(log),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    }
}

/// The front's rows for one wave: two buffered chat lanes with distinct
/// stamps. The stamp is what makes the answer's request id a world identity.
fn scenario_rows(wave: u64) -> (Vec<BatchRow>, Vec<std::net::TcpStream>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": MAX_TOKENS,
    }))
    .expect("a chat body");
    let mut rows = Vec::new();
    let mut clients = Vec::new();
    for lane in 0..LANES {
        let (server, client) = pair();
        rows.push(BatchRow {
            stream: server.stream,
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            body: body.clone(),
            headers: format!(
                "x-ember-request-stamp: {:x}.{:016x}\n",
                1_700_000_000u64 + wave,
                0x9980_0000_0000_0000u64 + lane as u64
            ),
            enqueued_at: std::time::Instant::now(),
        });
        clients.push(client);
    }
    (rows, clients)
}

fn classify_failure(failure: &BatchFailure) -> WaveFailure {
    let error = match failure {
        BatchFailure::Lane(error) | BatchFailure::Wave(error) => error,
    };
    WaveFailure {
        text: format!("{error:#}"),
        wave_scoped: error
            .downcast_ref::<ember_cuda::LaunchGateError>()
            .is_some_and(ember_cuda::LaunchGateError::wave_scoped),
        aborts_world: crate::serve::wave_failure_aborts_world(failure),
    }
}

/// One rank's one-wave forced cohort-admission refusal, `(rank, wave, cause)`.
type AdmissionRefusals = [(usize, u64, ForcedAdmissionRefusal)];

/// Run `waves` on four fresh rank threads over one world. `skew` arms one
/// rank's gate skew for its wave; every other rank and wave is unarmed.
fn run_scenario(waves: &[u64], skew: Option<(usize, GateSkew)>) -> ScenarioRun {
    run_scenario_with(waves, skew, &[])
}

/// [`run_scenario`] with per-rank forced cohort-admission refusals. A rank
/// whose next admission matches `(rank, wave, cause)` refuses with that exact
/// typed cause before touching a resource.
fn run_scenario_with(
    waves: &[u64],
    skew: Option<(usize, GateSkew)>,
    admission_refusals: &AdmissionRefusals,
) -> ScenarioRun {
    let world = scenario_world();
    let (tokenizer, _) = replay_tokenizer();
    let tokens = text_tokens(&tokenizer, "AB");
    let start = Arc::new(Barrier::new(RANKS));
    // Two rendezvous per wave. The first makes the post-wave digest
    // deterministic: a rank that took the failed entry can only read the
    // gate's `failure_open` after every peer took it too. The second keeps a
    // fast rank from opening the next wave's barrier (which would flip the
    // shared gate's `failure_open` again) before every rank captured its
    // snapshot.
    let wave_done: Vec<Arc<Barrier>> = waves
        .iter()
        .map(|_| Arc::new(Barrier::new(RANKS)))
        .collect();
    let wave_captured: Vec<Arc<Barrier>> = waves
        .iter()
        .map(|_| Arc::new(Barrier::new(RANKS)))
        .collect();
    let outcomes: Vec<RankOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                let tokens = tokens.clone();
                let start = Arc::clone(&start);
                let wave_done = &wave_done;
                let wave_captured = &wave_captured;
                let waves = waves.to_vec();
                scope.spawn(move || {
                    let log: LaunchLog = Arc::new(Mutex::new(Vec::new()));
                    let hooks = scenario_hooks(&world, rank, &log);
                    let (wave_replies, steps) = with_hooks(hooks, || {
                        let mut serving = scenario_serving(rank, &world, &tokens);
                        assert!(
                            serving.engram_delivery.is_none(),
                            "rank {rank}: a CPU replay must not build an Engram ledger"
                        );
                        let (_tx, work) = std::sync::mpsc::channel::<Job>();
                        let mut queue = crate::admission::Queue::new();
                        start.wait();
                        let mut wave_replies = Vec::new();
                        let mut steps = Vec::new();
                        for (index, &wave) in waves.iter().enumerate() {
                            let armed =
                                skew.filter(|(skewed, skew)| *skewed == rank && skew.wave == wave);
                            serving.arm_gate_skew(armed.map(|(_, skew)| skew));
                            if let Some((_, _, refusal)) = admission_refusals
                                .iter()
                                .find(|(at, on, _)| *at == rank && *on == wave)
                            {
                                serving.forced_admission_refusal = Some(*refusal);
                            }
                            serving.begin_wave(wave);
                            let (rows, clients) = scenario_rows(wave);
                            let outcome = serving.handle_batch(rows, &work, &mut queue, None);
                            let failure = outcome.as_ref().err().map(classify_failure);
                            let replies = clients.into_iter().map(read_reply).collect();
                            wave_done[index].wait();
                            let health = admission_refusals
                                .iter()
                                .any(|(_, on, _)| *on == wave)
                                .then(|| rank_health(&mut serving));
                            let snapshot = StepSnapshot {
                                state: WorldState::capture(&serving, &world),
                                monotonic: Monotonic::capture(&serving, &world),
                            };
                            wave_captured[index].wait();
                            wave_replies.push(WaveReply {
                                wave,
                                failure,
                                replies,
                                health,
                            });
                            steps.push(snapshot);
                        }
                        (wave_replies, steps)
                    });
                    let log = log.lock().map(|log| log.clone()).unwrap_or_default();
                    RankOutcome {
                        rank,
                        waves: wave_replies,
                        steps,
                        log,
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    });
    ScenarioRun { world, outcomes }
}

/// One untagged `GET /health` on this rank, through the production single
/// path. It is not a generation request, so no wave or gate is involved: it
/// is the "request outside the failed wave" the invariant names.
fn rank_health(serving: &mut Serving) -> String {
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "GET".to_string(),
            "/health".to_string(),
            Vec::new(),
            String::new(),
            None,
        )
        .expect("the rank's single path answers /health");
    read_reply(client)
}

fn reply_status(reply: &str) -> &str {
    reply.lines().next().unwrap_or("")
}

fn reply_body(reply: &str) -> &str {
    reply.split("\r\n\r\n").nth(1).unwrap_or("")
}

/// The answer with the fields that are measurements or the ring cursor
/// removed. The world-state digest excludes the same two classes: wall-clock
/// rates are not state, and the snapshot row names the monotonic ring cursor
/// (asserted separately as an exact advance).
fn stable_answer(reply: &str) -> serde_json::Value {
    let mut value = json_body(reply);
    if let Some(ember) = value
        .get_mut("ember")
        .and_then(|value| value.as_object_mut())
    {
        for field in ["replay_seconds", "ttft_ms", "itl_ms", "snapshot_slot"] {
            ember.remove(field);
        }
    }
    value
}

/// The gated entries of one wave, `(generation, ordinal from the wave's first
/// entry, graph)`. A lifetime ordinal is not comparable across worlds: the
/// failed wave's entries shifted every later ordinal, which is the point of
/// comparing relative progress.
fn relative_transcript(outcome: &RankOutcome, wave: u64) -> Vec<(u64, u64, String)> {
    relative_transcript_of(&outcome.log, wave)
}

fn relative_transcript_of(log: &[(u64, u64, String)], wave: u64) -> Vec<(u64, u64, String)> {
    let entries: Vec<&(u64, u64, String)> = log.iter().filter(|(at, _, _)| *at == wave).collect();
    let base = entries
        .iter()
        .map(|(_, ordinal, _)| *ordinal)
        .min()
        .expect("the wave gated at least one entry");
    entries
        .into_iter()
        .map(|(at, ordinal, graph)| (*at, ordinal - base, graph.clone()))
        .collect()
}

fn advance(map: &BTreeMap<i64, i64>) -> BTreeMap<i64, i64> {
    map.iter().map(|(slot, epoch)| (*slot, epoch + 1)).collect()
}

/// Every lane of the failed wave is answered the same typed 503 on every rank,
/// and the world survives the failure with its pre-wave ownership restored.
fn assert_failed_wave(rank: usize, entry: u64, run: &ScenarioRun) {
    assert_eq!(run.outcomes.len(), RANKS, "four rank outcomes");
    assert_eq!(
        run.world.abort_reason(),
        None,
        "a wave-scoped gate failure must not abort the world (skew rank {rank} entry {entry})"
    );
    let gate = run.world.gate();
    assert!(!gate.is_aborted(), "the launch gate must stay open");
    assert!(
        !gate.failure_open(),
        "every rank took the failed entry, so the generation must be closed"
    );
    assert!(
        !run.world.plan_aborted(),
        "the step board must stay usable for the next wave"
    );
    if let Some((key, missing)) = run.world.plan_pending() {
        assert!(
            missing.is_empty(),
            "a failed wave must not leave a half-open plan round {key} missing {missing:?}"
        );
    }
    for outcome in &run.outcomes {
        assert_eq!(outcome.waves.len(), 3, "wave 1, wave 2 and wave 3");
        let failed = &outcome.waves[1];
        assert_eq!(failed.wave, WAVE_2);
        let failure = failed
            .failure
            .as_ref()
            .unwrap_or_else(|| panic!("rank {}: wave 2 must fail", outcome.rank));
        assert!(
            failure.wave_scoped,
            "rank {}: entry {entry} must fail only its wave: {}",
            outcome.rank, failure.text
        );
        assert!(
            !failure.aborts_world,
            "rank {}: entry {entry} must not fail the world: {}",
            outcome.rank, failure.text
        );
        assert_eq!(
            failed.replies.len(),
            LANES,
            "rank {}: every lane of wave 2 is answered",
            outcome.rank
        );
        let first_body = failed
            .replies
            .first()
            .map(|reply| reply_body(reply).to_string())
            .expect("a lane");
        for reply in &failed.replies {
            assert_eq!(
                reply_status(reply),
                "HTTP/1.1 503 Service Unavailable",
                "rank {} entry {entry}: the failed wave is retryable: {reply}",
                outcome.rank
            );
            let body = json_body(reply);
            assert_eq!(
                body["error"]["code"], "launch_gate_wave_failed",
                "rank {} entry {entry}: {reply}",
                outcome.rank
            );
            assert_eq!(body["error"]["type"], "server_error");
            assert_eq!(
                reply_body(reply),
                first_body,
                "rank {}: the wave-failed body is rank- and lane-independent",
                outcome.rank
            );
        }
        for served in [0usize, 2] {
            let wave = &outcome.waves[served];
            assert!(
                wave.failure.is_none(),
                "rank {}: wave {} must serve after the failure: {}",
                outcome.rank,
                wave.wave,
                wave.failure.as_ref().map_or("", |failure| &failure.text)
            );
            for reply in &wave.replies {
                assert_eq!(
                    reply_status(reply),
                    "HTTP/1.1 200 OK",
                    "rank {} wave {}: {reply}",
                    outcome.rank,
                    wave.wave
                );
            }
        }
        let d1 = &outcome.steps[0];
        let d2 = &outcome.steps[1];
        assert_eq!(
            d2.state, d1.state,
            "rank {} entry {entry}: the failed wave left world-owned state behind\n\
             wave 1: {:?}\nwave 2: {:?}",
            outcome.rank, d1.state, d2.state
        );
        // The monotonic values are not world state; their exact advance is the
        // proof the failed wave admitted each lane once and skipped exactly the
        // failed generation.
        assert_eq!(
            d2.monotonic.next_slot,
            d1.monotonic.next_slot + LANES as i64,
            "rank {} entry {entry}: the failed wave reserved one ring row per lane",
            outcome.rank
        );
        assert_eq!(
            d2.monotonic.generations,
            advance(&d1.monotonic.generations),
            "rank {} entry {entry}: one state-row epoch per admitted slot",
            outcome.rank
        );
        assert_eq!(
            d2.monotonic.last_admitted_epoch,
            advance(&d1.monotonic.last_admitted_epoch),
            "rank {} entry {entry}: one last-admitted witness per admitted slot",
            outcome.rank
        );
        assert_eq!(
            d2.monotonic.gate_generation,
            d1.monotonic.gate_generation + entry,
            "rank {} entry {entry}: entries 1..={entry} each closed one generation",
            outcome.rank
        );
        // The gauges a leak would move, named on their own for a readable
        // failure even when the digest already differs.
        if let Some(pages) = &d2.state.pages {
            assert_eq!(
                pages.in_use, 0,
                "rank {}: no page stayed leased",
                outcome.rank
            );
            assert_eq!(
                pages.free.len(),
                pages.capacity,
                "rank {}: every page is free again",
                outcome.rank
            );
        }
        assert!(
            d2.state.snapshot_rows.reserved.is_empty(),
            "rank {}: no snapshot row stayed reserved",
            outcome.rank
        );
        assert_eq!(
            d2.state.leases.open_tickets, 0,
            "rank {}: no prefix ticket stayed open",
            outcome.rank
        );
        assert!(
            d2.state.leases.cached.is_empty(),
            "rank {}: no cached prefix lease survived the failed wave",
            outcome.rank
        );
    }
}

/// The world-state proof. Measure the number of gated entries an unfailed wave
/// 2 makes, then fail each one of them in turn on two different ranks: every
/// lane 503s, the world survives with identical ownership, and wave 3's bodies
/// and relative gate transcript equal a control world that never failed.
#[test]
fn a_wave_scoped_gate_failure_restores_the_world_and_the_next_wave_serves() {
    let _serial = fuzz_gate_serial();
    let started = std::time::Instant::now();
    // The unfailed control measures N: the gated entries of a wave that makes
    // the same votes and the same decode launches as the failed one.
    let unfailed = run_scenario(&[WAVE_1, WAVE_2], None);
    assert_eq!(
        unfailed.world.abort_reason(),
        None,
        "the control world must serve both waves"
    );
    for outcome in &unfailed.outcomes {
        assert!(
            outcome.waves.iter().all(|wave| wave.failure.is_none()),
            "rank {}: the control must not fail",
            outcome.rank
        );
        for wave in &outcome.waves {
            for reply in &wave.replies {
                assert_eq!(
                    reply_status(reply),
                    "HTTP/1.1 200 OK",
                    "rank {} wave {}: {reply}",
                    outcome.rank,
                    wave.wave
                );
            }
        }
    }
    let wave2: Vec<Vec<(u64, u64, String)>> = unfailed
        .outcomes
        .iter()
        .map(|outcome| relative_transcript(outcome, WAVE_2))
        .collect();
    let entries = wave2[0].len();
    assert!(
        entries >= 4,
        "the controlled wave must gate votes and launches: {wave2:?}"
    );
    for (rank, transcript) in wave2.iter().enumerate() {
        assert_eq!(
            transcript, &wave2[0],
            "rank {rank}: every rank of the control gates the same wave-2 entries"
        );
    }
    // A control that ran the same wave 1 and then wave 3, never failing: its
    // wave 3 is the next wave's reference.
    let reference = run_scenario(&[WAVE_1, WAVE_3], None);
    assert_eq!(reference.world.abort_reason(), None);
    let reference_wave3: Vec<(Vec<serde_json::Value>, Vec<(u64, u64, String)>)> = reference
        .outcomes
        .iter()
        .map(|outcome| {
            assert!(
                outcome.waves.iter().all(|wave| wave.failure.is_none()),
                "rank {}: the reference must not fail",
                outcome.rank
            );
            (
                outcome.waves[1]
                    .replies
                    .iter()
                    .map(|reply| stable_answer(reply))
                    .collect(),
                relative_transcript(outcome, WAVE_3),
            )
        })
        .collect();
    for (rank, (bodies, transcript)) in reference_wave3.iter().enumerate() {
        assert_eq!(
            bodies.len(),
            LANES,
            "rank {rank}: one answer per reference lane"
        );
        assert_eq!(
            transcript.len(),
            entries,
            "rank {rank}: the reference wave gates the same count the failed wave would"
        );
    }

    for rank in [0usize, 3] {
        for entry in 1..=entries as u64 {
            let run = run_scenario(
                &[WAVE_1, WAVE_2, WAVE_3],
                Some((
                    rank,
                    GateSkew {
                        wave: WAVE_2,
                        entry,
                    },
                )),
            );
            assert_failed_wave(rank, entry, &run);
            // Wave 3 must be the reference world's wave: same answer bodies
            // (minus the clock and ring-cursor fields) and the same gate
            // transcript relative to the wave's first entry.
            for outcome in &run.outcomes {
                let wave3 = &outcome.waves[2];
                assert_eq!(wave3.wave, WAVE_3);
                let (reference_bodies, reference_transcript) = &reference_wave3[outcome.rank];
                let bodies: Vec<serde_json::Value> = wave3
                    .replies
                    .iter()
                    .map(|reply| stable_answer(reply))
                    .collect();
                assert_eq!(
                    &bodies, reference_bodies,
                    "rank {} entry {entry}: the next wave's answers must equal the control's",
                    outcome.rank
                );
                assert_eq!(
                    relative_transcript(outcome, WAVE_3),
                    *reference_transcript,
                    "rank {} entry {entry}: the next wave's gate transcript must equal the control's",
                    outcome.rank
                );
            }
        }
    }
    eprintln!(
        "[ survive wave ] swept gated entries 1..={entries} on ranks [0, 3] in {:?}",
        started.elapsed()
    );
}

/// The vote-agreed cohort refusal (PR-B): every rank refuses the same cohort
/// before any lane launches, but the rank-local *body* names a different cause
/// (`PageLeaseBusy` on ranks 0/2, `SnapshotCapacity` on 1/3). The ranks record
/// the wave, the world stays up, a request outside the wave never sees the
/// failure, and wave 3's answers and relative gate transcript equal a control
/// world that never failed.
///
/// This is the case the front's `Differs` branch used to abort on: the record
/// is what lets it answer only this wave with `503 rank_world_wave_failed`.
#[test]
fn a_vote_agreed_cohort_refusal_records_its_wave_and_the_next_wave_is_the_control() {
    let _serial = fuzz_gate_serial();
    let refusals = [
        (0, WAVE_2, ForcedAdmissionRefusal::PageLeaseBusy),
        (1, WAVE_2, ForcedAdmissionRefusal::SnapshotCapacity),
        (2, WAVE_2, ForcedAdmissionRefusal::PageLeaseBusy),
        (3, WAVE_2, ForcedAdmissionRefusal::SnapshotCapacity),
    ];
    let run = run_scenario_with(&[WAVE_1, WAVE_2, WAVE_3], None, &refusals);
    assert_eq!(
        run.world.abort_reason(),
        None,
        "a vote-agreed cohort refusal is a wave failure, not a world abort"
    );
    let reason = run
        .world
        .wave_failure(WAVE_2)
        .expect("the rank writes a record for the refused wave");
    assert!(
        reason.contains("page") || reason.contains("snapshot"),
        "the record names a rank-local refusal cause: {reason}"
    );
    assert!(!run.world.gate().is_aborted(), "the gate stays open");
    assert!(
        !run.world.plan_aborted(),
        "the step board stays usable for the next wave"
    );

    let mut rank_bodies = Vec::new();
    for outcome in &run.outcomes {
        let expected = match outcome.rank {
            0 | 2 => "page_lease_busy",
            _ => "snapshot_capacity",
        };
        let failed = &outcome.waves[1];
        assert_eq!(failed.wave, WAVE_2);
        let failure = failed
            .failure
            .as_ref()
            .unwrap_or_else(|| panic!("rank {}: wave 2 must refuse the cohort", outcome.rank));
        assert!(
            !failure.aborts_world,
            "rank {}: a vote-agreed refusal must not fail the world: {}",
            outcome.rank, failure.text
        );
        assert!(
            !failure.wave_scoped,
            "rank {}: this is a lane refusal, not a gate entry failure: {}",
            outcome.rank, failure.text
        );
        assert_eq!(failed.replies.len(), LANES);
        for reply in &failed.replies {
            assert_eq!(
                reply_status(reply),
                "HTTP/1.1 503 Service Unavailable",
                "rank {} wave 2: {reply}",
                outcome.rank
            );
            let body = json_body(reply);
            assert_eq!(
                body["error"]["code"], expected,
                "rank {} wave 2 refusal: {reply}",
                outcome.rank
            );
        }
        rank_bodies.push(failed.replies[0].clone());
        // A request outside the failed wave is served on this rank.
        let health = failed
            .health
            .as_ref()
            .expect("the failed wave's rank answered /health");
        assert_eq!(
            reply_status(health),
            "HTTP/1.1 200 OK",
            "rank {}: an outside request must not observe the failed wave: {health}",
            outcome.rank
        );
        let health = json_body(health);
        assert!(
            health.get("error").is_none(),
            "rank {}: /health must not carry the wave failure: {health}",
            outcome.rank
        );
        // The failed wave left no world-owned resource behind.
        let before = &outcome.steps[0];
        let after = &outcome.steps[1];
        assert_eq!(
            after.state, before.state,
            "rank {}: the refused wave left world-owned state behind\nbefore: {:?}\nafter: {:?}",
            outcome.rank, before.state, after.state
        );
        assert_eq!(
            after.monotonic.next_slot, before.monotonic.next_slot,
            "rank {}: a refusal before admission reserves no snapshot row",
            outcome.rank
        );
        assert_eq!(
            after.monotonic.generations, before.monotonic.generations,
            "rank {}: a refusal before admission issues no state-row epoch",
            outcome.rank
        );
        assert_eq!(
            after.monotonic.last_admitted_epoch, before.monotonic.last_admitted_epoch,
            "rank {}: a refusal before admission records no last-admitted epoch",
            outcome.rank
        );
        assert_eq!(
            after.monotonic.gate_generation,
            before.monotonic.gate_generation + 1,
            "rank {}: the refused cohort takes exactly its one gate vote",
            outcome.rank
        );
        // Wave 3 serves after the record (the front would have answered wave 2
        // and the next wave is a fresh round).
        let wave3 = &outcome.waves[2];
        assert!(
            wave3.failure.is_none(),
            "rank {}: wave 3 must serve: {}",
            outcome.rank,
            wave3.failure.as_ref().map_or("", |failure| &failure.text)
        );
        for reply in &wave3.replies {
            assert_eq!(
                reply_status(reply),
                "HTTP/1.1 200 OK",
                "rank {} wave 3: {reply}",
                outcome.rank
            );
        }
    }
    // The ranks really produced different bodies; without the record this is
    // exactly the difference the front aborted the world on.
    assert!(
        rank_bodies[0].contains("page_lease_busy"),
        "{}",
        rank_bodies[0]
    );
    assert!(
        rank_bodies[1].contains("snapshot_capacity"),
        "{}",
        rank_bodies[1]
    );
    assert_ne!(
        reply_body(&rank_bodies[0]),
        reply_body(&rank_bodies[1]),
        "the two ranks' refusal bodies must differ for this to be the PR-B case"
    );

    // The reference world never fails wave 2; its wave 3 is the control.
    let reference = run_scenario(&[WAVE_1, WAVE_3], None);
    assert_eq!(reference.world.abort_reason(), None);
    let reference_wave3: Vec<(Vec<serde_json::Value>, Vec<(u64, u64, String)>)> = reference
        .outcomes
        .iter()
        .map(|outcome| {
            assert!(
                outcome.waves.iter().all(|wave| wave.failure.is_none()),
                "rank {}: the reference must not fail",
                outcome.rank
            );
            (
                outcome.waves[1]
                    .replies
                    .iter()
                    .map(|reply| stable_answer(reply))
                    .collect(),
                relative_transcript(outcome, WAVE_3),
            )
        })
        .collect();
    for outcome in &run.outcomes {
        let wave3 = &outcome.waves[2];
        let (reference_bodies, reference_transcript) = &reference_wave3[outcome.rank];
        let bodies: Vec<serde_json::Value> = wave3
            .replies
            .iter()
            .map(|reply| stable_answer(reply))
            .collect();
        assert_eq!(
            &bodies, reference_bodies,
            "rank {}: the next wave's answers must equal the never-failed control",
            outcome.rank
        );
        assert_eq!(
            relative_transcript(outcome, WAVE_3),
            *reference_transcript,
            "rank {}: the next wave's gate transcript must equal the never-failed control",
            outcome.rank
        );
    }
    // The record is retired explicitly in the rank-side test: the front's own
    // guard does this in production (world_proxy tests cover it), and a
    // forgotten id must not suppress anything later.
    run.world.forget_wave(WAVE_2);
    assert_eq!(run.world.wave_failure(WAVE_2), None);
}

/// The join cohort announced while a wave runs. Its original wave fails before
/// any boundary adopts it, so the ranks must promote it to the next initial
/// wave and serve it under this same id.
const JOIN_WAVE: u64 = 4;

/// One rank's outcome in the rehome harness: the failed wave, the join that
/// was written into it, and the world state at the three ownership seams.
struct RehomeRank {
    rank: usize,
    failure: Option<WaveFailure>,
    wave2_replies: Vec<String>,
    /// Whether the failed wave promoted the announced join. The main test
    /// asserts this after every rank joined, so a reverted failure cannot
    /// leave three peers blocked at a barrier.
    promoted_join: bool,
    /// The refusals the pre-fix path would have written to the front
    /// (`500 admission_boundary_stale`), named in the promotion assertion.
    refusals: Vec<Option<String>>,
    next_initial: Option<(u64, usize)>,
    join_failure: Option<String>,
    join_replies: Vec<String>,
    after_wave1: WorldState,
    /// `Some` only in the failed world: the state after the failed wave left,
    /// measured after promotion (so no join is still announced).
    after_failure: Option<WorldState>,
    after_join: WorldState,
    log: Vec<(u64, u64, String)>,
}

struct RehomeRun {
    world: Arc<crate::rank_group::RankWorld>,
    outcomes: Vec<RehomeRank>,
}

/// Turn a front row into the rank's queued job exactly as the poll front would:
/// the wave tag is the front's, the arrival stamp survives.
fn tagged_job(row: BatchRow, wave: u64, lane: usize, lanes: usize) -> Job {
    Job {
        stream: row.stream,
        request: Some((row.method, row.path, row.body, row.headers)),
        enqueued_at: row.enqueued_at,
        wave: Some(WaveTag {
            id: wave,
            lane,
            lanes,
        }),
        wave_checked: true,
        permit: None,
    }
}

fn batch_row_of(job: Job) -> Option<BatchRow> {
    let Job {
        stream,
        request,
        enqueued_at,
        ..
    } = job;
    let (method, path, body, headers) = request?;
    Some(BatchRow {
        stream,
        method,
        path,
        body,
        headers,
        enqueued_at,
    })
}

/// Drive the four-rank rehome harness.
///
/// `failed` runs waves 1 and 2, announces the join cohort while wave 2 runs
/// (the world has a live lane on every rank, exactly the state the front
/// classifies as a join), fails wave 2 at its first gated entry, then lets
/// every rank promote and serve the cohort. `failed == false` is the control:
/// wave 1, then the same cohort as an explicit initial wave, under the same id
/// and request stamps.
fn run_rehome_scenario(failed: bool) -> RehomeRun {
    let world = scenario_world();
    let (tokenizer, _) = replay_tokenizer();
    let tokens = text_tokens(&tokenizer, "AB");
    world
        .admission()
        .announce_initial(WAVE_1, LANES, &[false; LANES])
        .expect("wave 1 initial announcement");
    let start = Arc::new(Barrier::new(RANKS));
    let left_wave1 = Arc::new(Barrier::new(RANKS));
    let entered_wave2 = Arc::new(Barrier::new(RANKS));
    let join_announced = Arc::new(Barrier::new(RANKS));
    let wave2_failed = Arc::new(Barrier::new(RANKS));
    let wave2_left = Arc::new(Barrier::new(RANKS));
    let finished = Arc::new(Barrier::new(RANKS));
    let outcomes: Vec<RehomeRank> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = Arc::clone(&world);
                let tokens = tokens.clone();
                let start = Arc::clone(&start);
                let left_wave1 = Arc::clone(&left_wave1);
                let entered_wave2 = Arc::clone(&entered_wave2);
                let join_announced = Arc::clone(&join_announced);
                let wave2_failed = Arc::clone(&wave2_failed);
                let wave2_left = Arc::clone(&wave2_left);
                let finished = Arc::clone(&finished);
                scope.spawn(move || {
                    let log: LaunchLog = Arc::new(Mutex::new(Vec::new()));
                    let hooks = scenario_hooks(&world, rank, &log);
                    with_hooks(hooks, || {
                        let mut serving = scenario_serving(rank, &world, &tokens);
                        let admission = world.admission();
                        let (_work_tx, work) = std::sync::mpsc::channel::<Job>();
                        let mut queue = crate::admission::Queue::new();
                        start.wait();

                        // Wave 1: the world is already settled before it.
                        admission
                            .enter_wave(rank, WAVE_1)
                            .expect("rank enters wave 1");
                        serving.begin_wave(WAVE_1);
                        let (rows, _clients) = scenario_rows(WAVE_1);
                        let ctx = WaveAdmissionContext {
                            admission: &admission,
                            rank,
                            wave: WAVE_1,
                        };
                        serving
                            .handle_batch(rows, &work, &mut queue, Some(&ctx))
                            .unwrap_or_else(|failure| {
                                let error = match failure {
                                    BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
                                };
                                panic!("rank {rank}: wave 1 failed: {error:#}");
                            });
                        let after_wave1 = WorldState::capture(&serving, &world);
                        admission
                            .leave_wave(rank, WAVE_1)
                            .expect("rank leaves wave 1");
                        left_wave1.wait();

                        if !failed {
                            // Control: the same cohort is an explicit initial
                            // wave. Rank 0 announces it; every rank enters.
                            if rank == 0 {
                                admission
                                    .announce_initial(JOIN_WAVE, LANES, &[false; LANES])
                                    .expect("control join announcement");
                            }
                            admission
                                .enter_wave(rank, JOIN_WAVE)
                                .expect("control rank enters the join wave");
                            serving.begin_wave(JOIN_WAVE);
                            let (rows, clients) = scenario_rows(JOIN_WAVE);
                            let ctx = WaveAdmissionContext {
                                admission: &admission,
                                rank,
                                wave: JOIN_WAVE,
                            };
                            serving
                                .handle_batch(rows, &work, &mut queue, Some(&ctx))
                                .unwrap_or_else(|failure| {
                                    let error = match failure {
                                        BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
                                    };
                                    panic!("rank {rank}: control join failed: {error:#}");
                                });
                            let join_replies = clients.into_iter().map(read_reply).collect();
                            admission
                                .leave_wave(rank, JOIN_WAVE)
                                .expect("control rank leaves the join wave");
                            let after_join = WorldState::capture(&serving, &world);
                            finished.wait();
                            let log = log.lock().map(|log| log.clone()).unwrap_or_default();
                            return RehomeRank {
                                rank,
                                failure: None,
                                wave2_replies: Vec::new(),
                                promoted_join: true,
                                refusals: Vec::new(),
                                next_initial: Some((JOIN_WAVE, LANES)),
                                join_failure: None,
                                join_replies,
                                after_wave1,
                                after_failure: None,
                                after_join,
                                log,
                            };
                        }

                        // Wave 2. Rank 0 announces it once every peer left
                        // wave 1; every rank then enters.
                        if rank == 0 {
                            admission
                                .announce_initial(WAVE_2, LANES, &[false; LANES])
                                .expect("wave 2 initial announcement");
                        }
                        admission
                            .enter_wave(rank, WAVE_2)
                            .expect("rank enters wave 2");
                        entered_wave2.wait();
                        // The world-side protocol is the front's: every rank
                        // advertises a live lane, so the cohort arriving now is
                        // a join. `announce_cohort` classifies and records it.
                        if rank == 0 {
                            for other in 0..RANKS {
                                admission.set_live(other, 1);
                            }
                            assert_eq!(
                                admission
                                    .announce_cohort(JOIN_WAVE, LANES, &[false; LANES])
                                    .expect("the join cohort announces"),
                                crate::continuous::CohortKind::Join,
                                "a cohort announced while every rank runs is a join"
                            );
                        }
                        join_announced.wait();
                        // The front writes every lane to every rank before it
                        // reads any response. The lanes wait in this rank's
                        // admission queue; wave 2 fails before a boundary can
                        // pull them into `held`.
                        let (join_rows, join_clients) = scenario_rows(JOIN_WAVE);
                        for (lane, row) in join_rows.into_iter().enumerate() {
                            queue.push(row.enqueued_at, tagged_job(row, JOIN_WAVE, lane, LANES));
                        }
                        // Fail wave 2 at its first gated entry: a wave-scoped
                        // shape/identity failure no rank can adopt a join
                        // through.
                        serving.arm_gate_skew((rank == 0).then_some(GateSkew {
                            wave: WAVE_2,
                            entry: 1,
                        }));
                        serving.begin_wave(WAVE_2);
                        let (rows, clients) = scenario_rows(WAVE_2);
                        let ctx = WaveAdmissionContext {
                            admission: &admission,
                            rank,
                            wave: WAVE_2,
                        };
                        let outcome = serving.handle_batch(rows, &work, &mut queue, Some(&ctx));
                        let failure = outcome.as_ref().err().map(classify_failure);
                        let wave2_replies = clients.into_iter().map(read_reply).collect();
                        wave2_failed.wait();
                        // The dispatch loop's non-aborting failure branch.
                        let promoted =
                            admission.promote_pending_joins(crate::serve::WAVE_ENDED_JOIN_REASON);
                        let promoted_join = promoted.contains(&JOIN_WAVE);
                        // The pre-fix path cancelled and refused these lanes;
                        // the front maps any refusal to one typed 500. Record
                        // them for the post-join assertion so a reverted fix
                        // reports what the client got instead of deadlocking
                        // peers at the next barrier.
                        let refusals: Vec<Option<String>> = (0..LANES)
                            .map(|lane| {
                                admission.refusal(crate::continuous::LaneKey::new(JOIN_WAVE, lane))
                            })
                            .collect();
                        admission.leave_wave(rank, WAVE_2).unwrap_or_else(|error| {
                            panic!("rank {rank}: wave 2 does not leave: {error}")
                        });
                        let after_failure = WorldState::capture(&serving, &world);
                        wave2_left.wait();
                        // Next dispatch: the preferred initial is the promoted
                        // cohort, under its original wave id.
                        let next = admission.next_initial();
                        let mut join_failure = None;
                        if next == Some((JOIN_WAVE, LANES)) {
                            let wave = take_queued_wave_preferred(&mut queue, next)
                                .expect("a preferred wave is queued");
                            let jobs = match wave {
                                QueuedWave::Complete { tag, jobs, .. } => {
                                    debug_assert_eq!(tag.id, JOIN_WAVE);
                                    jobs
                                }
                                other => {
                                    join_failure = Some(format!(
                                        "rank {rank}: expected the complete join, got {other:?}"
                                    ));
                                    Vec::new()
                                }
                            };
                            let mut batch = Vec::with_capacity(jobs.len());
                            for job in jobs {
                                if let Some(tag) = job.wave {
                                    if admission.is_canceled(crate::continuous::LaneKey::new(
                                        tag.id, tag.lane,
                                    )) {
                                        drop(job.stream);
                                        continue;
                                    }
                                }
                                batch.extend(batch_row_of(job));
                            }
                            if batch.len() != LANES {
                                join_failure = Some(format!(
                                    "rank {rank}: every promoted lane is served, got {}",
                                    batch.len()
                                ));
                            }
                            if join_failure.is_none() {
                                if let Err(error) = admission.enter_wave(rank, JOIN_WAVE) {
                                    join_failure =
                                        Some(format!("rank {rank}: enter promoted: {error}"));
                                } else {
                                    serving.arm_gate_skew(None);
                                    serving.begin_wave(JOIN_WAVE);
                                    let ctx = WaveAdmissionContext {
                                        admission: &admission,
                                        rank,
                                        wave: JOIN_WAVE,
                                    };
                                    if let Err(failure) =
                                        serving.handle_batch(batch, &work, &mut queue, Some(&ctx))
                                    {
                                        let error = match failure {
                                            BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
                                        };
                                        join_failure = Some(format!(
                                            "rank {rank}: the promoted join failed: {error:#}"
                                        ));
                                    }
                                    if let Err(error) = admission.leave_wave(rank, JOIN_WAVE) {
                                        join_failure =
                                            Some(format!("rank {rank}: leave promoted: {error}"));
                                    }
                                }
                            } else {
                                drop(batch);
                            }
                        } else {
                            // The pre-fix path cancelled the cohort; the rank's
                            // dispatch would drop each queued stream without an
                            // answer after the front's typed 500.
                            if let Some(QueuedWave::Complete { jobs, .. }) =
                                take_queued_wave_preferred(&mut queue, None)
                            {
                                for job in jobs {
                                    drop(job.stream);
                                }
                            }
                        }
                        let join_replies: Vec<String> =
                            join_clients.into_iter().map(read_reply).collect();
                        let after_join = WorldState::capture(&serving, &world);
                        finished.wait();
                        let log = log.lock().map(|log| log.clone()).unwrap_or_default();
                        RehomeRank {
                            rank,
                            failure,
                            wave2_replies,
                            promoted_join,
                            refusals,
                            next_initial: next,
                            join_failure,
                            join_replies,
                            after_wave1,
                            after_failure: Some(after_failure),
                            after_join,
                            log,
                        }
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    });
    RehomeRun { world, outcomes }
}

/// #998 item 5. A wave fails wave-scoped while a join cohort is announced but
/// no rank adopted it. The join must not receive the failed wave's answer: it
/// becomes the next initial wave, under the same id, and the next wave must be
/// bit-identical to a never-failed world's.
#[test]
fn a_failed_wave_serves_its_announced_join_as_the_next_initial_wave() {
    let _serial = fuzz_gate_serial();
    let failed = run_rehome_scenario(true);
    let control = run_rehome_scenario(false);
    assert_eq!(
        failed.world.abort_reason(),
        None,
        "a wave-scoped failure must not abort the world"
    );
    assert_eq!(
        control.world.abort_reason(),
        None,
        "the control world must serve"
    );
    let reference: Vec<(Vec<serde_json::Value>, Vec<(u64, u64, String)>)> = control
        .outcomes
        .iter()
        .map(|outcome| {
            (
                outcome
                    .join_replies
                    .iter()
                    .map(|reply| stable_answer(reply))
                    .collect(),
                relative_transcript_of(&outcome.log, JOIN_WAVE),
            )
        })
        .collect();
    for outcome in &failed.outcomes {
        let rank = outcome.rank;
        let failure = outcome
            .failure
            .as_ref()
            .unwrap_or_else(|| panic!("rank {rank}: wave 2 must fail"));
        assert!(
            failure.wave_scoped,
            "rank {rank}: wave 2 must fail only its wave: {}",
            failure.text
        );
        assert!(
            !failure.aborts_world,
            "rank {rank}: wave 2 must not fail the world: {}",
            failure.text
        );
        for reply in &outcome.wave2_replies {
            assert_eq!(
                reply_status(reply),
                "HTTP/1.1 503 Service Unavailable",
                "rank {rank}: the failing wave is answered typed: {reply}"
            );
            assert_eq!(
                json_body(reply)["error"]["code"],
                "launch_gate_wave_failed",
                "rank {rank}: {reply}"
            );
        }
        assert!(
            outcome.wave2_replies.iter().all(|reply| !reply.is_empty()),
            "rank {rank}: every wave-2 lane is answered"
        );
        assert!(
            outcome.promoted_join,
            "rank {rank}: the announced join must be promoted, got refusal {:?}; the pre-fix \
             path answers 500 admission_boundary_stale with that reason",
            outcome.refusals
        );
        assert_eq!(
            outcome.next_initial,
            Some((JOIN_WAVE, LANES)),
            "rank {rank}: the promoted cohort is the next initial wave under its own id"
        );
        assert_eq!(
            outcome.join_failure, None,
            "rank {rank}: the promoted join must not fail"
        );
        // The invariant: a request outside the failed wave never observes its
        // failure. The promoted cohort's answers are 200 and its own bodies.
        assert_eq!(
            outcome.join_replies.len(),
            LANES,
            "rank {rank}: every announced join lane is answered"
        );
        for reply in &outcome.join_replies {
            assert_eq!(
                reply_status(reply),
                "HTTP/1.1 200 OK",
                "rank {rank}: the promoted join must be served, not failed: {reply:?}"
            );
            assert!(
                !reply.contains("launch_gate_wave_failed"),
                "rank {rank}: the failed wave's answer leaked into the next wave: {reply}"
            );
        }
        // The failed wave released every row it admitted: the world-owned
        // state after the failure equals the pre-wave digest. Only the ring
        // cursor and epoch counters move (excluded from the digest).
        assert_eq!(
            outcome.after_failure.as_ref(),
            Some(&outcome.after_wave1),
            "rank {rank}: the failed wave left world-owned state behind\n\
             wave 1: {:?}\nafter failure: {:?}",
            outcome.after_wave1,
            outcome.after_failure
        );
        // The next wave is bit-identical to the control's: same bodies (minus
        // the clock and ring-cursor fields) and the same relative gate
        // transcript.
        let (reference_bodies, reference_transcript) = &reference[rank];
        let bodies: Vec<serde_json::Value> = outcome
            .join_replies
            .iter()
            .map(|reply| stable_answer(reply))
            .collect();
        assert_eq!(
            &bodies, reference_bodies,
            "rank {rank}: the promoted join's answers must equal the never-failed world's"
        );
        assert_eq!(
            relative_transcript_of(&outcome.log, JOIN_WAVE),
            *reference_transcript,
            "rank {rank}: the promoted wave's gate transcript must equal the never-failed world's"
        );
        // The world state after the next wave equals the control's, and every
        // rank reports the same digest.
        assert_eq!(
            outcome.after_join, control.outcomes[rank].after_join,
            "rank {rank}: the next wave left a different world state than the control"
        );
        assert_eq!(
            outcome.after_join, failed.outcomes[0].after_join,
            "rank {rank}: every rank's WorldState digest must agree"
        );
    }
}
