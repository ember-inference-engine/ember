//! DEGRADE FUZZ: random wave schedules over four ranks, one rank's installed
//! exact decode decision replaced by the world's all-dense work.
//!
//! Each seed draws a lane schedule (`2..=32` lanes, three to seven waves,
//! joiners at waves 1/2, retirements at waves 3+), submits one real boundary
//! plan per wave, and then drives four real [`Serving::decode_step_ready`]
//! ranks over one real [`crate::rank_group::RankWorld`]. On the arm wave one
//! chosen rank's installed `wide_round`/`legacy_round` is rewritten in place to
//! the all-dense work for the same lanes; the other three ranks keep the
//! world's speculative decision.
//!
//! Two heads are acceptable, and the harness names which one it ran:
//!
//! * a head with the pre-staging agreement degrades every rank onto the dense
//!   step and the world continues (the candidate must reproduce a separate
//!   all-dense control's tokens, positions and dense launch cover);
//! * a head without it must fail closed: all four ranks return a typed error
//!   and no rank gates a speculative graph after the divergence;
//! * a head whose scripted CPU replay consumes the step before
//!   `wide_round`/`legacy_round` are read cannot observe the arm at all. The
//!   sweep reports those seeds as `unexercised` and still requires the
//!   candidate to match the control, so the arm on such a head is a no-op
//!   rather than a silent pass.
//!
//! A mixed result, a divergence that only one rank survives, or a candidate
//! whose tokens/cover differ from the control is a mismatch.
//!
//! The sweep is ignored by default. Run one shard with:
//!
//! ```text
//! DEGRADE_SEEDS=0:499 cargo test -p ember-cli --bin ember degrade_fuzz_sweep \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The new file never names a symbol that exists only on the agreement head:
//! the installed `Serving` decisions and `decode_step_ready` are the production
//! surface on every base.

use super::*;
use crate::mtp_serve::RoundKind;
use crate::serve::mtp::{CohortGroup, CohortKind, LegacyKind};
use crate::serve::sim4::{with_hooks, Hooks};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The catalog the fuzzer prices against. The checked-in gb202 manifest
/// predates the ML8 packed catalogue, so the replay installs the graph names
/// the mask cells run, on the fixture's bindings.
const FUZZ_GRAPHS: [&str; 9] = [
    "speculative8x1",
    "speculative16x1",
    "packed-speculative1x8-drafts7-tokens8",
    "packed-speculative2x8-drafts7-tokens9",
    "packed-speculative4x8-drafts7-tokens25",
    "packed-speculative8x8-drafts7-tokens50",
    "packed-speculative16x8-drafts7-tokens61",
    "packed-speculative4x4-drafts3-tokens16",
    "packed-speculative2x4-drafts3-tokens8",
];

/// The lane-count draws. They straddle 4, 8 and 16 in both directions as the
/// schedule joins and retires lanes.
const LANE_DRAWS: [usize; 11] = [2, 3, 4, 5, 8, 12, 15, 16, 17, 24, 32];

/// A hard cap so a join cannot walk past the widest batch.
const MAX_LANES: usize = 32;

/// A desync is typed at once, so a generous deadline costs nothing on the
/// agreeing path; the ticket fixes it at five seconds.
const GATE_TIMEOUT: Duration = Duration::from_secs(5);

/// SplitMix64: a seed is reproducible from this state alone.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn range(&mut self, low: usize, high: usize) -> usize {
        low + self.below(high.saturating_sub(low).saturating_add(1))
    }
}

/// One lane the schedule can put in a wave. Every rank reads the same record,
/// so the frontier's dense inputs agree unless the injected decision differs.
#[derive(Clone, Copy, Debug)]
struct LaneSpec {
    slot: i64,
    prompt: usize,
    budget: usize,
    join_at: usize,
    retire_at: Option<usize>,
}

/// One seed's complete schedule, including the arm wave and the one rank that
/// takes the all-dense decision.
#[derive(Clone, Debug)]
struct Schedule {
    seed: u64,
    lanes: Vec<LaneSpec>,
    waves: usize,
    arm_wave: usize,
    arm_rank: usize,
}

fn schedule_for(seed: u64) -> Schedule {
    let mut rng = Rng::new(seed);
    // Three to seven boundary waves, and never arm the last one: the wave after
    // the arm is the follow-up that proves the world continues.
    let waves = rng.range(3, 7);
    let arm_wave = rng.range(0, waves - 2);
    let arm_rank = rng.below(4);
    let mut lanes = Vec::new();
    let mut next_slot = 0i64;
    let mut live = LANE_DRAWS[rng.below(LANE_DRAWS.len())];
    for _ in 0..live {
        lanes.push(fresh_lane(&mut rng, &mut next_slot, 0));
    }
    // A few lanes join at waves 1 and 2.
    for join_wave in [1usize, 2] {
        if join_wave >= waves {
            break;
        }
        let joins = rng.range(0, 2).min(MAX_LANES.saturating_sub(live));
        for _ in 0..joins {
            live += 1;
            lanes.push(fresh_lane(&mut rng, &mut next_slot, join_wave));
        }
    }
    // A few lanes finish at waves 3+, never leaving fewer than two.
    for finish_wave in 3..waves {
        let removable: Vec<usize> = lanes
            .iter()
            .enumerate()
            .filter(|(_, lane)| lane.join_at < finish_wave && lane.retire_at.is_none())
            .map(|(index, _)| index)
            .collect();
        let finishes = rng
            .below(3)
            .min(live.saturating_sub(2))
            .min(removable.len());
        let mut picked: Vec<usize> = Vec::new();
        while picked.len() < finishes {
            let at = removable[rng.below(removable.len())];
            if !picked.contains(&at) {
                picked.push(at);
            }
        }
        for at in picked {
            lanes[at].retire_at = Some(finish_wave);
            live -= 1;
        }
    }
    Schedule {
        seed,
        lanes,
        waves,
        arm_wave,
        arm_rank,
    }
}

fn fresh_lane(rng: &mut Rng, next_slot: &mut i64, join_at: usize) -> LaneSpec {
    let slot = *next_slot;
    *next_slot += 1;
    LaneSpec {
        slot,
        prompt: rng.range(8, 48),
        // Every schedule is at most seven steps; a finish is an explicit
        // client retirement, never a budget accident.
        budget: rng.range(256, 512),
        join_at,
        retire_at: None,
    }
}

/// The catalog the replay prices: the fixture's bindings under the ML8 graph
/// names. Built once per run; every rank clones it.
fn fuzz_catalog() -> crate::mtp_serve::SpeculativeCatalog {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = FUZZ_GRAPHS
        .iter()
        .map(|name| crate::mtp_serve::NamedSpecGraph {
            name: (*name).to_string(),
            graph: ember_core::mtp::SpecGraph::from_name(name).expect("a graph name"),
            device_prefix: name.starts_with("packed-"),
            ..template.clone()
        })
        .collect();
    catalog
}

fn fuzz_policy(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> crate::mtp_serve::VerificationPolicy {
    crate::mtp_serve::VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: 128,
        ..mtp_seam_policy(catalog)
    }
}

/// One deterministic cost table shared by every rank. The arm is the fuzzer's
/// only rank-local divergence; the timing tables must not add another.
fn fuzz_costs(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> (
    crate::mtp_serve::RoundCosts,
    crate::mtp_serve::DenseFallbackPolicy,
) {
    let mut round = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    for named in catalog.graphs() {
        // The reference's width-one rung is deliberately slower, so the
        // planner prices real packed verification shapes where it can.
        let micros = if named.graph.width == 1 {
            1_000_000
        } else {
            1_000
        };
        for _ in 0..crate::mtp_serve::ROUND_COST_MIN_SAMPLES {
            round.observe(&named.name, micros, named.graph.batch, RoundKind::Steady);
        }
    }
    let mut dense = crate::mtp_serve::DenseFallbackPolicy {
        cohort_mask_limit: usize::MAX,
        ..Default::default()
    };
    for lanes in [1usize, 2, 4, 8, 12, 16, 24, 32] {
        dense.observe_dense(lanes, 5_000, RoundKind::Steady);
        dense.observe_spec(lanes, 8, 2_000, RoundKind::Steady);
    }
    (round, dense)
}

fn fuzz_lane(conn: &RankConn, spec: &LaneSpec) -> Live {
    let (host, _device) = mtp_seam_lane(7, spec.prompt, 41, spec.budget, 512);
    let mut live = test_live(conn.lane());
    live.sink.set_slot(spec.slot);
    live.slot = spec.slot;
    live.ids = vec![1; spec.prompt].into();
    live.budget = spec.budget as u32;
    live.out = host.lane.text.clone();
    live.pending = host.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = host.lane.generated;
    // The dense-input row carries the request generation from `resume`, while
    // the intent's rows carry the sidecar's; the agreement compares the two.
    live.resume.generation = host.lane.generation;
    live.steps = 0;
    live.streaming = false;
    live.mtp = Some(host);
    live.state_arm = StateArm::Speculative;
    live
}

/// The four-rank serving fixture. The checked-in gb202 manifest names the dense
/// decode ladder; the fuzz catalogue names the speculative shapes.
fn fuzz_serving(
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
    round_costs: &crate::mtp_serve::RoundCosts,
    dense_costs: &crate::mtp_serve::DenseFallbackPolicy,
) -> Serving {
    let manifest = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = fuzz_policy(catalog);
    serving.mtp_costs = dense_costs.clone();
    serving.mtp_round_costs = round_costs.clone();
    serving.measured_round_costs = round_costs.clone();
    serving.decode_wave = DecodeWave::Batched;
    serving.greedy = true;
    serving.max_batch = 32;
    serving.rank = rank;
    serving.generation = 11;
    serving.world = true;
    serving.test_world = Some(Arc::clone(world));
    serving.contracts.model = ember_core::Metadata::parse(manifest, u64::MAX)
        .expect("the gb202 manifest")
        .model_contract()
        .expect("a model contract");
    serving
}

/// One wave a rank completed (or the wave it failed on).
#[derive(Clone, Debug, Default)]
struct WaveRecord {
    step: i64,
    live: Vec<i64>,
    out: Vec<Vec<u32>>,
    steps: Vec<u32>,
    /// Ordered dense graph names and the physical slots each launch covers.
    launched: Vec<(String, Vec<i64>)>,
    /// The rank's installed decisions were cleared, which only the agreement's
    /// dense degrade does.
    cleared: bool,
    /// Where this wave's gate entries start in [`RankRun::logs`].
    log_from: usize,
    error: Option<String>,
}

/// One rank's complete run.
#[derive(Clone, Debug, Default)]
struct RankRun {
    waves: Vec<WaveRecord>,
    logs: Vec<(u64, u64, String)>,
}

/// One rank thread's result: its partial run, the first error (if any), and
/// whether the arm wave had no installed exact decision to replace.
#[derive(Clone, Debug, Default)]
struct RankOutcome {
    run: RankRun,
    error: Option<String>,
    error_wave: Option<usize>,
    skipped: bool,
}

#[derive(Clone, Debug, Default)]
struct SeedRun {
    ranks: Vec<RankOutcome>,
}

impl SeedRun {
    fn skipped(&self) -> bool {
        !self.ranks.is_empty() && self.ranks.iter().all(|rank| rank.skipped)
    }
}

/// Whether this head runs the pre-staging agreement. The probe is a source
/// fact, not a linked symbol: the file must compile on both bases. A head
/// without it dispatches the scripted CPU replay before `wide_round` and
/// `legacy_round` are read, so the installed decision the fuzzer rewrites is
/// never consulted and the raw gate cannot see the divergence.
fn head_has_agreement() -> bool {
    const LAUNCH: &str = include_str!("../launch.rs");
    LAUNCH.contains("agree_decode_before_staging")
}

/// Whether the installed decision is speculative work the arm can replace.
/// The agreement treats exactly one all-dense group as `Dense` already.
fn installed_speculative(serving: &Serving) -> bool {
    match (&serving.wide_round, &serving.legacy_round) {
        (Some(wide), _) => !matches!(
            wide.groups.as_slice(),
            [group] if group.kind == CohortKind::Dense
        ),
        (None, Some(legacy)) => legacy.kind != LegacyKind::Dense,
        _ => false,
    }
}

/// Replace this rank's installed exact decision with the world's all-dense work
/// over the same lanes. Lane rows, gate identity and dense inputs are untouched,
/// so a head that compares the work degrades instead of aborting.
fn arm_dense(serving: &mut Serving) -> bool {
    if let Some(wide) = serving.wide_round.as_mut() {
        let wide = Arc::make_mut(wide);
        wide.groups = vec![CohortGroup {
            kind: CohortKind::Dense,
            lanes: (0..wide.lanes.len()).collect(),
            spec: None,
        }];
        wide.priced = false;
        true
    } else if let Some(legacy) = serving.legacy_round.as_mut() {
        let legacy = Arc::make_mut(legacy);
        legacy.kind = LegacyKind::Dense;
        legacy.plan = None;
        true
    } else {
        false
    }
}

/// Keep the sidecar's committed position equal to the lane's dense position, so
/// the production degrade's rebase is a no-op and the control (which never
/// degrades) starts the next wave from the same token position.
fn sync_sidecar_commit(lives: &mut [Live]) {
    for lane in lives {
        if let Some(sidecar) = lane.mtp.as_mut() {
            sidecar.lane.consumed = sidecar.lane.consumed.saturating_add(1);
        }
    }
}

/// The wave's gated decode launches, with each launch's physical slots derived
/// from the `decodeN` cover the step staged.
fn launches_with_slots(
    log: &[(u64, u64, String)],
    from: usize,
    slots: &[i64],
) -> Result<Vec<(String, Vec<i64>)>> {
    let mut at = 0usize;
    let mut launched = Vec::new();
    for (_, _, graph) in log.get(from..).unwrap_or(&[]) {
        if graph.as_str() == "vote" {
            continue;
        }
        let width: usize = graph
            .strip_prefix("decode")
            .and_then(|width| width.parse().ok())
            .ok_or_else(|| {
                anyhow::anyhow!("the launch log named {graph:?}, not a decodeN dense cover")
            })?;
        let end = at
            .checked_add(width)
            .filter(|end| *end <= slots.len())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{graph} names rows {at}..{} for {} live lanes",
                    at.saturating_add(width),
                    slots.len()
                )
            })?;
        launched.push((graph.clone(), slots[at..end].to_vec()));
        at = end;
    }
    anyhow::ensure!(
        at == slots.len(),
        "the dense cover launched {at} rows for {} live lanes",
        slots.len()
    );
    Ok(launched)
}

type WaveResult = std::result::Result<(WaveRecord, bool), Box<(WaveRecord, String)>>;

/// Submit and run one boundary wave. `Ok((record, skipped))` carries the
/// completed wave and whether the arm wave had nothing exact to replace;
/// `Err(Box<(record, message)>)` carries the failure and the pre-decode lane state.
fn run_wave(
    rank: usize,
    schedule: &Schedule,
    wave: usize,
    control: bool,
    serving: &mut Serving,
    lives: &mut Vec<Live>,
    conn: &RankConn,
    launches: &Arc<Mutex<Vec<(u64, u64, String)>>>,
) -> WaveResult {
    let step = wave as u64;
    let mut joining: Vec<Live> = schedule
        .lanes
        .iter()
        .filter(|lane| lane.join_at == wave && wave > 0)
        .map(|spec| fuzz_lane(conn, spec))
        .collect::<Vec<_>>();
    let retiring: BTreeSet<i64> = schedule
        .lanes
        .iter()
        .filter(|lane| lane.retire_at == Some(wave))
        .map(|lane| lane.slot)
        .collect();
    for lane in lives.iter_mut() {
        if retiring.contains(&lane.slot) {
            lane.gone = true;
        }
    }
    let mut record = WaveRecord {
        step: wave as i64,
        live: lives.iter().map(|lane| lane.slot).collect(),
        out: lives.iter().map(|lane| lane.out.clone()).collect(),
        steps: lives.iter().map(|lane| lane.steps).collect(),
        ..Default::default()
    };
    let planned = match serving.submit_step_plan(lives, &joining, step, false, &BTreeSet::new()) {
        Ok(plan) => plan,
        Err(error) => return Err(Box::new((record, format!("{error:#}")))),
    };
    if planned.fallback_round {
        lives.retain(|lane| !lane.gone);
        lives.append(&mut joining);
        if let Err(error) = serving.submit_fallback_plan(lives, step) {
            return Err(Box::new((record, format!("{error:#}"))));
        }
    } else if !joining.is_empty() || lives.iter().any(|lane| lane.gone) {
        return Err(Box::new((
            record,
            "a boundary with a joiner or retirement did not ask for the fallback round".to_string(),
        )));
    }
    record.live = lives.iter().map(|lane| lane.slot).collect();
    record.out = lives.iter().map(|lane| lane.out.clone()).collect();
    record.steps = lives.iter().map(|lane| lane.steps).collect();

    if wave == schedule.arm_wave {
        if !installed_speculative(serving) {
            return Ok((record, true));
        }
        let armed: &[usize] = if control {
            &[0, 1, 2, 3]
        } else {
            std::slice::from_ref(&schedule.arm_rank)
        };
        if armed.contains(&rank) && !arm_dense(serving) {
            return Err(Box::new((
                record,
                "the installed exact decision vanished before the arm".to_string(),
            )));
        }
    }

    record.log_from = launches.lock().expect("sim4 launch log").len();
    match serving.decode_step_ready(lives, wave as i64) {
        Ok(done) => {
            // A budget-capped lane leaves the wave; the fixture's budgets keep
            // that from happening, but the follow-up must not plan a dead lane.
            if !done.is_empty() {
                lives.retain(|lane| !done.iter().any(|finished| finished.slot == lane.slot));
            }
            sync_sidecar_commit(lives);
        }
        Err(error) => return Err(Box::new((record, format!("{error:#}")))),
    }
    record.out = lives.iter().map(|lane| lane.out.clone()).collect();
    record.steps = lives.iter().map(|lane| lane.steps).collect();
    record.cleared = serving.wide_round.is_none() && serving.legacy_round.is_none();
    let log = launches.lock().expect("sim4 launch log");
    match launches_with_slots(&log, record.log_from, &record.live) {
        Ok(launched) => record.launched = launched,
        Err(error) => return Err(Box::new((record, format!("{error:#}")))),
    }
    drop(log);
    Ok((record, false))
}

fn run_rank(
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
    schedule: &Schedule,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
    round_costs: &crate::mtp_serve::RoundCosts,
    dense_costs: &crate::mtp_serve::DenseFallbackPolicy,
    control: bool,
) -> RankOutcome {
    let launches = Arc::new(Mutex::new(Vec::new()));
    let hooks = Hooks {
        world: Arc::clone(world),
        rank,
        ordinal: 0,
        launches: Arc::clone(&launches),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };
    let conn = RankConn::new();
    let mut serving = fuzz_serving(rank, world, catalog, round_costs, dense_costs);
    let mut lives: Vec<Live> = schedule
        .lanes
        .iter()
        .filter(|lane| lane.join_at == 0)
        .map(|spec| fuzz_lane(&conn, spec))
        .collect();
    let mut run = RankRun::default();
    let mut skipped = false;
    let mut error_wave = None;
    let result = with_hooks(hooks, || -> Result<()> {
        for wave in 0..schedule.waves {
            match run_wave(
                rank,
                schedule,
                wave,
                control,
                &mut serving,
                &mut lives,
                &conn,
                &launches,
            ) {
                Ok((record, skip)) => {
                    run.waves.push(record);
                    if skip {
                        skipped = true;
                        return Ok(());
                    }
                }
                Err(boxed) => {
                    let (mut record, message) = *boxed;
                    record.error = Some(message.clone());
                    run.waves.push(record);
                    error_wave = Some(wave);
                    world.abort(
                        rank,
                        format!("seed {} wave {wave}: {message}", schedule.seed),
                    );
                    return Err(anyhow::anyhow!(message));
                }
            }
        }
        Ok(())
    });
    run.logs = launches.lock().map(|log| log.clone()).unwrap_or_default();
    let error = result.err().map(|error| format!("{error:#}"));
    RankOutcome {
        run,
        error,
        error_wave,
        skipped,
    }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Run one seed's four ranks. `control` applies the all-dense replacement to
/// every rank at the arm wave; the candidate applies it to one.
fn run_seed(schedule: &Schedule, control: bool) -> SeedRun {
    let world = Arc::new(
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], GATE_TIMEOUT)
            .expect("a four-rank degrade world"),
    );
    let catalog = fuzz_catalog();
    let (round_costs, dense_costs) = fuzz_costs(&catalog);
    let ranks = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|rank| {
                let world = Arc::clone(&world);
                let schedule = schedule.clone();
                let catalog = catalog.clone();
                let round_costs = round_costs.clone();
                let dense_costs = dense_costs.clone();
                (
                    rank,
                    scope.spawn(move || {
                        run_rank(
                            rank,
                            &world,
                            &schedule,
                            &catalog,
                            &round_costs,
                            &dense_costs,
                            control,
                        )
                    }),
                )
            })
            .collect();
        handles
            .into_iter()
            .map(|(rank, handle)| match handle.join() {
                Ok(outcome) => outcome,
                Err(payload) => RankOutcome {
                    run: RankRun::default(),
                    error: Some(format!(
                        "rank {rank} thread panicked: {}",
                        panic_text(&payload)
                    )),
                    error_wave: None,
                    skipped: false,
                },
            })
            .collect()
    });
    SeedRun { ranks }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Degraded,
    FailClosed,
    Unexercised,
    Skipped,
    Mismatch,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Degraded => "degraded",
            Self::FailClosed => "fail_closed",
            Self::Unexercised => "unexercised",
            Self::Skipped => "skipped",
            Self::Mismatch => "mismatch",
        }
    }
}

struct Verdict {
    mode: Mode,
    detail: String,
}

fn describe_wave(record: Option<&WaveRecord>) -> String {
    match record {
        None => "no wave record".to_string(),
        Some(record) => format!(
            "step {}, live {:?}, out {:?}, steps {:?}, launched {:?}, cleared {}, error {:?}",
            record.step,
            record.live,
            record.out,
            record.steps,
            record.launched,
            record.cleared,
            record.error
        ),
    }
}

/// A mismatch block: seed, arm wave, the four ranks' results, per-lane
/// tokens/positions and the gated launch logs.
fn mismatch(
    seed: u64,
    schedule: &Schedule,
    control: &SeedRun,
    candidate: &SeedRun,
    wave: usize,
    rank: usize,
    what: &str,
) -> Verdict {
    let mut detail = format!(
        "seed {seed} wave {wave} rank {rank}: {what}\n  schedule: {} waves, arm wave {} on rank {}, {} lanes, seed slots {:?}\n",
        schedule.waves,
        schedule.arm_wave,
        schedule.arm_rank,
        schedule.lanes.len(),
        schedule.lanes.iter().map(|lane| lane.slot).collect::<Vec<_>>(),
    );
    for (index, outcome) in candidate.ranks.iter().enumerate() {
        detail.push_str(&format!(
            "  candidate rank {index}: {}\n",
            outcome.error.as_deref().unwrap_or("Ok")
        ));
    }
    for (index, outcome) in control.ranks.iter().enumerate() {
        detail.push_str(&format!(
            "  control   rank {index}: {}\n",
            outcome.error.as_deref().unwrap_or("Ok")
        ));
    }
    for index in 0..4usize {
        let candidate_wave = candidate
            .ranks
            .get(index)
            .and_then(|outcome| outcome.run.waves.get(wave));
        let control_wave = control
            .ranks
            .get(index)
            .and_then(|outcome| outcome.run.waves.get(wave));
        detail.push_str(&format!(
            "  candidate rank {index} wave {wave}: {}\n",
            describe_wave(candidate_wave)
        ));
        detail.push_str(&format!(
            "  control   rank {index} wave {wave}: {}\n",
            describe_wave(control_wave)
        ));
        if let Some(outcome) = candidate.ranks.get(index) {
            let from = candidate_wave.map_or(0, |record| record.log_from);
            detail.push_str(&format!(
                "  candidate rank {index} gate log from {from}: {:?}\n",
                outcome.run.logs.get(from..).unwrap_or(&[])
            ));
        }
    }
    Verdict {
        mode: Mode::Mismatch,
        detail,
    }
}

/// The control reference: per-lane tokens and dense positions at the arm wave
/// and the follow-up, and the arm wave's dense graph cover. Candidate ranks must
/// also agree with each other.
fn compare_runs(
    seed: u64,
    schedule: &Schedule,
    control: &SeedRun,
    candidate: &SeedRun,
) -> std::result::Result<(), Verdict> {
    let arm = schedule.arm_wave;
    let follow_up = arm + 1;
    for rank in 0..4usize {
        let candidate_run = &candidate.ranks[rank].run;
        let control_run = &control.ranks[rank].run;
        if candidate_run.waves.len() <= follow_up {
            return Err(mismatch(
                seed,
                schedule,
                control,
                candidate,
                arm,
                rank,
                "the candidate stopped before the follow-up wave",
            ));
        }
        for wave in [arm, follow_up] {
            let (Some(got), Some(want)) =
                (candidate_run.waves.get(wave), control_run.waves.get(wave))
            else {
                return Err(mismatch(
                    seed,
                    schedule,
                    control,
                    candidate,
                    wave,
                    rank,
                    "a wave record is missing",
                ));
            };
            if got.live != want.live || got.out != want.out || got.steps != want.steps {
                return Err(mismatch(
                    seed,
                    schedule,
                    control,
                    candidate,
                    wave,
                    rank,
                    "candidate tokens/positions/live set differ from the all-dense control",
                ));
            }
            if wave == arm && got.launched != want.launched {
                return Err(mismatch(
                    seed,
                    schedule,
                    control,
                    candidate,
                    wave,
                    rank,
                    "candidate dense launch cover differs from the all-dense control",
                ));
            }
        }
    }
    for rank in 1..4usize {
        let base = &candidate.ranks[0].run;
        let other = &candidate.ranks[rank].run;
        for wave in [arm, follow_up] {
            let (Some(base_wave), Some(other_wave)) = (base.waves.get(wave), other.waves.get(wave))
            else {
                return Err(mismatch(
                    seed,
                    schedule,
                    control,
                    candidate,
                    wave,
                    rank,
                    "a candidate rank has no wave record",
                ));
            };
            if base_wave.live != other_wave.live
                || base_wave.out != other_wave.out
                || base_wave.steps != other_wave.steps
                || (wave == arm && base_wave.launched != other_wave.launched)
            {
                return Err(mismatch(
                    seed,
                    schedule,
                    control,
                    candidate,
                    wave,
                    rank,
                    "two candidate ranks chose different tokens or dense launches",
                ));
            }
        }
    }
    Ok(())
}

/// After the arm wave no rank may gate a speculative graph again: a degrade
/// that launched one would have run the disputed work anyway.
fn speculative_after(candidate: &SeedRun, arm: usize) -> Option<String> {
    for (rank, outcome) in candidate.ranks.iter().enumerate() {
        let from = outcome
            .run
            .waves
            .get(arm)
            .map_or(0, |record| record.log_from);
        for (_, _, graph) in outcome.run.logs.get(from..).unwrap_or(&[]) {
            if graph.as_str() != "vote"
                && (graph.contains("speculative") || graph.starts_with("packed-"))
            {
                return Some(format!(
                    "rank {rank} gated speculative graph {graph:?} after the divergence"
                ));
            }
        }
    }
    None
}

fn judge(seed: u64, schedule: &Schedule, control: &SeedRun, candidate: &SeedRun) -> Verdict {
    let agreement = head_has_agreement();
    if candidate.skipped() || control.skipped() {
        if candidate.skipped() && control.skipped() {
            return Verdict {
                mode: Mode::Skipped,
                detail: "no installed exact decision at the arm wave".to_string(),
            };
        }
        return mismatch(
            seed,
            schedule,
            control,
            candidate,
            schedule.arm_wave,
            0,
            "the candidate and the control disagreed on whether the arm wave had an installed exact decision",
        );
    }
    let arm = schedule.arm_wave;
    let ok = candidate
        .ranks
        .iter()
        .filter(|outcome| outcome.error.is_none())
        .count();
    if ok < 4 {
        if ok > 0 {
            return mismatch(
                seed,
                schedule,
                control,
                candidate,
                arm,
                0,
                "a mix of Ok and Err at the arm wave",
            );
        }
        let at_arm = candidate
            .ranks
            .iter()
            .all(|outcome| outcome.error_wave == Some(arm));
        if !at_arm {
            return mismatch(
                seed,
                schedule,
                control,
                candidate,
                arm,
                0,
                "a rank failed before the arm wave",
            );
        }
        if agreement {
            return mismatch(
                seed,
                schedule,
                control,
                candidate,
                arm,
                0,
                "the agreement head failed closed on divergent work it could have degraded",
            );
        }
        if let Some(graph) = speculative_after(candidate, arm) {
            return mismatch(seed, schedule, control, candidate, arm, 0, &graph);
        }
        return Verdict {
            mode: Mode::FailClosed,
            detail: "all four ranks refused the divergent arm".to_string(),
        };
    }
    if let Err(verdict) = compare_runs(seed, schedule, control, candidate) {
        return verdict;
    }
    if let Some(graph) = speculative_after(candidate, arm) {
        return mismatch(seed, schedule, control, candidate, arm, 0, &graph);
    }
    let cleared = candidate.ranks.iter().all(|outcome| {
        outcome
            .run
            .waves
            .get(arm)
            .is_some_and(|record| record.cleared)
    });
    if agreement {
        if !cleared {
            return mismatch(
                seed,
                schedule,
                control,
                candidate,
                arm,
                0,
                "all four ranks returned Ok but no rank's installed exact decision was cleared: the agreement did not degrade",
            );
        }
        return Verdict {
            mode: Mode::Degraded,
            detail: "every rank ran the dense step and matched the control".to_string(),
        };
    }
    Verdict {
        mode: Mode::Unexercised,
        detail: "the scripted CPU replay handled the step before wide_round/legacy_round were consumed; this head has no pre-staging agreement, so the raw gate never sees the divergent work".to_string(),
    }
}

/// The `DEGRADE_SEEDS=START:END` band, inclusive. The default is one seed.
fn seed_band() -> (u64, u64) {
    let Ok(raw) = std::env::var("DEGRADE_SEEDS") else {
        return (0, 0);
    };
    let Some((start, end)) = raw.split_once(':') else {
        panic!("DEGRADE_SEEDS must be START:END, got {raw:?}");
    };
    let start: u64 = start
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("DEGRADE_SEEDS start must be a seed, got {raw:?}"));
    let end: u64 = end
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("DEGRADE_SEEDS end must be a seed, got {raw:?}"));
    assert!(start <= end, "DEGRADE_SEEDS start exceeds end: {raw:?}");
    (start, end)
}

/// Two schedules of the real four-rank harness. On a head with the agreement
/// the arm must degrade; on a head without it the arm is not observable through
/// the scripted CPU replay and the seeds must at least agree with the control.
#[test]
fn degrade_fuzz_smoke() {
    let _serial = fuzz_gate_serial();
    let agreement = head_has_agreement();
    let mut degraded = 0usize;
    for seed in 0..2u64 {
        let schedule = schedule_for(seed);
        let control = run_seed(&schedule, true);
        let candidate = run_seed(&schedule, false);
        let verdict = judge(seed, &schedule, &control, &candidate);
        eprintln!(
            "[ degrade fuzz ] seed {seed} mode {} ({})",
            verdict.mode.name(),
            verdict.detail
        );
        assert_ne!(
            verdict.mode,
            Mode::Mismatch,
            "seed {seed} mismatched:\n{}",
            verdict.detail
        );
        if verdict.mode == Mode::Degraded {
            degraded += 1;
        }
        if agreement {
            assert_eq!(
                verdict.mode,
                Mode::Degraded,
                "seed {seed}: the agreement head did not degrade onto the dense step:\n{}",
                verdict.detail
            );
        }
    }
    if agreement {
        assert!(degraded > 0, "no smoke seed exercised the degrade path");
    }
}

/// The sweep: every seed in the requested band. One process per shard.
///
/// `DEGRADE_SEEDS=0:499` runs five hundred inclusive seeds. A mismatch prints
/// its seed, arm wave, rank, the four results, per-lane tokens/positions and
/// the launch logs; the sweep continues and fails at the end with every failing
/// seed.
#[test]
#[ignore = "the random-wave degrade fuzzer: set DEGRADE_SEEDS=START:END and run --nocapture"]
fn degrade_fuzz_sweep() {
    let (start, end) = seed_band();
    let total = usize::try_from(end.saturating_sub(start).saturating_add(1)).unwrap_or(usize::MAX);
    let mut degraded = 0usize;
    let mut fail_closed = 0usize;
    let mut unexercised = 0usize;
    let mut skipped = 0usize;
    let mut mismatches = 0usize;
    let mut failed = Vec::new();
    for (index, seed) in (start..=end).enumerate() {
        let schedule = schedule_for(seed);
        let control = run_seed(&schedule, true);
        let candidate = run_seed(&schedule, false);
        let verdict = judge(seed, &schedule, &control, &candidate);
        match verdict.mode {
            Mode::Degraded => degraded += 1,
            Mode::FailClosed => fail_closed += 1,
            Mode::Skipped => skipped += 1,
            Mode::Unexercised => unexercised += 1,
            Mode::Mismatch => {
                mismatches += 1;
                failed.push(seed);
                eprintln!("[ degrade fuzz ] mismatch:\n{}", verdict.detail);
            }
        }
        let done = index + 1;
        if done % 100 == 0 || done == total {
            eprintln!(
                "[ degrade fuzz ] seeds {done}/{total} degraded {degraded} fail_closed {fail_closed} unexercised {unexercised} skipped {skipped} mismatches {mismatches}"
            );
        }
    }
    eprintln!(
        "[ degrade fuzz ] seeds {} degraded {} fail_closed {} unexercised {} skipped {} mismatches {}",
        total, degraded, fail_closed, unexercised, skipped, mismatches
    );
    assert_eq!(mismatches, 0, "mismatched seeds {failed:?}");
}
