//! FUZZ THE WORLD: randomized four-rank schedules for the cohort-mask world.
//!
//! Each seed draws one of three schedule families. A **band** seed is the
//! legacy wave: a live-lane count drawn from `{8, 12, 16, 24, 32}`, with lanes
//! joining and finishing at random rounds. A **solo** seed runs one lane for
//! 4-8 waves so the world carries the lone-lane `wide` facts and the leader's
//! `spec_round`; the plan's graph name, lengths and width must then agree on
//! every rank. A **cross** seed moves the live lane count across a planner cap
//! in both directions (`3<->5`, `4<->8`, `15<->17`): `from` lanes at wave 1,
//! `to` from wave 2 or 3 on, and (for growth) optionally back to `from` at a
//! later wave. Joiners are adopted by the production fallback board and
//! finishes are applied before the boundary.
//!
//! Every seed draws a per-lane acceptance curve (0 to 7 accepted drafts) and
//! per-rank round-timing samples; one seed in four also delays sidecar arrival
//! on some ranks, and on the ignored sweep a band seed additionally delays
//! admission and a finish, exercising the typed refusals those boundaries must
//! produce (the PR gate keeps membership world-identical). Cross and solo
//! seeds keep membership world-identical (no admission/finish lag) so their
//! lane sides stay exact; their sidecar, timing and acceptance inputs still
//! diverge per rank. Every boundary runs the real report/plan path
//! ([`Serving::plan_report`] plus [`crate::launch_plan::plan_step`]) and then
//! proves that all four ranks would launch the same graph in the same lane
//! order. The one recorded exception is a masked lone wave whose ranks
//! disagree on sidecar presence: no carried round can reconcile a dense launch
//! with a sidecar rank's local round.
//!
//! This is the decision half of the four-rank simulator: `plan_step` is the
//! board's pure decision, and each rank's `matches`/`wave_fingerprint` is the
//! admission `decode_step_ready` runs before a launch. The board's transport,
//! launch gate and abort path are exercised by the four-rank tests in
//! `serve/tests/cohort_step.rs` and by SIM4.
//!
//! The harness is a tests-only binary: [`mask_world_fuzz_smoke`] is the PR
//! gate (a small seed band), and [`mask_world_fuzz_sweep`] is the ignored
//! session sweep. The sweep reads `FUZZ_SEEDS` as `START:END` (inclusive); run
//! one process per core with a disjoint band. A mismatch prints its seed, wave,
//! the four choices and the four reports' differing inputs, then the seed is
//! not retried.
use super::*;
use crate::launch_plan::{plan_step, StepPlan, StepReport};
use crate::mtp_serve::{
    AcceptanceProfile, RoundCosts, RoundKind, SpeculativeCatalog, VerificationPolicy,
    ROUND_COST_MIN_SAMPLES,
};
use std::time::{Duration, Instant};

/// The simulator's rank count: one leader and three followers.
const RANKS: usize = 4;
/// The largest cohort the production planner accepts.
const MAX_LANES: usize = 32;
/// The band schedules' live-lane counts.
const LANE_COUNTS: [usize; 5] = [8, 12, 16, 24, 32];
/// The planner-cap crossings every sweep band must reach, in both directions:
/// around the legacy/wide cap (8) and the packed ladder's 16.
const CROSSINGS: [(usize, usize); 6] = [(3, 5), (5, 3), (4, 8), (8, 4), (15, 17), (17, 15)];

/// Whether this head fails a masked lone lane with no carried round closed.
/// The probe is a source fact, not a linked symbol: the harness must compile
/// on main, and, and is the head that adds the check.
fn head_fails_lone_without_round() -> bool {
    const LAUNCH: &str = include_str!("../launch.rs");
    LAUNCH.contains("no lone-lane speculative round")
}

/// The seed's first draw is its schedule family; the smoke and the lone-split
/// control need it before `run_seed_with` consumes the generator.
fn seed_is_solo(seed: u64) -> bool {
    matches!(Shape::draw(&mut Rng::new(seed)), Shape::Solo)
}

/// The schedule family one seed draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// The legacy 8-32 lane wave with the generic join/finish schedule.
    Band,
    /// One lane over 4-8 waves: the lone-lane round the leader prices.
    Solo,
    /// A lane-cap crossing: `from` live lanes at wave 1, `to` from wave 2-3 on.
    Cross { from: usize, to: usize },
}

impl Shape {
    fn draw(rng: &mut Rng) -> Self {
        match rng.below(100) {
            0..=9 => Self::Solo,
            10..=69 => Self::Band,
            _ => {
                let (from, to) = CROSSINGS[rng.below(CROSSINGS.len() as u64) as usize];
                Self::Cross { from, to }
            }
        }
    }
}

/// A deterministic SplitMix64 stream. The harness must reproduce a seed on
/// every host, so every schedule choice comes from this stream; the only
/// wall-clock input is a sample's age against the 30 s round-cost TTL.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            0
        } else {
            self.next() % bound
        }
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi.saturating_sub(lo).saturating_add(1))
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// One lane's schedule: when it joins and finishes, and how its sidecar
/// acceptance moves.
#[derive(Clone, Copy, Debug)]
struct LanePlan {
    slot: i64,
    prompt: usize,
    budget: u32,
    join_at: u64,
    finish_at: u64,
    /// Per-depth acceptance probability the lane starts from.
    acceptance: [f32; 7],
    /// The sidecar's request generation. A rank whose sidecar arrived late
    /// reports the lane dense instead (no sidecar at this boundary).
    generation: i64,
    width_one: bool,
    dense: bool,
}

/// One rank's mutable simulator state: the real serving instance, the live and
/// joining lanes of the current boundary, and the lanes not yet admitted.
struct RankSim {
    serving: Serving,
    lives: Vec<Live>,
    joining: Vec<Live>,
    pool: Vec<Live>,
    /// Keep the rank's client end alive while the shared server end is a lane
    /// sink.
    _conn: RankConn,
}

/// Everything one seeded schedule needs, built once per test process.
struct World {
    ranks: Vec<RankSim>,
    catalog: SpeculativeCatalog,
    graphs: Vec<(String, usize)>,
    base_sidecar: crate::mtp_serve::ServingLane,
}

impl World {
    fn new() -> Self {
        let catalog = mtp_seam_catalog();
        let graphs: Vec<(String, usize)> = catalog
            .graphs
            .iter()
            .map(|named| (named.name.clone(), named.graph.width))
            .collect();
        let (base_sidecar, _) = mtp_seam_lane(7, 128, 7, 4096, 8192);
        let mut ranks = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut serving = replay_serving(false, &[], false);
            serving.rank = rank;
            serving.mtp = true;
            serving.mtp_catalog = Some(catalog.clone());
            // A package whose next frame reads no outcome counter: the boot
            // probe admits a lone-lane speculative round, so the solo seeds
            // exercise the leader-priced `spec_round` instead of falling back
            // to the grouped serial path.
            serving.spec_frame_probe = catalog
                .graphs
                .iter()
                .map(|named| {
                    (
                        named.name.clone(),
                        Some(crate::contract_spec::SpecFrameOutcome::Independent),
                    )
                })
                .collect();
            let conn = RankConn::new();
            let mut lane_pool = Vec::with_capacity(MAX_LANES);
            for index in 0..MAX_LANES {
                let mut lane = test_live(conn.lane());
                lane.slot = index as i64;
                lane.budget = 4096;
                lane.ids = vec![1; 512];
                lane_pool.push(lane);
            }
            ranks.push(RankSim {
                serving,
                lives: Vec::new(),
                joining: Vec::new(),
                pool: lane_pool,
                _conn: conn,
            });
        }
        Self {
            ranks,
            catalog,
            graphs,
            base_sidecar,
        }
    }

    /// Reset every rank for one seed: the mask-on policy, a fresh timing table
    /// at the rank's own sample ages, and every lane back in its pool.
    fn begin_seed(&mut self, rng: &mut Rng, graph_count: u64) {
        for (rank, sim) in self.ranks.iter_mut().enumerate() {
            let serving = &mut sim.serving;
            serving.rank = rank;
            serving.generation = 1;
            serving.mtp = true;
            serving.mtp_policy = VerificationPolicy {
                adaptive: true,
                alpha: 0.4 + rng.below(60) as f32 / 100.0,
                ..mtp_seam_policy(&self.catalog)
            };
            serving.mtp_costs = crate::mtp_serve::DenseFallbackPolicy::default();
            serving.mtp_costs.cohort_mask_limit = usize::MAX;
            for lanes in [1usize, 2, 4, 8, 12, 16, 24, 32] {
                serving
                    .mtp_costs
                    .observe_dense(lanes, rng.range(8_000, 45_000), RoundKind::Steady);
            }
            serving.mtp_acceptance = crate::mtp_serve::AcceptanceEstimate {
                offered: rng.below(8) as u32,
                accepted: rng.below(8) as u32,
                prior: rng.chance(30),
            };
            let now = Instant::now();
            // A rank's clock/sample age is the divergence input: the same
            // record is fresh on some ranks and past its TTL on another.
            let age_bias = rng.below(34);
            let mut costs = RoundCosts::new();
            let mut measured = RoundCosts::new();
            let take = graph_count.min(self.graphs.len() as u64) as usize;
            for (name, _width) in self.graphs.iter().take(take) {
                let fresh = rng.chance(80);
                let age = if fresh { rng.below(20) } else { age_bias };
                let micros = rng.range(2_000, 80_000);
                let tokens = 1 + rng.below(8) as usize;
                for _ in 0..ROUND_COST_MIN_SAMPLES {
                    costs.observe_at(
                        now - Duration::from_secs(age),
                        name,
                        micros,
                        tokens,
                        RoundKind::Steady,
                    );
                    measured.observe_at(
                        now - Duration::from_secs(age),
                        name,
                        micros,
                        tokens,
                        RoundKind::Steady,
                    );
                }
            }
            serving.mtp_round_costs = costs;
            serving.measured_round_costs = measured;
            serving.spec_round = None;
            serving.wide_round = None;
            serving.legacy_round = None;
            serving.fallback_round = false;
            serving.stretch_step = 0;
            serving.stretch_steps = 1;
            serving.projected_wide = None;
            serving.current_plan = None;
            serving.prepared_step_plan = None;
            serving.plan_seq = 0;
            sim.pool.append(&mut sim.lives);
            sim.pool.append(&mut sim.joining);
            for lane in &mut sim.pool {
                reset_lane(lane);
            }
        }
    }

    /// Configure one lane for a new admission from its schedule.
    fn admit(
        &mut self,
        rank: usize,
        plan: LanePlan,
        rng: &mut Rng,
        sidecar_lag: bool,
        prefilled: bool,
    ) {
        let sim = &mut self.ranks[rank];
        let Some(mut lane) = sim.pool.pop() else {
            return;
        };
        lane.slot = plan.slot;
        lane.ids = vec![1; plan.prompt];
        lane.budget = plan.budget;
        lane.resume.generation = plan.generation;
        lane.resume.prefix_len = if rng.chance(40) {
            0
        } else {
            rng.below(plan.prompt as u64 + 1) as usize
        };
        lane.done = false;
        lane.gone = false;
        lane.failure = None;
        lane.mtp_prefill = None;
        lane.steps = 0;
        lane.generated = 1;
        if !plan.dense && !sidecar_lag {
            let mut sidecar = self.base_sidecar.clone();
            sidecar.lane.generation = plan.generation;
            sidecar.force_width_one = plan.width_one;
            sidecar.host_stop = plan.width_one;
            sidecar.lane.generated = 1 + rng.below(64) as usize;
            let accepted = rng.below(8) as usize;
            let offered = 7;
            sidecar
                .survival
                .observe_round(offered, accepted, false, 1, None);
            sidecar
                .survival
                .observe_round(offered, accepted, false, 2, None);
            sidecar.forecast =
                AcceptanceProfile::from_prior_at(&plan.acceptance, sidecar.lane.generated as u32);
            lane.mtp = Some(sidecar);
        } else {
            lane.mtp = None;
        }
        lane.sink.release_all();
        if prefilled {
            sim.lives.push(lane);
        } else {
            sim.joining.push(lane);
        }
    }
}

fn reset_lane(lane: &mut Live) {
    lane.done = false;
    lane.gone = false;
    lane.failure = None;
    lane.mtp = None;
    lane.mtp_prefill = None;
    lane.prefill = None;
    lane.ids.clear();
    lane.out.clear();
    lane.pages.clear();
    lane.pool_lease = None;
    lane.sink.release_all();
    lane.resume.generation = 1;
    lane.resume.prefix_len = 0;
    lane.slot = 0;
    lane.steps = 0;
    lane.generated = 0;
    lane.budget = 4096;
}

/// The decision one rank reaches from the installed world plan.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Choice {
    /// The rank launches this graph in this lane order.
    Launch {
        lanes: Vec<i64>,
        generations: Vec<i64>,
        fingerprint: String,
        graphs: Vec<(String, Vec<Option<usize>>, Vec<usize>)>,
        legacy: Option<(String, Vec<Option<usize>>)>,
        /// The carried lone-lane speculative round: graph name, reserved
        /// lengths and graph width. A wide or legacy round carries its own
        /// exact decision instead, so this is `None` for those.
        spec: Option<(String, Vec<Option<usize>>, usize)>,
        /// The plan carried no speculative round, so this choice models the
        /// rank taking `decode_dense_wave`. It is distinct from a sidecar
        /// rank that prices its own round locally and names it in `spec`.
        dense: bool,
    },
    /// The rank refuses the step typed before any launch. Every rank must
    /// reach the same refusal; a refusal on one rank and a launch on another
    /// is the split this harness reports.
    Refused(String),
}

/// What one rank does with the plan. `Err` is a plan that `plan_step` admitted
/// as executable but that this rank's rows cannot run: no rank's live set
/// matches the carried partition.
fn choice_of(serving: &Serving, plan: &StepPlan, live: &[Live]) -> Result<Choice, String> {
    let fingerprint = match serving.wave_fingerprint(live) {
        Ok(fingerprint) => format!("{fingerprint:?}"),
        Err(error) => return Ok(Choice::Refused(format!("wave fingerprint: {error}"))),
    };
    let lanes: Vec<i64> = live.iter().map(|lane| lane.slot).collect();
    let generations: Vec<i64> = live
        .iter()
        .map(crate::serve::mtp::cohort_generation)
        .collect();
    if let Some(wide) = plan.wide_round.as_ref() {
        if !wide.matches(live) {
            return Err(format!(
                "wide partition does not match this rank's live rows: plan lanes {:?} \
                 generations {:?}, rank lanes {lanes:?} generations {generations:?}",
                wide.lanes.iter().map(|lane| lane.slot).collect::<Vec<_>>(),
                wide.lanes
                    .iter()
                    .map(|lane| lane.generation)
                    .collect::<Vec<_>>()
            ));
        }
        let mut graphs = Vec::new();
        for group in &wide.groups {
            if let Some(spec) = group.spec.as_ref() {
                graphs.push((
                    spec.named.name.clone(),
                    spec.lengths.clone(),
                    group.lanes.clone(),
                ));
            }
        }
        return Ok(Choice::Launch {
            lanes: wide.lanes.iter().map(|lane| lane.slot).collect(),
            generations: wide.lanes.iter().map(|lane| lane.generation).collect(),
            fingerprint,
            graphs,
            legacy: None,
            spec: None,
            dense: false,
        });
    }
    if let Some(legacy) = plan.legacy_round.as_ref() {
        if !legacy.matches(live) {
            return Err(format!(
                "legacy round does not match this rank's live rows: plan lanes {:?}, \
                 rank lanes {lanes:?}",
                legacy
                    .lanes
                    .iter()
                    .map(|lane| lane.slot)
                    .collect::<Vec<_>>()
            ));
        }
        let (name, lengths) = legacy
            .plan
            .as_ref()
            .map_or((String::new(), Vec::new()), |round| {
                (round.named.name.clone(), round.lengths.clone())
            });
        return Ok(Choice::Launch {
            lanes: legacy.lanes.iter().map(|lane| lane.slot).collect(),
            generations: legacy.lanes.iter().map(|lane| lane.generation).collect(),
            fingerprint,
            graphs: Vec::new(),
            legacy: Some((name, lengths)),
            spec: None,
            dense: false,
        });
    }
    if plan.masked_decode && live.len() >= 2 {
        return Ok(Choice::Refused(format!(
            "masked boundary carried no exact decode round for {} live lanes",
            live.len()
        )));
    }
    // A lone masked lane with no carried round is not one decision: before
    //  a sidecar rank prices a round locally, and on a head it fails
    // closed; a dense rank takes `decode_dense_wave` on either. Model each
    // rank's actual choice; a rank set that mixes the two is the known
    // rank-local split the caller suppresses.
    if plan.masked_decode && live.len() == 1 && plan.spec_round.is_none() {
        let lane = &live[0];
        if lane.mtp.is_none() {
            return Ok(Choice::Launch {
                lanes,
                generations,
                fingerprint,
                graphs: Vec::new(),
                legacy: None,
                spec: None,
                dense: true,
            });
        }
        if head_fails_lone_without_round() {
            return Ok(Choice::Refused(
                "the world plan named no lone-lane speculative round".to_string(),
            ));
        }
        let local = serving.mtp_catalog.as_ref().and_then(|catalog| {
            serving
                .spec_round_plan_for(catalog, lane, &serving.serial_round_costs())
                .ok()
        });
        let Some(round) = local else {
            return Ok(Choice::Refused(
                "the sidecar lane has no local lone-lane round".to_string(),
            ));
        };
        return Ok(Choice::Launch {
            lanes,
            generations,
            fingerprint,
            graphs: Vec::new(),
            legacy: None,
            spec: Some((
                round.named.name.clone(),
                round.lengths.clone(),
                round.named.graph.width,
            )),
            dense: false,
        });
    }
    // Neither an exact wide nor a legacy round is carried: the lone-lane
    // prompt is the plan's speculative round, and the leader's graph name,
    // lengths and width must travel to every rank. On a boot whose reports do
    // not price a lone round this is `None` on all four ranks alike.
    let spec = plan.spec_round.as_ref().map(|round| {
        (
            round.named.name.clone(),
            round.lengths.clone(),
            round.named.graph.width,
        )
    });
    // A dense path has no plan-owned lane order: the batch maps rows by
    // slot. Rank-local admission order is not a launch difference, so the
    // dense choice is compared in slot order. A carried lone round keeps its
    // one-lane order.
    let (lanes, generations) = if spec.is_none() {
        let mut pairs: Vec<(i64, i64)> = lanes.into_iter().zip(generations).collect();
        pairs.sort_by_key(|(slot, _)| *slot);
        pairs.into_iter().unzip()
    } else {
        (lanes, generations)
    };
    Ok(Choice::Launch {
        lanes,
        generations,
        fingerprint,
        graphs: Vec::new(),
        legacy: None,
        dense: spec.is_none(),
        spec,
    })
}

/// The lone lane's sidecar presence on every rank, for a masked lone wave
/// that carried no round. `None` for every other plan shape.
///
/// A rank whose lane has no sidecar takes `decode_dense_wave`; a sidecar rank
/// prices its own round before and fails the step typed after it. When
/// the four ranks disagree, that rank-local split is not a plan decision.
fn lone_sidecar_presence(world: &World, plan: &StepPlan) -> Option<[bool; RANKS]> {
    if !plan.masked_decode || plan.lanes.len() != 1 || plan.spec_round.is_some() {
        return None;
    }
    let slot = plan.lanes[0];
    let mut presence = [false; RANKS];
    for (rank, sim) in world.ranks.iter().enumerate() {
        presence[rank] = sim
            .lives
            .iter()
            .find(|lane| lane.slot == slot)
            .is_some_and(|lane| lane.mtp.is_some());
    }
    Some(presence)
}

/// The observable difference between the reports, for a mismatch block.
fn report_difference(reports: &[StepReport]) -> Vec<String> {
    let mut out = Vec::new();
    for (rank, report) in reports.iter().enumerate() {
        out.push(format!(
            "rank {rank}: lanes {:?} wide {:?} legacy {} fallback {} mask {} prefill_priced {} \
             failure {:?}",
            report
                .lanes
                .iter()
                .map(|(slot, lane)| (
                    *slot,
                    lane.live,
                    lane.retire,
                    lane.lost,
                    lane.pool_exhausted
                ))
                .collect::<Vec<_>>(),
            report.wide.as_ref().map(|wide| {
                wide.lanes
                    .iter()
                    .map(|lane| (lane.slot, lane.generation, lane.speculable, lane.ceiling))
                    .collect::<Vec<_>>()
            }),
            report
                .legacy_round
                .as_ref()
                .map_or("none".to_string(), |round| format!("{:?}", round.kind)),
            report.fallback_round,
            report.mask_limit,
            report.prefill_priced,
            report.wide_round.as_ref().map(|wide| (
                wide.lanes.len(),
                wide.groups.len(),
                wide.priced
            )),
        ));
    }
    out
}

/// Apply one plan to a rank's lane sets the way the batch loop does before a
/// decode step: retire the plan's lanes and adopt the joiners it named ready.
fn apply_plan(sim: &mut RankSim, plan: &StepPlan) {
    let retire: std::collections::BTreeSet<i64> = plan.retire.keys().copied().collect();
    let ready: std::collections::BTreeSet<i64> =
        plan.work.as_ref().map_or(Default::default(), |work| {
            work.ready.iter().copied().collect()
        });
    let restage: std::collections::BTreeSet<i64> =
        plan.work.as_ref().map_or(Default::default(), |work| {
            work.restage.iter().copied().collect()
        });
    let mut keep = Vec::with_capacity(sim.lives.len());
    let mut retired = Vec::new();
    for lane in sim.lives.drain(..) {
        if lane.done || retire.contains(&lane.slot) || !plan.launches_lane(lane.slot) {
            retired.push(lane);
            continue;
        }
        keep.push(lane);
    }
    sim.lives = keep;
    let mut joining = Vec::with_capacity(sim.joining.len());
    for mut lane in sim.joining.drain(..) {
        if lane.done || retire.contains(&lane.slot) {
            retired.push(lane);
        } else if ready.contains(&lane.slot) {
            sim.lives.push(lane);
        } else {
            if restage.contains(&lane.slot) {
                // The world demoted this lane to the prefix zero the miss
                // ladder stages; the next boundary reports the re-staged span
                // and the plan can adopt it.
                lane.resume.prefix_len = 0;
                lane.prefill = None;
                lane.mtp_prefill = None;
            }
            joining.push(lane);
        }
    }
    sim.joining = joining;
    sim.pool.append(&mut retired);
}

/// What one seed's schedule reached, for the sweep's coverage line.
#[derive(Default, Debug)]
struct Coverage {
    waves: u64,
    fallbacks: u64,
    wide: u64,
    legacy: u64,
    typed: u64,
    /// Seeds that ran the one-lane schedule.
    solo: u64,
    /// Observed live-lane transitions across a cap, keyed `"from->to"`; the
    /// live set counts joiners, which are live requests.
    crossings: std::collections::BTreeMap<String, u64>,
    /// Waves whose carried plan names the leader's lone-lane speculative
    /// round (`StepPlan::spec_round`). A boot that does not price a lone round
    /// leaves this at zero; the choice comparison still runs.
    spec_rounds: u64,
    /// Pre- lone-lane splits the PR gate suppressed the ignored sweep
    /// reports them). Zero on a head with the lone-lane fail-closed check.
    known_lone_split: u64,
    /// Masked lone waves with no carried round whose four ranks agree on
    /// sidecar presence. On a head these are the waves that must agree
    /// (all dense launch, all sidecar fail closed).
    lone_uniform: u64,
    /// Masked lone waves with no carried round whose ranks disagree on
    /// sidecar presence: the dense ranks launch while the sidecar ranks price
    /// locally or fail closed. A known rank-local split no
    /// carried round can reconcile.
    lone_mixed: u64,
    max_lanes: usize,
    lane_counts: std::collections::BTreeMap<usize, u64>,
}

/// Run one seed. Returns the first mismatch, if the four ranks disagree.
///
/// `skip_known_mixed` drops a mixed-sidecar lone split from the report; the
///  control sets it, the sweep does not.
fn run_seed_with(
    world: &mut World,
    seed: u64,
    coverage: &mut Coverage,
    skip_known_mixed: bool,
) -> Option<String> {
    run_seed_traced(
        world,
        seed,
        coverage,
        std::env::var_os("FUZZ_TRACE").is_some(),
        false,
        false,
        skip_known_mixed,
    )
}

fn run_seed_traced(
    world: &mut World,
    seed: u64,
    coverage: &mut Coverage,
    trace: bool,
    inject_split: bool,
    pr_gate: bool,
    skip_known_mixed: bool,
) -> Option<String> {
    let mut rng = Rng::new(seed);
    let shape = Shape::draw(&mut rng);
    let lanes = match shape {
        Shape::Band => LANE_COUNTS[rng.below(LANE_COUNTS.len() as u64) as usize],
        Shape::Solo => 1,
        Shape::Cross { from, .. } => from,
    };
    let waves = match shape {
        Shape::Band => 5 + rng.below(5),
        Shape::Solo => 4 + rng.below(5),
        Shape::Cross { .. } => 6 + rng.below(5),
    };
    // Both crossing boundaries move the whole added set at once: the extra
    // lanes join at `cross_join` (wave 2 or 3), or the surplus lanes finish
    // before that same boundary. A growing crossing may retire its extra
    // lanes again at `cross_back`, returning the live set to `from`.
    let cross_join = 2 + rng.below(2);
    let cross_back = (cross_join + 1 + rng.below(2)).min(waves.saturating_sub(1));
    let cross_return = matches!(shape, Shape::Cross { from, to } if to > from) && rng.chance(50);
    let live_lanes = match shape {
        Shape::Band | Shape::Solo => lanes,
        Shape::Cross { from, to } => from.max(to),
    };
    *coverage.lane_counts.entry(lanes).or_default() += 1;
    if shape == Shape::Solo {
        coverage.solo += 1;
    }
    if trace {
        eprintln!(
            "[ fuzz trace ] seed {seed} shape {shape:?} start lanes {lanes} live {live_lanes} \
             waves {waves}"
        );
    }
    // A solo seed measures every graph so the lone-lane round has a table to
    // price from; the other shapes keep the varying measured subset.
    let graph_count = match shape {
        Shape::Solo => world.graphs.len() as u64,
        _ => 1 + rng.below(world.graphs.len() as u64),
    };
    world.begin_seed(&mut rng, graph_count);
    let mut plans = Vec::with_capacity(live_lanes);
    let slots: Vec<i64> = {
        let mut slots: Vec<i64> = (0..live_lanes as i64).collect();
        for index in (1..slots.len()).rev() {
            slots.swap(index, rng.below(index as u64 + 1) as usize);
        }
        slots
    };
    for (index, slot) in slots.into_iter().enumerate() {
        let mut acceptance = [0.5f32; 7];
        for (depth, value) in acceptance.iter_mut().enumerate() {
            *value = 0.35 + rng.below(60) as f32 / 100.0 - depth as f32 * 0.01;
        }
        let (join_at, finish_at) = match shape {
            Shape::Band => {
                // Three quarters admit at the wave start; the rest join on
                // the next boundaries. The first fallback round adopts them,
                // so the schedule reaches its full N before any finish is due.
                let join_at = if index < lanes - lanes / 4 {
                    0
                } else if index < lanes - lanes / 8 {
                    1
                } else {
                    2
                };
                (join_at, join_at + rng.range(3, 8))
            }
            // The lone lane never joins late or finishes inside the seed.
            Shape::Solo => (0, waves + 100),
            Shape::Cross { from, to } => {
                if index < from.min(to) {
                    // Present on both sides: lives the whole schedule.
                    (0, waves + 100)
                } else if to > from {
                    // Growth: the extra lanes join after wave 1; a returning
                    // seed retires them again so the world crosses back.
                    (
                        cross_join,
                        if cross_return {
                            cross_back
                        } else {
                            waves + 100
                        },
                    )
                } else {
                    // Shrink: surplus lanes finish before the boundary that
                    // first reports the `to` set.
                    (0, cross_join)
                }
            }
        };
        plans.push(LanePlan {
            slot,
            prompt: rng.range(8, 2048) as usize,
            budget: rng.range(16, 4096) as u32,
            join_at,
            finish_at,
            acceptance,
            generation: 1 + rng.below(3) as i64,
            width_one: rng.chance(15),
            dense: rng.chance(10),
        });
    }
    // Per-rank event delays: sidecar arrival, admission and a finish. A
    // skewed seed exercises the typed refusals those delays must produce; a
    // steady seed keeps membership identical (production's admission order)
    // while every rank's timing and acceptance inputs still differ, so a
    // carried graph has to be chosen identically from four different tables.
    let skew = rng.chance(25);
    let mut sidecar_lag = [[false; MAX_LANES]; RANKS];
    let mut admission_lag = [[0u64; MAX_LANES]; RANKS];
    let mut finish_lag = [[0u64; MAX_LANES]; RANKS];
    // Membership lag stays on the band schedules: a crossing's two sides must
    // be exact on every rank, so only its sidecar/timing/acceptance inputs
    // diverge.
    let membership_skew = skew && shape == Shape::Band && !pr_gate;
    for lane in 0..live_lanes {
        // The rank indexes three parallel per-rank arrays; an iterator over
        // one would still need the other two's rank index.
        #[allow(clippy::needless_range_loop)]
        for rank in 0..RANKS {
            sidecar_lag[rank][lane] = skew && rng.chance(30);
            admission_lag[rank][lane] = if membership_skew { rng.below(2) } else { 0 };
            finish_lag[rank][lane] = if membership_skew { rng.below(2) } else { 0 };
        }
    }
    // The wave-start lanes are already prefilled; later lanes join as
    // `joining` and are adopted by the plan's fallback round.
    for (rank, sidecar_row) in sidecar_lag.iter().enumerate() {
        for (index, lane) in plans.iter().enumerate() {
            if lane.join_at == 0 {
                world.admit(rank, *lane, &mut rng, sidecar_row[index], true);
            }
        }
    }
    if trace {
        eprintln!(
            "[ fuzz trace ] seed {seed} admitted pool {} lives {:?} joining {:?}",
            world.ranks[0].pool.len(),
            world.ranks[0]
                .lives
                .iter()
                .map(|lane| lane.slot)
                .collect::<Vec<_>>(),
            world.ranks[0]
                .joining
                .iter()
                .map(|lane| lane.slot)
                .collect::<Vec<_>>(),
        );
    }
    let cross_pair = match shape {
        Shape::Cross { from, to } => Some((from, to)),
        _ => None,
    };
    let mut previous_lanes: Option<usize> = None;
    let (mut saw_from, mut saw_to) = (false, false);
    for wave in 1..waves {
        for rank in 0..RANKS {
            // Admission: a lane enters `joining` once its join round and this
            // rank's delay have passed. The wave-start lanes are already in
            // `lives`; a rank's delayed admission must not admit them twice.
            for (index, lane) in plans.iter().enumerate() {
                if lane.join_at > 0 && lane.join_at + admission_lag[rank][index] == wave {
                    world.admit(rank, *lane, &mut rng, sidecar_lag[rank][index], false);
                }
            }
            // A finish is a lane that leaves this rank's live set; the plan
            // retires it on every rank at the boundary.
            let mut finished = Vec::new();
            for (position, live) in world.ranks[rank].lives.iter().enumerate() {
                let Some(index) = plans.iter().position(|plan| plan.slot == live.slot) else {
                    continue;
                };
                if plans[index].finish_at + finish_lag[rank][index] <= wave {
                    finished.push(position);
                }
            }
            for position in finished.into_iter().rev() {
                let lane = world.ranks[rank].lives.remove(position);
                world.ranks[rank].pool.push(lane);
            }
        }
        // The world's live set includes joiners: they are admitted requests
        // already on their prefill ladders. A crossing seed records the
        // boundary where the set moves `from -> to` and proves both sides
        // appeared at least once.
        let boundary_lanes = world.ranks[0].lives.len() + world.ranks[0].joining.len();
        if let Some((from, to)) = cross_pair {
            saw_from |= boundary_lanes == from;
            saw_to |= boundary_lanes == to;
            if previous_lanes == Some(from) && boundary_lanes == to {
                *coverage
                    .crossings
                    .entry(format!("{from}->{to}"))
                    .or_default() += 1;
            }
        }
        previous_lanes = Some(boundary_lanes);
        let prices_prefill = wave == 1;
        let mut reports = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut exhausted = std::collections::BTreeSet::new();
            let sim = &mut world.ranks[rank];
            // A pool shortage retires the lane on every rank. Keep that
            // divergence on the band schedules; a crossing's two sides must
            // survive to the boundary that reports them.
            if shape == Shape::Band && rng.chance(10) && !sim.lives.is_empty() {
                exhausted.insert(sim.lives[rng.below(sim.lives.len() as u64) as usize].slot);
            }
            let report = if prices_prefill {
                sim.serving
                    .plan_report(&sim.lives, &[], wave, true, &exhausted)
            } else {
                let joining = std::mem::take(&mut sim.joining);
                let report = sim
                    .serving
                    .plan_report(&sim.lives, &joining, wave, false, &exhausted);
                sim.joining = joining;
                report
            };
            reports.push(report);
        }
        let plan = std::sync::Arc::new(plan_step(&reports));
        coverage.waves += 1;
        coverage.max_lanes = coverage.max_lanes.max(
            world
                .ranks
                .iter()
                .map(|sim| sim.lives.len() + sim.joining.len())
                .max()
                .unwrap_or(0),
        );
        if trace {
            eprintln!(
                "[ fuzz trace ] seed {seed} wave {wave} lanes {} lives {} joining {} \
                 wide {:?} legacy {:?} spec {:?} fallback {} failure {:?}",
                plan.lanes.len(),
                world.ranks[0].lives.len(),
                world.ranks[0].joining.len(),
                plan.wide_round.as_ref().map(|wide| (
                    wide.lanes.len(),
                    wide.groups.len(),
                    wide.priced
                )),
                plan.legacy_round.as_ref().map(|legacy| legacy.kind),
                plan.spec_round.as_ref().map(|round| (
                    round.named.name.as_str(),
                    round.lengths.len(),
                    round.named.graph.width
                )),
                plan.fallback_round,
                plan.failure,
            );
        }
        if let Some(failure) = plan.failure.as_ref() {
            coverage.typed += 1;
            if plan.spec_round.is_some() {
                coverage.spec_rounds += 1;
            }
            // A typed refusal is the same decision on every rank; retirements
            // still apply, so the schedule continues from the world's view.
            let _ = failure;
            for sim in &mut world.ranks {
                apply_plan(sim, &plan);
            }
            continue;
        }
        // The fallback round the plan asks for: every rank reports the actual
        // post-retirement lane set with `fallback_round` set.
        let mut plan = plan;
        if plan.fallback_round {
            let mut fallback = Vec::with_capacity(RANKS);
            for sim in &mut world.ranks {
                apply_plan(sim, &plan);
                let mut report = sim.serving.plan_report(
                    &sim.lives,
                    &[],
                    wave,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                report.fallback_round = true;
                fallback.push(report);
            }
            let next = std::sync::Arc::new(plan_step(&fallback));
            coverage.fallbacks += 1;
            if let Some(failure) = next.failure.as_ref() {
                coverage.typed += 1;
                if next.spec_round.is_some() {
                    coverage.spec_rounds += 1;
                }
                let _ = failure;
                for sim in &mut world.ranks {
                    apply_plan(sim, &next);
                }
                continue;
            }
            plan = next;
        }
        if plan.spec_round.is_some() {
            coverage.spec_rounds += 1;
        }
        // The negative control: swap two live rows on one rank after the vote.
        // A harness that cannot see this split would report a clean run for a
        // world the gate aborts.
        if inject_split {
            if let Some(wide) = plan.wide_round.as_ref() {
                let _ = wide;
                let lag = &mut world.ranks[2];
                if lag.lives.len() >= 2 {
                    let (a, b) = (lag.lives[0].slot, lag.lives[1].slot);
                    lag.lives[0].slot = b;
                    lag.lives[1].slot = a;
                }
            }
        }
        // Every rank must be able to execute the carried decision on its own
        // rows and choose the same graph names in the same lane order.
        let mut choices = Vec::with_capacity(RANKS);
        for sim in &mut world.ranks {
            apply_plan(sim, &plan);
            choices.push(choice_of(&sim.serving, &plan, &sim.lives));
        }
        if plan.wide_round.is_some() {
            coverage.wide += 1;
        }
        if plan.legacy_round.is_some() {
            coverage.legacy += 1;
        }
        let lone_presence = lone_sidecar_presence(world, &plan);
        let lone_mixed = lone_presence
            .is_some_and(|presence| presence.iter().any(|sidecar| *sidecar != presence[0]));
        if lone_presence.is_some() {
            if lone_mixed {
                coverage.lone_mixed += 1;
            } else {
                coverage.lone_uniform += 1;
            }
        }
        let first = choices[0].clone();
        if choices.iter().any(|choice| *choice != first) {
            // A masked lone wave with no carried round cannot be reconciled
            // by the plan: before each sidecar rank prices a round from
            // its own table, and with the guard the sidecar ranks fail the
            // step typed while the dense ranks still launch `decode1`. A
            // mixed sidecar set is therefore the known rank-local split, not a
            // plan disagreement; a uniform set is the shape must agree on
            // (all refusals or all dense launches). The PR gate suppresses
            // both known cases; the ignored sweep still reports the pre-
            // split, mixed or uniform. The control skips the mixed case
            // so it can assert the uniform guarantee.
            if lone_presence.is_some() {
                let pre_855 = !head_fails_lone_without_round();
                if pre_855 && pr_gate {
                    coverage.known_lone_split += 1;
                    continue;
                }
                if lone_mixed && (pr_gate || skip_known_mixed) {
                    continue;
                }
            }
            let mut block = format!(
                "MISMATCH seed {seed} wave {wave} lanes {lanes} graphs {graph_count}\n\
                 plan lanes {:?} retire {:?} work {:?} failure {:?}\n",
                plan.lanes,
                plan.retire,
                plan.work.as_ref().map(|work| (
                    work.ready.clone(),
                    work.prefill
                        .iter()
                        .map(|turn| turn.slot)
                        .collect::<Vec<_>>(),
                    work.waiting.clone(),
                    work.restage.clone(),
                )),
                plan.failure
            );
            for (rank, choice) in choices.iter().enumerate() {
                block.push_str(&format!(
                    "  rank {rank} live {:?} joining {:?} choice {choice:?}\n",
                    world.ranks[rank]
                        .lives
                        .iter()
                        .map(|lane| lane.slot)
                        .collect::<Vec<_>>(),
                    world.ranks[rank]
                        .joining
                        .iter()
                        .map(|lane| lane.slot)
                        .collect::<Vec<_>>(),
                ));
            }
            for line in report_difference(&reports) {
                block.push_str(&format!("  input {line}\n"));
            }
            return Some(block);
        }
        match &first {
            // Every rank refused the same step typed: no rank launched, so
            // there is no split to report.
            Ok(Choice::Refused(_)) => {
                coverage.typed += 1;
                continue;
            }
            Ok(Choice::Launch { .. }) => {}
            Err(reason) => {
                // All four ranks hold the same carried decision and none can
                // execute it: the plan should never have left `plan_step` as
                // executable. No launch agreement is possible.
                let mut block = format!(
                    "UNEXECUTABLE seed {seed} wave {wave} lanes {lanes} graphs {graph_count}: \
                     {reason}\nplan lanes {:?}\n",
                    plan.lanes
                );
                for line in report_difference(&reports) {
                    block.push_str(&format!("  input {line}\n"));
                }
                return Some(block);
            }
        }
    }
    if let Some((from, to)) = cross_pair {
        if !(saw_from && saw_to) {
            return Some(format!(
                "SCHEDULE seed {seed} lanes {from}->{to} never showed both sides"
            ));
        }
    }
    None
}

/// The PR gate: a small, deterministic seed band. A mismatch prints its seed
/// and the four choices; the test fails with the first one.
#[test]
fn mask_world_fuzz_smoke() {
    let _serial = fuzz_gate_serial();
    let mut world = World::new();
    let mut coverage = Coverage::default();
    let lone_vote = head_fails_lone_without_round();
    for seed in 0..512 {
        if let Some(block) = run_seed_traced(
            &mut world,
            2_000_000 + seed,
            &mut coverage,
            false,
            false,
            true,
            false,
        ) {
            panic!("{block}");
        }
    }
    eprintln!("[ fuzz smoke ] {coverage:?}");
    assert!(
        coverage.solo > 0,
        "the smoke must run a one-lane schedule: {coverage:?}"
    );
    if lone_vote {
        assert!(
            coverage.spec_rounds > 0,
            "a solo wave must carry the leader's speculative round: {coverage:?}"
        );
        assert_eq!(
            coverage.known_lone_split, 0,
            "the gate must not suppress a uniform lone wave: {coverage:?}"
        );
        assert!(
            coverage.lone_uniform > 0,
            "the smoke must reach a uniform lone wave: {coverage:?}"
        );
        assert!(
            coverage.lone_mixed > 0,
            "the smoke must reach the known mixed-sidecar lone wave: {coverage:?}"
        );
    } else {
        assert!(
            coverage.known_lone_split > 0,
            "the control gate must find the known lone split: {coverage:?}"
        );
    }
    assert!(
        coverage.wide > 0,
        "the smoke must reach a carried wide partition: {coverage:?}"
    );
    assert!(
        coverage.legacy > 0,
        "the smoke must reach a carried legacy round: {coverage:?}"
    );
    assert!(
        coverage.fallbacks > 0,
        "the smoke must reach the fallback round: {coverage:?}"
    );
    for (from, to) in CROSSINGS {
        let key = format!("{from}->{to}");
        assert!(
            coverage.crossings.get(&key).copied().unwrap_or(0) > 0,
            "the smoke must cross {key}: {coverage:?}"
        );
    }
    for lanes in LANE_COUNTS {
        assert!(
            coverage.lane_counts.contains_key(&lanes),
            "the smoke must draw a {lanes}-lane schedule: {coverage:?}"
        );
    }
}

/// The harness's own regression: a lane split on one rank after the vote must
/// be reported with that rank's choice, not absorbed into a clean run.
#[test]
fn mask_world_fuzz_detects_an_injected_lane_split() {
    let _serial = fuzz_gate_serial();
    let mut world = World::new();
    let mut found = None;
    for seed in 0..256 {
        let block = run_seed_traced(
            &mut world,
            2_000_000 + seed,
            &mut Coverage::default(),
            false,
            true,
            false,
            false,
        );
        if block.is_some() {
            found = block;
            break;
        }
    }
    let block = found.expect("an injected split must be reported");
    assert!(block.starts_with("MISMATCH"), "{block}");
    assert!(block.contains("rank 2"), "{block}");
}

/// A masked lone lane with no carried round has no plan-owned decision. On
/// main/ a sidecar rank prices a round from its own table and a dense rank
/// runs `decode1`; on a head the sidecar rank fails the step typed while
/// the dense rank still launches. A mixed sidecar/dense set is therefore a
/// rank-local split on every head: the pre- control must find it, and the
///  control skips it as known. The uniform sets are what guarantees:
///
/// - all dense: every rank launches `decode1`;
/// - all sidecar: every rank fails closed with the same typed step failure.
///
/// On a head the control must find no split in a uniform wave, and must
/// reach both a uniform and a mixed lone wave so neither assertion is vacuous.
#[test]
fn mask_world_fuzz_reports_the_lone_round_split() {
    let _serial = fuzz_gate_serial();
    let lone_vote = head_fails_lone_without_round();
    let mut world = World::new();
    let mut coverage = Coverage::default();
    let mut found = None;
    for index in 0..2048u64 {
        let seed = 2_000_000 + index;
        if !seed_is_solo(seed) {
            continue;
        }
        if let Some(block) = run_seed_with(&mut world, seed, &mut coverage, lone_vote) {
            found = Some((seed, block));
            break;
        }
    }
    if lone_vote {
        assert!(
            found.is_none(),
            "the gate must not split a uniform lone wave: {:?}",
            found
        );
        assert!(
            coverage.lone_uniform > 0,
            "the control must run a uniform lone wave: {coverage:?}"
        );
        assert!(
            coverage.lone_mixed > 0,
            "the control must reach the known mixed-sidecar case: {coverage:?}"
        );
    } else {
        let (seed, block) = found.expect("the pre-gate lone-round split was not reported");
        assert!(block.starts_with("MISMATCH"), "seed {seed}: {block}");
        assert!(
            block.contains("lanes: 1,"),
            "the split must be on a one-lane batch: seed {seed}: {block}"
        );
    }
}

/// The session sweep. `FUZZ_SEEDS=START:END` is inclusive and one process per
/// core uses a disjoint band. The sweep logs every seed on request
/// (`FUZZ_LOG_SEEDS`) and every mismatch as soon as it is found, and fails at
/// the end with the first block.
#[test]
#[ignore = "the FUZZ THE WORLD sweep: set FUZZ_SEEDS=START:END and run --nocapture"]
fn mask_world_fuzz_sweep() {
    let band = std::env::var("FUZZ_SEEDS").unwrap_or_else(|_| "2000000:2000000".to_string());
    let (start, end) = band
        .split_once(':')
        .map(|(start, end)| {
            (
                start.parse::<u64>().expect("FUZZ_SEEDS start"),
                end.parse::<u64>().expect("FUZZ_SEEDS end"),
            )
        })
        .expect("FUZZ_SEEDS is START:END");
    let log_seeds = std::env::var_os("FUZZ_LOG_SEEDS").is_some();
    let trace = std::env::var_os("FUZZ_TRACE").is_some();
    let mut world = World::new();
    let began = Instant::now();
    let mut mismatches = Vec::new();
    let mut mismatch_count = 0usize;
    let mut coverage = Coverage::default();
    for seed in start..=end {
        if let Some(block) =
            run_seed_traced(&mut world, seed, &mut coverage, trace, false, false, false)
        {
            eprintln!("{block}");
            mismatch_count += 1;
            if mismatches.len() < 32 {
                mismatches.push(block);
            }
        }
        if log_seeds {
            eprintln!("[ fuzz ] seed {seed}");
        }
        if seed % 1000 == 0 {
            eprintln!(
                "[ fuzz ] {seed} ({}/s)",
                seed.saturating_sub(start) * 1000 / began.elapsed().as_millis().max(1) as u64
            );
        }
    }
    eprintln!(
        "[ fuzz ] {} seeds in {:?}: {} mismatch(es) {coverage:?}",
        end.saturating_sub(start).saturating_add(1),
        began.elapsed(),
        mismatch_count
    );
    if let Some(first) = mismatches.first() {
        panic!("{mismatch_count} mismatch(es); first:\n{first}");
    }
}
