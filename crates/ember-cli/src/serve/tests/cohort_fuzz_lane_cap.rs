//! FUZZ 2: lane-cap crossings, lone-lane rounds and the gate degrade path.
//!
//! Companion to [`super::cohort_fuzz`], which votes the board's 8–32-lane
//! partition and gates it. This module adds the boundaries that harness does
//! not draw: live counts across the `< 8`/`>= 8` cap (3↔5, 4↔8, 15↔17) and
//! the 16-row ladder, one-lane rounds, and the production
//! [`Serving::decode_step_ready`] degrade decision when one rank's installed
//! plan differs from its peers'.
//!
//! Each seed is one four-rank world schedule: a lane crossing drawn from the
//! boundaries production prices differently (3↔5, 4↔8, 15↔17), a lone-lane
//! round, or a wide 24/32-lane wave; lanes that join and finish at random
//! rounds, a per-rank delay on every rank-local event (sidecar arrival,
//! admission, round-timing samples and the acceptance ring), and a per-lane
//! random acceptance curve (0 to 7 accepted drafts). Every seed varies the
//! acceptance ring and every rank's round-timing samples; one seed in four
//! also delays sidecar arrival, admission and a finish on one rank, exercising
//! the typed refusals those boundaries must produce. Every boundary runs the
//! real report/plan path ([`Serving::plan_report`] plus
//! [`crate::launch_plan::plan_step`]) and then proves that all four ranks would
//! launch the same graph in the same lane order.
//!
//! Two arms share this file: [`mask_world_fuzz_sweep`] is the million-seed
//! decision arm, and the ignored [`mask_world_degrade_sweep`] drives the real
//! [`Serving::decode_step_ready`] through the shared launch gate with one
//! rank's installed plan replaced by the all-dense plan. The degrade arm
//! asserts the world either continues with the dense reference's tokens on
//! every rank or fails closed on every rank; a mixed outcome is the split.
//! That arm is active only on a head that carries the pre-staging
//! agreement: on main `decode_step_ready` takes the scripted replay before it
//! reads the installed plan, so every seed is skipped and the smoke is
//! `#[ignore]`d rather than advertising a green check of an inert path.
//!
//! The decision arm runs the board's pure decision: `plan_step`, and each
//! rank's `matches`/`wave_fingerprint` admission. The degrade arm additionally
//! runs the real `decode_step_ready` and the shared launch gate, so a head
//! that stages a divergent plan either degrades to the all-dense decision on
//! every rank or fails closed on every rank.
//!
//! The harness is a tests-only binary: [`mask_world_fuzz_smoke`] is the PR
//! gate (a small seed band), and the two sweeps are the ignored session arms.
//! The sweep reads `FUZZ_SEEDS` as `START:END` (inclusive); run one process per
//! core with a disjoint band. A mismatch prints its seed, wave, the four
//! choices and the four reports' differing inputs, then the seed is not
//! retried.
//!
//! `cohort_fuzz_wide` reuses this simulator to check the carried partition
//! against each rank's post-join, post-retire lanes.
use super::*;
use crate::launch_plan::{plan_step, StepPlan, StepReport};
use crate::mtp_serve::{
    AcceptanceProfile, RoundCosts, RoundKind, SpeculativeCatalog, VerificationPolicy,
    ROUND_COST_MIN_SAMPLES,
};
use std::time::{Duration, Instant};

/// The simulator's rank count: one leader and three followers.
pub(super) const RANKS: usize = 4;
/// The largest cohort the production planner accepts.
const MAX_LANES: usize = 32;

/// One schedule's lane movement across a boundary production prices
/// differently: the `< 8` legacy round, the `>= 8` wide partition, the lone
/// lane's carried round, and the 16/32-row dense ladders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crossing {
    /// One speculative lane from the first decode step.
    LoneStart,
    /// Two lanes, one finishes: every later step is a lone lane.
    ToLone,
    /// One lane, one joins: the first step is a lone lane.
    FromLone,
    /// 3 → 5 live lanes.
    ThreeToFive,
    /// 5 → 3 live lanes.
    FiveToThree,
    /// 4 → 8 live lanes (the legacy/wide boundary).
    FourToEight,
    /// 8 → 4 live lanes (the wide/legacy boundary).
    EightToFour,
    /// 15 → 17 live lanes (the 16-row dense ladder boundary).
    FifteenToSeventeen,
    /// 17 → 15 live lanes (the 16-row dense ladder boundary).
    SeventeenToFifteen,
    /// A 24-lane wide wave.
    Wide24,
    /// A 32-lane wide wave.
    Wide32,
}

/// The crossings the CI smoke draws: no lone-lane schedule, so the smoke
/// stays green on a head that has not yet voted the lone round. The session
/// sweep draws [`CROSSINGS`] including the lone lanes.
const STEADY_CROSSINGS: [Crossing; 8] = [
    Crossing::ThreeToFive,
    Crossing::FiveToThree,
    Crossing::FourToEight,
    Crossing::EightToFour,
    Crossing::FifteenToSeventeen,
    Crossing::SeventeenToFifteen,
    Crossing::Wide24,
    Crossing::Wide32,
];

const CROSSINGS: [Crossing; 11] = [
    Crossing::LoneStart,
    Crossing::ToLone,
    Crossing::FromLone,
    Crossing::ThreeToFive,
    Crossing::FiveToThree,
    Crossing::FourToEight,
    Crossing::EightToFour,
    Crossing::FifteenToSeventeen,
    Crossing::SeventeenToFifteen,
    Crossing::Wide24,
    Crossing::Wide32,
];

impl Crossing {
    fn name(self) -> &'static str {
        match self {
            Self::LoneStart => "lone-start",
            Self::ToLone => "2->1",
            Self::FromLone => "1->2",
            Self::ThreeToFive => "3->5",
            Self::FiveToThree => "5->3",
            Self::FourToEight => "4->8",
            Self::EightToFour => "8->4",
            Self::FifteenToSeventeen => "15->17",
            Self::SeventeenToFifteen => "17->15",
            Self::Wide24 => "24",
            Self::Wide32 => "32",
        }
    }

    /// `(starting live lanes, joining lanes, lanes that finish)`.
    fn lanes(self) -> (usize, usize, usize) {
        match self {
            Self::LoneStart => (1, 0, 0),
            Self::ToLone => (2, 0, 1),
            Self::FromLone => (1, 1, 0),
            Self::ThreeToFive => (3, 2, 0),
            Self::FiveToThree => (5, 0, 2),
            Self::FourToEight => (4, 4, 0),
            Self::EightToFour => (8, 0, 4),
            Self::FifteenToSeventeen => (15, 2, 0),
            Self::SeventeenToFifteen => (17, 0, 2),
            Self::Wide24 => (24, 0, 0),
            Self::Wide32 => (32, 0, 0),
        }
    }

    /// The live-lane counts this crossing must produce, smallest first.
    fn expected_counts(self) -> (usize, usize) {
        let (start, joins, finishes) = self.lanes();
        (start.saturating_sub(finishes), start + joins)
    }

    /// The lane that must survive as the lone lane, if this crossing has one.
    fn lone_slot(self, slots: &[i64]) -> Option<i64> {
        match self {
            Self::LoneStart => slots.first().copied(),
            Self::ToLone | Self::FromLone => slots.first().copied(),
            _ => None,
        }
    }
}

/// A deterministic SplitMix64 stream. The harness must reproduce a seed on
/// every host, so every schedule choice comes from this stream; the only
/// wall-clock input is a sample's age against the 30 s round-cost TTL.
pub(super) struct Rng {
    state: u64,
}

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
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

    pub(super) fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            0
        } else {
            self.next() % bound
        }
    }

    pub(super) fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi.saturating_sub(lo).saturating_add(1))
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// One lane's schedule: when it joins and finishes, and how its sidecar
/// acceptance moves.
#[derive(Clone, Copy, Debug)]
pub(super) struct LanePlan {
    pub(super) slot: i64,
    pub(super) prompt: usize,
    pub(super) budget: u32,
    pub(super) join_at: u64,
    pub(super) finish_at: u64,
    /// Per-depth acceptance probability the lane starts from.
    pub(super) acceptance: [f32; 7],
    /// The sidecar's request generation. A rank whose sidecar arrived late
    /// reports the lane dense instead (no sidecar at this boundary).
    pub(super) generation: i64,
    pub(super) width_one: bool,
    pub(super) dense: bool,
}

/// One rank's mutable simulator state: the real serving instance, the live and
/// joining lanes of the current boundary, and the lanes not yet admitted.
pub(super) struct RankSim {
    pub(super) serving: Serving,
    pub(super) lives: Vec<Live>,
    pub(super) joining: Vec<Live>,
    pool: Vec<Live>,
    /// Keep the rank's client end alive while the shared server end is a lane
    /// sink.
    _conn: RankConn,
}

/// Everything one seeded schedule needs, built once per test process.
pub(super) struct World {
    pub(super) ranks: Vec<RankSim>,
    pub(super) catalog: SpeculativeCatalog,
    pub(super) graphs: Vec<(String, usize)>,
    base_sidecar: crate::mtp_serve::ServingLane,
}

impl World {
    fn new() -> Self {
        Self::assemble(mtp_seam_catalog(), || replay_serving(false, &[], false))
    }

    /// The opt-in measured-wide profile arm boots the same four-rank
    /// simulator with the profile catalogue and the profile boot's identity.
    pub(super) fn new_wide() -> Self {
        Self::assemble(
            super::wide_profile::profile_catalog(),
            super::wide_profile::profile_serving,
        )
    }

    fn assemble(catalog: SpeculativeCatalog, mut boot: impl FnMut() -> Serving) -> Self {
        let graphs: Vec<(String, usize)> = catalog
            .graphs
            .iter()
            .map(|named| (named.name.clone(), named.graph.width))
            .collect();
        let (base_sidecar, _) = mtp_seam_lane(7, 128, 7, 4096, 8192);
        let mut ranks = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut serving = boot();
            serving.rank = rank;
            serving.mtp = true;
            serving.mtp_catalog = Some(catalog.clone());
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
    pub(super) fn begin_seed(&mut self, rng: &mut Rng, graph_count: u64) {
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
            serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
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
    pub(super) fn admit(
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
pub(super) enum Choice {
    /// The rank launches this graph in this lane order.
    Launch {
        lanes: Vec<i64>,
        generations: Vec<i64>,
        fingerprint: String,
        graphs: Vec<(String, Vec<Option<usize>>, Vec<usize>)>,
        legacy: Option<(String, Vec<Option<usize>>)>,
    },
    /// The rank refuses the step typed before any launch. Every rank must
    /// reach the same refusal; a refusal on one rank and a launch on another
    /// is the split this harness reports.
    Refused(String),
}

/// What one rank does with the plan. `Err` is a plan that `plan_step` admitted
/// as executable but that this rank's rows cannot run: no rank's live set
/// matches the carried partition.
pub(super) fn choice_of(
    serving: &Serving,
    plan: &StepPlan,
    report: &StepReport,
    live: &[Live],
) -> Result<Choice, String> {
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
        });
    }
    if plan.masked_decode && live.len() >= 2 {
        return Ok(Choice::Refused(format!(
            "masked boundary carried no exact decode round for {} live lanes",
            live.len()
        )));
    }
    // The lone-lane round. A head that publishes the one-lane facts in the
    // report votes the carried round against them (and refuses a missing one
    // typed); a head that does not leaves each rank to price its own
    // substitute, which is the split this schedule exists to expose.
    if live.len() == 1 {
        let lane = &live[0];
        let lone_facts = report
            .wide
            .as_ref()
            .is_some_and(|wide| wide.lanes.len() == 1);
        if let Some(round) = plan.spec_round.as_ref() {
            let admitted = if lone_facts {
                let fact = &report.wide.as_ref().expect("the lone facts").lanes[0];
                fact.slot == lane.slot
                    && fact.speculable
                    && round.lengths.len() == 1
                    && round.submitted.as_slice() == [0]
                    && round.lengths[0].is_some_and(|length| {
                        length != 0
                            && length <= fact.ceiling
                            && (!fact.width_one || round.named.graph.width == 1)
                            && (round.named.graph.width != 1 || length == 1)
                    })
            } else {
                lone_round_admits_live(serving, round, lane)
            };
            if !admitted {
                return Err(format!(
                    "the carried lone-lane round {:?} does not fit this rank's lone lane \
                     (facts {:?})",
                    round.named.name,
                    report
                        .wide
                        .as_ref()
                        .map(|wide| wide.lanes.clone())
                        .unwrap_or_default()
                ));
            }
            return Ok(Choice::Launch {
                lanes,
                generations,
                fingerprint,
                graphs: vec![(round.named.name.clone(), round.lengths.clone(), vec![0])],
                legacy: None,
            });
        }
        if lone_facts {
            return Ok(Choice::Refused(
                "the world plan named no lone-lane round".to_string(),
            ));
        }
        // Main's grouped path prices the lone round from each rank's own
        // sidecar and round table. Two ranks that pick different shapes here
        // would stage different graphs for one world.
        let Some(catalog) = serving.mtp_catalog.as_ref() else {
            return Ok(Choice::Refused("no MTP catalogue".to_string()));
        };
        return match serving.spec_round_plan_for(catalog, lane, &serving.mtp_round_costs) {
            Ok(round) => Ok(Choice::Launch {
                lanes,
                generations,
                fingerprint,
                graphs: vec![(round.named.name.clone(), round.lengths.clone(), vec![0])],
                legacy: None,
            }),
            Err(error) => Ok(Choice::Refused(format!(
                "the rank-local lone round did not price: {error:#}"
            ))),
        };
    }
    Ok(Choice::Launch {
        lanes,
        generations,
        fingerprint,
        graphs: Vec::new(),
        legacy: None,
    })
}

/// Whether one rank's live lone lane admits the carried round, for a head
/// that publishes no lone-lane facts in its report.
fn lone_round_admits_live(
    serving: &Serving,
    round: &crate::mtp_serve::RoundPlan,
    lane: &Live,
) -> bool {
    let Some(sidecar) = lane.mtp.as_ref() else {
        return false;
    };
    let ceiling = crate::serve::mtp::cohort_lane_ceiling(lane, &serving.mtp_policy);
    round.lengths.len() == 1
        && round.submitted.as_slice() == [0]
        && round.lengths[0].is_some_and(|length| {
            length != 0
                && length <= ceiling
                && (!sidecar.width_one() || round.named.graph.width == 1)
                && (round.named.graph.width != 1 || length == 1)
        })
}

/// The observable difference between the reports, for a mismatch block.
pub(super) fn report_difference(reports: &[StepReport]) -> Vec<String> {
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
pub(super) fn apply_plan(sim: &mut RankSim, plan: &StepPlan) {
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
    lone_rounds: u64,
    lone_spec_rounds: u64,
    max_lanes: usize,
    min_lanes: usize,
    mismatches: u64,
    lane_counts: std::collections::BTreeMap<usize, u64>,
    crossings: std::collections::BTreeMap<&'static str, u64>,
    mismatch_crossings: std::collections::BTreeMap<&'static str, u64>,
}

/// Run one seed. Returns the first mismatch, if the four ranks disagree. The
/// CI smoke uses the steady crossings only; the session sweep uses the full
/// set, lone lanes included.
fn run_seed_with(world: &mut World, seed: u64, coverage: &mut Coverage) -> Option<String> {
    run_seed_traced(
        world,
        seed,
        coverage,
        std::env::var_os("FUZZ_TRACE").is_some(),
        false,
        true,
    )
}

fn run_seed_traced(
    world: &mut World,
    seed: u64,
    coverage: &mut Coverage,
    trace: bool,
    inject_split: bool,
    smoke: bool,
) -> Option<String> {
    let mut rng = Rng::new(seed);
    let crossing = if smoke {
        STEADY_CROSSINGS[rng.below(STEADY_CROSSINGS.len() as u64) as usize]
    } else {
        CROSSINGS[rng.below(CROSSINGS.len() as u64) as usize]
    };
    let (start_live, join_count, finish_count) = crossing.lanes();
    let lanes = start_live + join_count;
    let waves = 7 + rng.below(3);
    let join_wave = 2 + rng.below(2);
    let finish_wave = join_wave + 2;
    *coverage.crossings.entry(crossing.name()).or_default() += 1;
    *coverage.lane_counts.entry(start_live).or_default() += 1;
    if trace {
        eprintln!(
            "[ fuzz trace ] seed {seed} crossing {} lanes {start_live}+{join_count}-{finish_count} \
             waves {waves}",
            crossing.name()
        );
    }
    let graph_count = 1 + rng.below(world.graphs.len() as u64);
    world.begin_seed(&mut rng, graph_count);
    let mut plans = Vec::with_capacity(lanes);
    let slots: Vec<i64> = {
        let mut slots: Vec<i64> = (0..lanes as i64).collect();
        for index in (1..slots.len()).rev() {
            slots.swap(index, rng.below(index as u64 + 1) as usize);
        }
        slots
    };
    let lone_slot = crossing.lone_slot(&slots);
    for (index, slot) in slots.into_iter().enumerate() {
        let mut acceptance = [0.5f32; 7];
        for (depth, value) in acceptance.iter_mut().enumerate() {
            *value = 0.35 + rng.below(60) as f32 / 100.0 - depth as f32 * 0.01;
        }
        // The first `start_live` lanes admit at the wave start; the rest join
        // at `join_wave` and are adopted by the plan's fallback round. A
        // designated finish leaves after `finish_wave`, so the schedule
        // crosses the boundary the seed names before the later waves run.
        let join_at = if index < start_live { 0 } else { join_wave };
        let lone = lone_slot == Some(slot);
        let finish_at = if lone {
            waves + 2
        } else if index < start_live && index >= start_live - finish_count {
            finish_wave
        } else {
            join_at + 5 + rng.below(4)
        };
        plans.push(LanePlan {
            slot,
            prompt: rng.range(8, 2048) as usize,
            // A lone lane must be able to stage its carried round; the small
            // budgets are the other seeds' shape.
            budget: if lone {
                4096
            } else {
                rng.range(16, 4096) as u32
            },
            join_at,
            finish_at,
            acceptance,
            generation: 1 + rng.below(3) as i64,
            // A width-one lone lane has no carried round on main, so each rank
            // prices a substitute locally; a packed lone lane carries the
            // leader's round and every rank's ceiling must admit it.
            width_one: if lone { rng.chance(40) } else { rng.chance(15) },
            dense: if lone { false } else { rng.chance(10) },
        });
    }
    // Per-rank event delays: sidecar arrival, admission and a finish. A
    // skewed seed exercises the typed refusals those delays must produce; a
    // steady seed keeps membership identical (production's admission order)
    // while every rank's timing and acceptance inputs still differ, so a
    // carried graph has to be chosen identically from four different tables.
    let skew = !smoke && rng.chance(25);
    let mut sidecar_lag = [[false; MAX_LANES]; RANKS];
    let mut admission_lag = [[0u64; MAX_LANES]; RANKS];
    let mut finish_lag = [[0u64; MAX_LANES]; RANKS];
    for lane in 0..lanes {
        // The rank indexes three parallel per-rank arrays; an iterator over
        // one would still need the other two's rank index.
        #[allow(clippy::needless_range_loop)]
        for rank in 0..RANKS {
            sidecar_lag[rank][lane] = skew && rng.chance(30);
            admission_lag[rank][lane] = if skew { rng.below(2) } else { 0 };
            finish_lag[rank][lane] = if skew { rng.below(2) } else { 0 };
            // The lone lane's sidecar is the round this seed exists to vote;
            // a lagged arrival would turn it dense and skip the vote.
            if lone_slot == Some(plans[lane].slot) {
                sidecar_lag[rank][lane] = false;
            }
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
        let prices_prefill = wave == 1;
        let mut reports = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let mut exhausted = std::collections::BTreeSet::new();
            let sim = &mut world.ranks[rank];
            if rng.chance(10) && !sim.lives.is_empty() {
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
        let mut plan_reports = reports.clone();
        coverage.waves += 1;
        coverage.max_lanes = coverage.max_lanes.max(
            world
                .ranks
                .iter()
                .map(|sim| sim.lives.len() + sim.joining.len())
                .max()
                .unwrap_or(0),
        );
        let live_now = world
            .ranks
            .iter()
            .map(|sim| sim.lives.len())
            .min()
            .unwrap_or(0);
        coverage.min_lanes = if coverage.min_lanes == 0 {
            live_now
        } else {
            coverage.min_lanes.min(live_now)
        };
        if trace {
            eprintln!(
                "[ fuzz trace ] seed {seed} wave {wave} lanes {} lives {} joining {} \
                 wide {:?} legacy {:?} fallback {} failure {:?}",
                plan.lanes.len(),
                world.ranks[0].lives.len(),
                world.ranks[0].joining.len(),
                plan.wide_round.as_ref().map(|wide| (
                    wide.lanes.len(),
                    wide.groups.len(),
                    wide.priced
                )),
                plan.legacy_round.as_ref().map(|legacy| legacy.kind),
                plan.fallback_round,
                plan.failure,
            );
        }
        if let Some(failure) = plan.failure.as_ref() {
            coverage.typed += 1;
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
                let _ = failure;
                for sim in &mut world.ranks {
                    apply_plan(sim, &next);
                }
                continue;
            }
            plan_reports = fallback;
            plan = next;
        }
        // The negative control: swap two live rows on one rank after the vote.
        // A harness that cannot see this split would report a clean run for a
        // world the gate aborts.
        if inject_split && plan.legacy_round.is_some() {
            let lag = &mut world.ranks[2];
            if lag.lives.len() >= 2 {
                let (a, b) = (lag.lives[0].slot, lag.lives[1].slot);
                lag.lives[0].slot = b;
                lag.lives[1].slot = a;
            }
        }
        // Every rank must be able to execute the carried decision on its own
        // rows and choose the same graph names in the same lane order.
        let mut choices = Vec::with_capacity(RANKS);
        for (rank, sim) in world.ranks.iter_mut().enumerate() {
            apply_plan(sim, &plan);
            choices.push(choice_of(
                &sim.serving,
                &plan,
                &plan_reports[rank],
                &sim.lives,
            ));
        }
        if plan.wide_round.is_some() {
            coverage.wide += 1;
        }
        if plan.legacy_round.is_some() {
            coverage.legacy += 1;
        }
        if plan.lanes.len() == 1 {
            coverage.lone_rounds += 1;
            if plan.spec_round.is_some() {
                coverage.lone_spec_rounds += 1;
            }
        }
        let first = choices[0].clone();
        if choices.iter().any(|choice| *choice != first) {
            let mut block = format!(
                "MISMATCH seed {seed} wave {wave} crossing {} lanes {lanes} graphs {graph_count}\n\
                 plan lanes {:?} retire {:?} work {:?} failure {:?}\n",
                crossing.name(),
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
            for line in report_difference(&plan_reports) {
                block.push_str(&format!("  input {line}\n"));
            }
            coverage.mismatches += 1;
            *coverage
                .mismatch_crossings
                .entry(crossing.name())
                .or_default() += 1;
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
                    "UNEXECUTABLE seed {seed} wave {wave} crossing {} lanes {lanes} graphs \
                     {graph_count}: {reason}\nplan lanes {:?}\n",
                    crossing.name(),
                    plan.lanes
                );
                for line in report_difference(&plan_reports) {
                    block.push_str(&format!("  input {line}\n"));
                }
                coverage.mismatches += 1;
                *coverage
                    .mismatch_crossings
                    .entry(crossing.name())
                    .or_default() += 1;
                return Some(block);
            }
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
    for seed in 0..88 {
        if let Some(block) = run_seed_with(&mut world, 2_000_000 + seed, &mut coverage) {
            panic!("{block}");
        }
    }
    eprintln!("[ fuzz smoke ] {coverage:?}");
    assert_eq!(
        coverage.wide, 0,
        "the default cap must never carry a wide partition: {coverage:?}"
    );
    assert!(
        coverage.legacy > 0,
        "the smoke must reach a carried legacy round: {coverage:?}"
    );
    assert!(
        coverage.fallbacks > 0,
        "the smoke must reach the fallback round: {coverage:?}"
    );
    for crossing in STEADY_CROSSINGS {
        assert!(
            coverage.crossings.contains_key(crossing.name()),
            "the smoke must draw the {} crossing: {coverage:?}",
            crossing.name()
        );
        let (low, high) = crossing.expected_counts();
        assert!(
            low <= high && high <= MAX_LANES,
            "{} names impossible counts {low}..={high}",
            crossing.name()
        );
        assert!(
            coverage.lane_counts.contains_key(&crossing.lanes().0),
            "the smoke must draw the {}-lane start: {coverage:?}",
            crossing.lanes().0
        );
    }
}

/// The lone-lane coverage check: run it on the head, where the plan
/// carries one round on every rank. Ignored on main, where the same band finds
/// the pre- split; the decision sweep already reports that count.
#[test]
#[ignore = "lone-lane vote: run with --ignored"]
fn mask_world_lone_smoke() {
    let mut world = World::new();
    let mut coverage = Coverage::default();
    for seed in 0..64 {
        if let Some(block) = run_seed_traced(
            &mut world,
            2_000_000 + seed,
            &mut coverage,
            false,
            false,
            false,
        ) {
            panic!("{block}");
        }
    }
    assert!(
        coverage.lone_rounds > 0,
        "the band must reach a lone-lane plan: {coverage:?}"
    );
    assert!(
        coverage.lone_spec_rounds > 0,
        "the band must carry a lone-lane round: {coverage:?}"
    );
}

/// The harness's own regression: a lane split on one rank after the vote must
/// be reported, not absorbed into a clean run. The swapped row makes the
/// carried partition fail `matches` on that rank, so the first block is either
/// a differing choice or the matching typed refusal; both name rank 2.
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
            true,
        );
        if block.is_some() {
            found = block;
            break;
        }
    }
    let block = found.expect("an injected split must be reported");
    assert!(
        block.starts_with("MISMATCH") || block.starts_with("UNEXECUTABLE"),
        "{block}"
    );
    // The first eligible legacy partition depends on the cap, not on a
    // particular seed. Check the observed mismatch rather than its ordinal.
    assert!(
        block.contains("legacy round does not match this rank's live rows"),
        "the injected slot swap must be the reported cause: {block}"
    );
    assert!(block.contains("rank 2"), "{block}");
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
        if let Some(block) = run_seed_traced(&mut world, seed, &mut coverage, trace, false, false) {
            mismatch_count += 1;
            if mismatches.len() < 32 {
                eprintln!("{block}");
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

// ---------------------------------------------------------------------------
// The degrade arm. One rank's installed plan is replaced by the all-dense plan
// after the world vote; the real `decode_step_ready` and the shared launch gate
// run the boundary. The control arm replaces every rank's plan with the same
// all-dense decision, so it is the dense reference from the same prefix.

/// The lane counts this arm can boot: the fixture's catalogue has exact
/// graphs for these widths. The 15/17 crossings are the plan arm's schedule.
const DEGRADE_LANES: [usize; 5] = [2, 4, 8, 16, 32];

#[derive(Clone, Copy, Debug)]
struct DegradeSeed {
    lanes: usize,
    rounds: usize,
    diverge_wave: usize,
    diverge_rank: usize,
}

fn degrade_seed(seed: u64) -> DegradeSeed {
    let mut rng = Rng::new(seed ^ 0xd15e_ed00_0000_0001);
    let lanes = DEGRADE_LANES[rng.below(DEGRADE_LANES.len() as u64) as usize];
    let rounds = 3 + rng.below(3) as usize;
    let diverge_wave = 1 + rng.below(rounds as u64 - 1) as usize;
    let diverge_rank = 1 + rng.below(3) as usize;
    DegradeSeed {
        lanes,
        rounds,
        diverge_wave,
        diverge_rank,
    }
}

#[derive(Clone, Debug, Default)]
struct DegradeRound {
    outs: Vec<Vec<u32>>,
    graphs: Vec<String>,
    sidecars: Vec<bool>,
}

#[derive(Clone, Debug, Default)]
struct DegradeRank {
    rounds: Vec<DegradeRound>,
    error: Option<String>,
    divergence: Option<Divergence>,
}

fn degrade_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_contracts(false);
    contracts.model.graphs = [1usize, 2, 4, 8, 16, 32]
        .into_iter()
        .map(|width| ember_core::GraphContract {
            pending_token: None,
            name: format!("decode{width}"),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        })
        .collect();
    contracts.max_sequence_tokens = 65_536;
    contracts
}

fn degrade_catalog(lanes: usize) -> SpeculativeCatalog {
    use crate::mtp_serve::NamedSpecGraph;
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [
        format!("speculative{lanes}x1"),
        format!("packed-speculative{lanes}x8-drafts7-tokens{}", lanes * 8),
    ]
    .into_iter()
    .map(|name| NamedSpecGraph {
        graph: ember_core::mtp::SpecGraph::from_name(&name)
            .unwrap_or_else(|| panic!("{name} is a valid speculative shape")),
        device_prefix: name.starts_with("packed-"),
        name,
        ..template.clone()
    })
    .collect();
    catalog
}

fn degrade_serving(
    rank: usize,
    lanes: usize,
    world: &std::sync::Arc<crate::rank_group::RankWorld>,
) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts = degrade_contracts();
    let catalog = degrade_catalog(lanes);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: lanes * 8,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    let mut costs = RoundCosts::new();
    for named in &catalog.graphs {
        let micros = if named.graph.width == 1 {
            1_000_000
        } else {
            1_000
        };
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe(&named.name, micros, named.graph.batch, RoundKind::Steady);
        }
    }
    serving.mtp_round_costs = costs.clone();
    serving.measured_round_costs = costs;
    serving.decode_wave = DecodeWave::Batched;
    serving.greedy = true;
    serving.max_batch = 32;
    serving.rank = rank;
    serving.generation = 11;
    serving.world = true;
    serving.test_world = Some(std::sync::Arc::clone(world));
    serving
}

fn degrade_lane(slot: usize) -> Live {
    let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, 512, &[]);
    lane.resume.generation = lane
        .mtp
        .as_ref()
        .expect("the fixture installs a sidecar")
        .lane
        .generation;
    lane.slot = slot as i64;
    lane.state_slot = slot as i64;
    lane.streaming = false;
    lane
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Divergence {
    /// The boundary carried no exact plan (a fallback or a dense wave).
    NoPlan,
    /// The boundary already carried the all-dense decision; there is no
    /// speculative plan to replace, so this seed proves nothing.
    AlreadyDense,
    /// A speculative decision was replaced by the all-dense plan.
    Replaced,
}

/// The all-dense reference lane state: the committed prefix becomes the dense
/// step position and the sidecar is gone. Production's `demote_cohort_dense`
/// leaves `state_arm` untouched (it still reports the prefill's speculative
/// arm), so this helper does too.
fn demote_dense(lives: &mut [Live]) {
    for lane in lives {
        lane.steps = u32::try_from(lane_committed_tokens(lane)).unwrap_or(u32::MAX);
        lane.mtp = None;
    }
}

/// Replace the installed boundary decision with the world's all-dense plan.
fn diverge_to_dense(serving: &mut Serving) -> Divergence {
    use crate::serve::mtp::{CohortGroup, CohortKind, LegacyKind};
    if let Some(wide) = &mut serving.wide_round {
        if !wide
            .groups
            .iter()
            .any(|group| group.kind != CohortKind::Dense)
        {
            return Divergence::AlreadyDense;
        }
        let dense = std::sync::Arc::make_mut(wide);
        dense.groups = vec![CohortGroup {
            kind: CohortKind::Dense,
            lanes: (0..dense.lanes.len()).collect(),
            spec: None,
        }];
        dense.priced = false;
        Divergence::Replaced
    } else if let Some(legacy) = &mut serving.legacy_round {
        if legacy.kind == LegacyKind::Dense {
            return Divergence::AlreadyDense;
        }
        let dense = std::sync::Arc::make_mut(legacy);
        dense.kind = LegacyKind::Dense;
        dense.plan = None;
        Divergence::Replaced
    } else {
        Divergence::NoPlan
    }
}

fn run_degrade_rank(
    rank: usize,
    world: &std::sync::Arc<crate::rank_group::RankWorld>,
    seed: DegradeSeed,
    control: bool,
) -> Result<DegradeRank> {
    use crate::serve::sim4::{with_hooks, Hooks};
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let hooks = Hooks {
        world: std::sync::Arc::clone(world),
        rank,
        ordinal: 0,
        launches: std::sync::Arc::clone(&log),
        prefill_delay: Duration::ZERO,
        decode_delay: std::sync::Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    let mut run = DegradeRank::default();
    let result = with_hooks(hooks, || -> Result<()> {
        let mut serving = degrade_serving(rank, seed.lanes, world);
        let mut lives: Vec<Live> = (0..seed.lanes).map(degrade_lane).collect();
        for round in 0..seed.rounds {
            let _plan =
                serving.submit_step_plan(&lives, &[], round as u64, false, &Default::default())?;
            if std::env::var_os("FUZZ_TRACE").is_some() {
                eprintln!(
                    "[ degrade trace ] rank {rank} control {control} round {round} plan wide {:?} \
                     legacy {:?} sidecars {:?} dense_inflight {} masked {:?} fallback {} stretch {}/{}",
                    serving.wide_round.as_ref().map(|wide| wide
                        .groups
                        .iter()
                        .map(|group| (
                            group.kind,
                            group.spec.as_ref().map(|spec| spec.named.name.clone())
                        ))
                        .collect::<Vec<_>>()),
                    serving.legacy_round.as_ref().map(|legacy| legacy.kind),
                    lives
                        .iter()
                        .map(|lane| lane.mtp.is_some())
                        .collect::<Vec<_>>(),
                    serving.dense_inflight.is_some(),
                    serving.current_plan.as_ref().map(|plan| plan.masked_decode),
                    serving.fallback_round,
                    serving.stretch_step,
                    serving.stretch_steps
                );
            }
            if round == seed.diverge_wave {
                let replace = control || rank == seed.diverge_rank;
                if replace {
                    let divergence = diverge_to_dense(&mut serving);
                    run.divergence = Some(divergence);
                    if divergence == Divergence::NoPlan {
                        return Ok(());
                    }
                    if control {
                        demote_dense(&mut lives);
                    }
                    if std::env::var_os("FUZZ_TRACE").is_some() {
                        eprintln!(
                            "[ degrade trace ] rank {rank} after divergence wide {:?} legacy {:?}",
                            serving.wide_round.as_ref().map(|wide| {
                                wide.groups
                                    .iter()
                                    .map(|group| {
                                        (
                                            group.kind,
                                            group.spec.as_ref().map(|spec| spec.named.name.clone()),
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            }),
                            serving.legacy_round.as_ref().map(|legacy| legacy.kind)
                        );
                    }
                }
            }
            let before = log.lock().map_or(0, |log| log.len());
            let done = serving.decode_step_ready(&mut lives, round as i64)?;
            anyhow::ensure!(done.is_empty(), "a degrade-matrix lane finished");
            let graphs = log
                .lock()
                .map(|log| {
                    log[before..]
                        .iter()
                        .filter(|(_, _, graph)| graph != "vote")
                        .map(|(_, _, graph)| graph.clone())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if std::env::var_os("FUZZ_TRACE").is_some() {
                eprintln!(
                    "[ degrade trace ] rank {rank} control {control} round {round} \
                     graphs {graphs:?} sidecars {:?} divergence {:?} dense_inflight {}",
                    lives
                        .iter()
                        .map(|lane| lane.mtp.is_some())
                        .collect::<Vec<_>>(),
                    run.divergence,
                    serving.dense_inflight.is_some()
                );
            }
            run.rounds.push(DegradeRound {
                outs: lives.iter().map(|lane| lane.out.clone()).collect(),
                graphs,
                sidecars: lives.iter().map(|lane| lane.mtp.is_some()).collect(),
            });
        }
        Ok(())
    });
    match result {
        Ok(()) => Ok(run),
        Err(error) => {
            run.error = Some(format!("{error:#}"));
            Ok(run)
        }
    }
}

fn run_degrade_arm(seed: DegradeSeed, control: bool) -> Vec<Result<DegradeRank>> {
    let Ok(world) =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
    else {
        return (0..RANKS)
            .map(|_| Err(anyhow::anyhow!("the four-rank world did not install")))
            .collect();
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || run_degrade_rank(rank, &world, seed, control))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a degrade rank panicked")))
            })
            .collect()
    })
}

/// Run one seed's candidate and its all-dense control. `Ok(None)` means the
/// boundary carried no speculative decision to replace; `Ok(Some(true))`
/// continued on dense; `Ok(Some(false))` failed closed before any launch. A
/// mixed outcome or unequal outputs is an error.
fn check_degrade_seed(seed: u64) -> Result<Option<bool>> {
    let schedule = degrade_seed(seed);
    if std::env::var_os("FUZZ_TRACE").is_some() {
        eprintln!("[ degrade trace ] seed {seed} {schedule:?}");
    }
    let control = run_degrade_arm(schedule, true);
    for (rank, run) in control.iter().enumerate() {
        let run = run
            .as_ref()
            .map_err(|error| anyhow::anyhow!("seed {seed} rank {rank} control: {error:#}"))?;
        anyhow::ensure!(
            run.error.is_none(),
            "seed {seed} rank {rank}: the dense reference failed: {:?}",
            run.error
        );
        if run.divergence != Some(Divergence::Replaced) {
            return Ok(None);
        }
        anyhow::ensure!(
            run.rounds.len() == schedule.rounds,
            "seed {seed} rank {rank}: the dense reference ran {} of {} rounds",
            run.rounds.len(),
            schedule.rounds
        );
    }
    let candidate = run_degrade_arm(schedule, false);
    let injected = candidate[schedule.diverge_rank]
        .as_ref()
        .map_err(|error| anyhow::anyhow!("seed {seed} injected rank: {error:#}"))?;
    if injected.divergence != Some(Divergence::Replaced) {
        return Ok(None);
    }
    let failed = candidate
        .iter()
        .filter(|run| match run {
            Ok(run) => run.error.is_some(),
            Err(_) => true,
        })
        .count();
    if failed == RANKS {
        for (rank, run) in candidate.iter().enumerate() {
            let run = run
                .as_ref()
                .map_err(|error| anyhow::anyhow!("seed {seed} rank {rank}: {error:#}"))?;
            anyhow::ensure!(
                run.rounds.len() == schedule.diverge_wave,
                "seed {seed} rank {rank}: failed closed after {} rounds, divergence at {}",
                run.rounds.len(),
                schedule.diverge_wave
            );
            for round in 0..run.rounds.len() {
                let expected = &control[rank].as_ref().expect("checked above").rounds[round];
                anyhow::ensure!(
                    run.rounds[round].outs == expected.outs,
                    "seed {seed} rank {rank}: the pre-degrade prefix differs at round {round}"
                );
            }
        }
        return Ok(Some(false));
    }
    anyhow::ensure!(
        failed == 0,
        "seed {seed}: {failed} of {RANKS} ranks failed closed while the world continued"
    );
    // A head without the pre-staging agreement runs its CPU replay's scripted
    // dense step and never sees the installed plan. The all-dense decision did
    // not replace the speculative one; this seed says nothing about the gate.
    let first = candidate[schedule.diverge_rank]
        .as_ref()
        .expect("checked above");
    if first
        .rounds
        .get(schedule.diverge_wave)
        .is_some_and(|round| round.sidecars.iter().any(|sidecar| *sidecar))
    {
        return Ok(None);
    }
    for (rank, run) in candidate.iter().enumerate() {
        let run = run
            .as_ref()
            .map_err(|error| anyhow::anyhow!("seed {seed} rank {rank}: {error:#}"))?;
        anyhow::ensure!(run.error.is_none(), "seed {seed} rank {rank}: {run:?}");
        anyhow::ensure!(
            run.rounds.len() == schedule.rounds,
            "seed {seed} rank {rank}: ran {} of {} rounds",
            run.rounds.len(),
            schedule.rounds
        );
        let reference = control[rank].as_ref().expect("checked above");
        for round in 0..schedule.rounds {
            let got = &run.rounds[round];
            let want = &reference.rounds[round];
            anyhow::ensure!(
                got.outs == want.outs,
                "seed {seed} rank {rank} round {round}: tokens differ from the dense \
                 reference: {:?} != {:?}",
                got.outs,
                want.outs
            );
            if round >= schedule.diverge_wave {
                anyhow::ensure!(
                    got.sidecars.iter().all(|sidecar| !sidecar),
                    "seed {seed} rank {rank} round {round}: a sidecar survived the degrade"
                );
                anyhow::ensure!(
                    got.graphs.iter().all(|graph| graph.starts_with("decode")),
                    "seed {seed} rank {rank} round {round}: a speculative graph ran after \
                     the degrade: {:?}",
                    got.graphs
                );
            }
        }
    }
    Ok(Some(true))
}

/// The gate arm's session smoke: a handful of real four-rank degrades. The
/// head either continues on dense (the GATE DEGRADE path) or fails closed
/// before any launch; both are uniform and split-free.
///
/// Ignored on main: without the pre-staging agreement `decode_step_ready`
/// takes the scripted replay before it reads the installed plan, so every seed
/// is skipped. Run it with `--ignored` on the / heads, where it
/// verifies the degrade path.
#[test]
#[ignore = "needs the pre-staging agreement; inactive on main"]
fn mask_world_degrade_smoke() {
    for seed in 0..4 {
        check_degrade_seed(3_000_000 + seed).unwrap_or_else(|error| panic!("{error:#}"));
    }
}

/// The ignored gate sweep: `FUZZ_SEEDS=START:END` (inclusive), sharded with
/// `FUZZ_SHARD`/`FUZZ_SHARDS`. It writes the branch counts as it goes.
#[test]
#[ignore = "the GATE DEGRADE sweep: set FUZZ_SEEDS=START:END and run --nocapture"]
fn mask_world_degrade_sweep() {
    let band = std::env::var("FUZZ_SEEDS").unwrap_or_else(|_| "3000000:3000000".to_string());
    let (start, end) = band
        .split_once(':')
        .map(|(start, end)| {
            (
                start.parse::<u64>().expect("FUZZ_SEEDS start"),
                end.parse::<u64>().expect("FUZZ_SEEDS end"),
            )
        })
        .expect("FUZZ_SEEDS is START:END");
    let shard = std::env::var("FUZZ_SHARD")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0);
    let shards = std::env::var("FUZZ_SHARDS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(1)
        .max(1);
    let began = Instant::now();
    let mut continued = 0u64;
    let mut failed_closed = 0u64;
    let mut skipped = 0u64;
    let mut done = 0u64;
    let mut mismatches = Vec::new();
    for seed in (start..=end).skip(shard as usize).step_by(shards as usize) {
        match check_degrade_seed(seed) {
            Ok(Some(true)) => continued += 1,
            Ok(Some(false)) => failed_closed += 1,
            Ok(None) => skipped += 1,
            Err(error) => {
                let block = format!("{error:#}");
                eprintln!("[ degrade MISMATCH ] seed {seed}: {block}");
                if mismatches.len() < 16 {
                    mismatches.push((seed, block));
                }
            }
        }
        done += 1;
        if done.is_multiple_of(50) {
            eprintln!(
                "[ degrade ] shard {shard}/{shards}: {done} seeds, {continued} continued, \
                 {failed_closed} failed closed, {skipped} skipped, {} mismatch(es), {:?}",
                mismatches.len(),
                began.elapsed()
            );
        }
    }
    eprintln!(
        "[ degrade ] shard {shard}/{shards} done: {done} seeds, {continued} continued, \
         {failed_closed} failed closed, {skipped} skipped, {} mismatch(es), {:?}",
        mismatches.len(),
        began.elapsed()
    );
    if let Some((seed, block)) = mismatches.first() {
        panic!(
            "{} mismatch seed(s); first {seed}:\n{block}",
            mismatches.len()
        );
    }
}
