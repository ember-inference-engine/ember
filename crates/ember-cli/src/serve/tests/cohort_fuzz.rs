//! Randomised four-rank cohort-mask schedules (david/ember#603 FUZZ THE WORLD).
//!
//! One seed is one schedule: four real [`Serving`] ranks share one real
//! [`crate::rank_group::RankWorld`] board and gate, mask policy on, and every
//! wave draws its live lanes from {8, 12, 16, 24, 32}. Lanes join and finish
//! between waves, each rank observes its own acceptance rings, its own round
//! times and its own admission wait, and each lane draws an acceptance from 0
//! to 7 accepted drafts.
//!
//! The assertion is the one #850 exists for: after the boundary and its
//! fallback round, every rank must carry the **same** graph and the **same**
//! ordered lane slots. A masked multi-lane boundary that carries no exact
//! round is the fail-closed path production takes when the world has no plan;
//! the harness reports it too, because a valid random schedule must not reach
//! it.
//!
//! Ignored by default: it is an exploration/fuzz harness, not the PR gate. Run
//! it by hand with a seed range:
//!
//! ```text
//! SIM4_COHORT_FUZZ_SEEDS=0-9999 tools/cohort-fuzz
//! ```
//!
//! Scope: the harness asserts the world's carried decision and the gate
//! identity every rank derives from it. It does not stage a device graph;
//! #850's `ml9_post_join_skewed_ranks_choose_one_exact_graph_and_mask` and the
//! SIM4 tests cover the executor seam.
//!
//! `SIM4_COHORT_FUZZ_WAVES` bounds one schedule's waves (default 6).
//! `SIM4_COHORT_FUZZ_REPORT=1` prints every distinct mismatch and keeps going;
//! without it the first mismatch panics with the seed, the wave and all four
//! ranks' choices and inputs.

use super::*;
use crate::mtp_serve::{
    AcceptanceProfile, DenseFallbackPolicy, NamedSpecGraph, RoundCosts, RoundKind,
    SpeculativeCatalog, VerificationPolicy,
};
use crate::serve::mtp::{CohortKind, CohortPlan};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

/// The lane pool one rank owns for a whole run. A schedule may retire a lane
/// and admit a fresh one; a retired lane is never reused, so the pool needs
/// headroom above the widest live wave (32).
const LANE_POOL: usize = 48;
/// The live counts the ticket names.
const LANE_COUNTS: [usize; 5] = [8, 12, 16, 24, 32];
/// Captured drafts per lane.
const DRAFTS: usize = 7;
/// One rank's gate ordinal band per wave. Every wave uses a disjoint band so
/// two waves never share an ordinal.
const GATE_ORDINALS_PER_WAVE: u64 = 64;
/// Group entries each wave, after the vote entry. The harness always submits
/// this many so a rank with a missing group cannot park its peers at an
/// ordinal they never reach. A 32-lane wave cannot have more than 32
/// non-empty disjoint groups, so this is the exact upper bound.
const GATE_GROUPS_PER_WAVE: usize = 32;

/// SplitMix64: deterministic, cheap and enough for schedule draws.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        debug_assert!(lo <= hi);
        if hi == lo {
            lo
        } else {
            lo + self.next_u64() % (hi - lo + 1)
        }
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.range(0, 99) < percent
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let swap = self.range(0, index as u64) as usize;
            values.swap(index, swap);
        }
    }
}

/// One lane's fixed shape and its true acceptance. The shape is world-visible
/// (every rank builds the same lane); the acceptance is only the population
/// draw the per-rank acceptance rings start from.
#[derive(Clone, Copy)]
struct LaneSpec {
    prompt: usize,
    budget: usize,
    acceptance: u8,
    width_one: bool,
}

/// One wave's membership. `lives` is the boundary report's set (retired lanes
/// still present, marked gone); `joining` is the set whose prefills priced the
/// wave start; `actual` is the post-boundary decode set.
struct Wave {
    step: u64,
    prefill: bool,
    lives: Vec<usize>,
    joining: Vec<usize>,
    retired: Vec<usize>,
    actual: Vec<usize>,
}

struct Schedule {
    generation: u64,
    lanes: Vec<LaneSpec>,
    waves: Vec<Wave>,
}

fn schedule(seed: u64, waves: usize) -> Schedule {
    let mut rng = Rng::new(seed ^ 0x4646_555a_5a00_0001);
    let mut lanes = Vec::with_capacity(LANE_POOL);
    for _ in 0..LANE_POOL {
        lanes.push(LaneSpec {
            prompt: 33 + rng.range(0, 80) as usize,
            budget: 2 + rng.range(0, 52) as usize,
            acceptance: rng.range(0, 7) as u8,
            width_one: rng.chance(4),
        });
    }
    let mut order: Vec<usize> = (0..LANE_POOL).collect();
    rng.shuffle(&mut order);
    let mut next = 0usize;
    let initial = LANE_COUNTS[rng.range(0, LANE_COUNTS.len() as u64 - 1) as usize];
    let mut lives: Vec<usize> = order[..initial].to_vec();
    next += initial;
    let mut schedule_waves = Vec::with_capacity(waves.max(1));
    for wave_index in 0..waves.max(1) {
        let step = 100 + wave_index as u64;
        if wave_index == 0 {
            schedule_waves.push(Wave {
                step,
                prefill: true,
                lives: lives.clone(),
                joining: Vec::new(),
                retired: Vec::new(),
                actual: lives.clone(),
            });
            continue;
        }
        let target = LANE_COUNTS[rng.range(0, LANE_COUNTS.len() as u64 - 1) as usize];
        let current = lives.len();
        let mut retired = Vec::new();
        let mut joining = Vec::new();
        if target < current {
            let count = current - target;
            let mut positions: Vec<usize> = (0..current).collect();
            rng.shuffle(&mut positions);
            positions.truncate(count);
            positions.sort_unstable();
            for &position in &positions {
                retired.push(lives[position]);
            }
        } else if target > current {
            let count = (target - current).min(LANE_POOL - next);
            for _ in 0..count {
                if next < LANE_POOL {
                    joining.push(order[next]);
                    next += 1;
                }
            }
        } else if rng.chance(45) && current >= 8 {
            // Churn at a constant width: one or two lanes finish and the same
            // number of waiting lanes join in the same boundary.
            let count = 1 + rng.range(0, 2) as usize;
            let count = count.min((current - 8).max(1)).min(LANE_POOL - next);
            let mut positions: Vec<usize> = (0..current).collect();
            rng.shuffle(&mut positions);
            positions.truncate(count);
            positions.sort_unstable();
            for &position in &positions {
                retired.push(lives[position]);
            }
            for _ in 0..count {
                if next < LANE_POOL {
                    joining.push(order[next]);
                    next += 1;
                }
            }
        }
        let mut actual: Vec<usize> = lives
            .iter()
            .copied()
            .filter(|lane| !retired.contains(lane))
            .collect();
        actual.extend(joining.iter().copied());
        if !LANE_COUNTS.contains(&actual.len()) {
            // The pool ran out before the target. Keep the wave legal by
            // dropping the tail of the joining set, never an old lane.
            while !LANE_COUNTS.contains(&actual.len()) && actual.len() > 8 {
                actual.pop();
            }
            joining.retain(|lane| actual.contains(lane));
        }
        schedule_waves.push(Wave {
            step,
            prefill: false,
            lives: lives.clone(),
            joining,
            retired,
            actual: actual.clone(),
        });
        lives = actual;
    }
    Schedule {
        generation: 0x51c0_0000_0000_0000 | (seed & 0x00ff_ffff),
        lanes,
        waves: schedule_waves,
    }
}

/// What one rank would execute at this boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Choice {
    groups: Vec<GroupChoice>,
    fail_closed: bool,
}

impl Choice {
    fn fail_closed() -> Self {
        Self {
            groups: Vec::new(),
            fail_closed: true,
        }
    }

    fn describe(&self) -> String {
        if self.fail_closed {
            return "fail-closed (no carried exact round)".to_string();
        }
        self.groups
            .iter()
            .map(|group| {
                format!(
                    "{}:{} slots {:?} lengths {:?} submitted {:?}",
                    group.kind, group.graph, group.lanes, group.lengths, group.submitted
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// The exact partition covers every live slot once. A plan for a stale
    /// lane set, a duplicate row or an empty group is a divergence even when
    /// all four ranks copied the same wrong plan.
    fn covers(&self, slots: &[i64]) -> bool {
        if self.fail_closed || self.groups.is_empty() {
            return false;
        }
        let mut seen = std::collections::BTreeSet::new();
        for group in &self.groups {
            if group.lanes.is_empty() || group.lengths.len() != group.lanes.len() {
                return false;
            }
            for slot in &group.lanes {
                if !slots.contains(slot) || !seen.insert(*slot) {
                    return false;
                }
            }
        }
        seen.len() == slots.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GroupChoice {
    kind: &'static str,
    graph: String,
    /// Ordered physical slots this group launches.
    lanes: Vec<i64>,
    /// One staged length per row; `None` is an idle row outside the mask.
    lengths: Vec<Option<usize>>,
    /// Positions the round submits, in its own order.
    submitted: Vec<usize>,
}

#[derive(Clone, Debug)]
struct LaneTrace {
    slot: i64,
    ceiling: usize,
    forecast: Vec<f64>,
    survival: Vec<f64>,
}

/// One rank's account of one wave: the world decision it installed, the local
/// decision it would have priced alone, and the inputs it read.
#[derive(Clone)]
struct WaveTrace {
    wave: usize,
    choice: Choice,
    /// This rank's own decision on the boundary set, before the world plan.
    local: Option<Choice>,
    /// This rank's decision on the post-boundary actual set, before the
    /// fallback round. Rank 0's value is the independent leader oracle.
    actual_local: Option<Choice>,
    lanes: Vec<LaneTrace>,
    costs: Vec<(String, u64, u64, u64)>,
}

#[derive(Clone, Default)]
struct RankTrace {
    waves: Vec<WaveTrace>,
    error: Option<String>,
    error_wave: Option<usize>,
}

impl RankTrace {
    fn wave(&self, index: usize) -> Option<&WaveTrace> {
        self.waves.iter().find(|wave| wave.wave == index)
    }
}

fn catalog() -> SpeculativeCatalog {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    let names = [
        "speculative1x1",
        "speculative8x1",
        "speculative16x1",
        "speculative32x1",
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens32",
        "packed-speculative8x8-drafts7-tokens64",
        "packed-speculative16x8-drafts7-tokens128",
        "packed-speculative32x8-drafts7-tokens256",
    ];
    let mut graphs: Vec<_> = names
        .into_iter()
        .map(|name| NamedSpecGraph {
            name: name.into(),
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            device_prefix: !name.starts_with("speculative"),
            ..template.clone()
        })
        .collect();
    graphs.sort_by_key(|graph| (graph.graph.batch, graph.graph.width));
    catalog.graphs = graphs.into();
    catalog
}

fn policy() -> VerificationPolicy {
    VerificationPolicy {
        draft_tokens: DRAFTS,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 0.6,
    }
}

fn serving(catalog: &SpeculativeCatalog, rank: usize) -> Serving {
    let mut s = replay_serving(false, &[], false);
    s.rank = rank;
    s.mtp = true;
    s.mtp_catalog = Some(catalog.clone());
    s.mtp_policy = policy();
    s.mtp_costs.cohort_mask_limit = usize::MAX;
    s.max_batch = 32;
    s
}

fn reset_serving(s: &mut Serving, world: Arc<crate::rank_group::RankWorld>, generation: u64) {
    s.generation = generation;
    s.test_world = Some(world);
    s.world = true;
    s.plan_seq = 0;
    s.current_plan = None;
    s.wide_round = None;
    s.legacy_round = None;
    s.fallback_round = false;
    s.spec_round = None;
    s.projected_wide = None;
    s.prepared_step_plan = None;
    s.launch_fingerprint = None;
    s.spec_prepared_step_used = false;
    s.planned_prefill_slots.clear();
    s.mtp_round_costs = RoundCosts::new();
    s.measured_round_costs = RoundCosts::new();
    s.mtp_costs = DenseFallbackPolicy {
        cohort_mask_limit: usize::MAX,
        ..DenseFallbackPolicy::default()
    };
}

fn make_lanes() -> Vec<Option<Live>> {
    (0..LANE_POOL).map(|_| Some(test_live(pair().0))).collect()
}

/// A retired lane leaves the schedule's active set but keeps its pool slot,
/// so the next seed resets it instead of opening 48 fresh socket pairs.
fn refill_lanes(lanes: &mut [Option<Live>]) {
    for lane in lanes {
        if lane.is_none() {
            *lane = Some(test_live(pair().0));
        }
    }
}

fn reset_lane(lane: &mut Live, index: usize, spec: LaneSpec, seed: u64, rank: usize, wave: usize) {
    let mut rng = Rng::new(seed ^ ((rank as u64) << 32) ^ ((wave as u64) << 16) ^ index as u64);
    let (mut sidecar, _device) = mtp_seam_lane(7, spec.prompt, 7, spec.budget, 4096);
    sidecar.lane.generated = 1;
    sidecar.lane.consumed = spec.prompt;
    sidecar.lane.pending = Some(7);
    sidecar.lane.end = None;
    sidecar.lane.text.clear();
    sidecar.lane.usage = 0;
    sidecar.limits.max_new_tokens = spec.budget;
    sidecar.force_width_one = spec.width_one;
    sidecar.skipped = rng.range(0, 3) as u32;
    sidecar.host_stop = false;
    let acceptance = f64::from(spec.acceptance) / 7.0;
    let jitter = (rng.range(0, 50) as f64 - 25.0) / 100.0;
    let probability = (acceptance + jitter).clamp(0.0, 1.0) as f32;
    let prior = [probability; DRAFTS];
    let survival_prior = [probability * 0.9; DRAFTS];
    sidecar.forecast = AcceptanceProfile::from_prior_at(&prior, 1);
    sidecar.survival = AcceptanceProfile::from_prior_at(&survival_prior, 1);
    // The lane's drawn acceptance is a completed round: `accepted` drafts out
    // of the seven offered. This is the same survival observation a committed
    // packed round feeds, so the wide planner prices a real acceptance count
    // rather than only a prior.
    sidecar.observe_round(
        DRAFTS,
        usize::from(spec.acceptance).min(DRAFTS),
        false,
        1,
        None,
    );
    let observations = rng.range(0, 6);
    for observation in 0..observations {
        sidecar.observe_confidence(&prior, DRAFTS + 1, 1 + observation as u32);
    }
    lane.slot = index as i64;
    lane.state_slot = 1 + index as i64;
    lane.ids = vec![1; spec.prompt].into();
    lane.budget = spec.budget as u32;
    lane.out = sidecar.lane.text.clone();
    lane.pending = 7;
    lane.generated = 1;
    lane.steps = 0;
    lane.gone = false;
    lane.done = false;
    lane.failure = None;
    lane.mtp = Some(sidecar);
    lane.mtp_launches = 0;
    lane.mtp_prefill = None;
    lane.prefill = None;
    lane.state_arm = StateArm::Speculative;
    lane.streaming = false;
    lane.started = Instant::now() - Duration::from_millis(rng.range(0, 500));
    lane.resume.prefix_len = 0;
    lane.resume.generation = 1;
    lane.pages.clear();
}

/// One rank's round-cost table for this wave, with its own observation ages
/// and times. Returns the samples for a mismatch report.
fn rank_costs(
    catalog: &SpeculativeCatalog,
    seed: u64,
    rank: usize,
    wave: usize,
) -> (RoundCosts, Vec<(String, u64, u64, u64)>) {
    let mut rng = Rng::new(seed ^ ((rank as u64) << 40) ^ ((wave as u64) << 8) ^ 0xc057);
    let now = Instant::now();
    let mut samples = Vec::new();
    let mut costs = RoundCosts::new().freeze_at(now);
    for named in catalog.graphs() {
        let count = rng.range(0, 9);
        for _ in 0..count {
            let age = if rng.chance(20) {
                31 + rng.range(0, 12)
            } else {
                rng.range(0, 20)
            };
            let micros = 4_000 + rng.range(0, 50_000);
            let tokens = 1 + rng.range(0, 64);
            costs.observe_at(
                now - Duration::from_secs(age),
                &named.name,
                micros,
                tokens as usize,
                RoundKind::Steady,
            );
            samples.push((named.name.clone(), age, micros, tokens));
        }
    }
    (costs, samples)
}

/// A rank-local event delay. The ticket asks every rank-local event to carry
/// its own delay; the schedule already varies the observation ages and the
/// sidecar arrival, this adds the thread arrival order.
fn rank_delay(seed: u64, rank: usize, wave: usize, event: u64) {
    let mut rng = Rng::new(seed ^ ((rank as u64) << 48) ^ ((wave as u64) << 24) ^ event);
    let micros = rng.range(0, 120);
    if micros > 0 {
        std::thread::sleep(Duration::from_micros(micros));
    }
}

fn install_costs(s: &mut Serving, costs: &RoundCosts) {
    s.mtp_round_costs = costs.clone();
    s.measured_round_costs = costs.clone();
}

fn choice_of_plan(s: &Serving) -> Choice {
    // Read the rank's installed executor state, not the board's shared plan:
    // `decode_step_ready` consumes `s.wide_round`, so an install that loses the
    // decision is a real divergence even when the board agreed. Every schedule
    // here is 8-32 live lanes and the mask is on, so a missing partition has
    // already taken production's fail-closed path before any launch.
    match s.wide_round.as_ref() {
        Some(wide) => choice_of_cohort(s, wide),
        None => Choice::fail_closed(),
    }
}

fn choice_of_cohort(s: &Serving, plan: &CohortPlan) -> Choice {
    let groups = plan
        .groups
        .iter()
        .map(|group| {
            let lanes: Vec<i64> = group
                .lanes
                .iter()
                .map(|&position| plan.lanes[position].slot)
                .collect();
            match (&group.kind, group.spec.as_ref()) {
                (CohortKind::Dense, _) => GroupChoice {
                    kind: "dense",
                    graph: s
                        .decode_graph_for(lanes.len())
                        .unwrap_or_else(|| format!("decode{}", lanes.len())),
                    lanes,
                    lengths: vec![Some(1); group.lanes.len()],
                    submitted: (0..group.lanes.len()).collect(),
                },
                (kind, Some(spec)) => GroupChoice {
                    kind: match kind {
                        CohortKind::Packed => "packed",
                        CohortKind::WidthOne => "width-one",
                        CohortKind::Dense => "dense",
                    },
                    graph: spec.named.name.clone(),
                    lanes,
                    lengths: spec.lengths.clone(),
                    submitted: spec.submitted.clone(),
                },
                (_, None) => GroupChoice {
                    kind: "dense",
                    graph: "decode-missing".to_string(),
                    lanes,
                    lengths: vec![None; group.lanes.len()],
                    submitted: Vec::new(),
                },
            }
        })
        .collect();
    Choice {
        groups,
        fail_closed: false,
    }
}

fn lane_facts(live: &[Live]) -> Vec<LaneTrace> {
    let policy = policy();
    live.iter()
        .map(|lane| {
            let (forecast, survival, ceiling) = lane.mtp.as_ref().map_or_else(
                || (Vec::new(), Vec::new(), 0),
                |sidecar| {
                    (
                        sidecar.forecast.curve(),
                        sidecar.survival.curve(),
                        crate::serve::mtp::cohort_lane_ceiling(lane, &policy),
                    )
                },
            );
            LaneTrace {
                slot: lane.slot,
                ceiling,
                forecast,
                survival,
            }
        })
        .collect()
}

fn local_choice(s: &Serving, live: &[Live]) -> Option<Choice> {
    s.wide_cohort_plan(live)
        .map(|plan| choice_of_cohort(s, &plan))
}

/// One rank's whole schedule. Every failure records its message and aborts the
/// shared world so peers do not park in a board or gate the failed rank will
/// never reach.
fn run_rank(
    s: &mut Serving,
    lanes: &mut [Option<Live>],
    catalog: &SpeculativeCatalog,
    schedule: &Schedule,
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
    abort: &AtomicBool,
) -> RankTrace {
    let mut trace = RankTrace::default();
    let mut gate_ordinal = 0u64;
    for (wave_index, wave) in schedule.waves.iter().enumerate() {
        if abort.load(Ordering::SeqCst) {
            trace.error = Some("the shared world aborted before this wave".to_string());
            trace.error_wave = Some(wave_index);
            break;
        }
        for &index in wave.lives.iter().chain(wave.joining.iter()) {
            let lane = lanes[index].as_mut().expect("a live lane in the pool");
            reset_lane(
                lane,
                index,
                schedule.lanes[index],
                schedule.generation,
                rank,
                wave_index,
            );
        }
        let mut boundary: Vec<Live> = Vec::with_capacity(wave.lives.len());
        for &index in &wave.lives {
            boundary.push(lanes[index].take().expect("a boundary lane"));
        }
        for &index in &wave.retired {
            if let Some(position) = wave.lives.iter().position(|candidate| *candidate == index) {
                boundary[position].gone = true;
            }
        }
        let mut joining: Vec<Live> = Vec::with_capacity(wave.joining.len());
        for &index in &wave.joining {
            joining.push(lanes[index].take().expect("a joining lane"));
        }
        let (costs, cost_samples) = rank_costs(catalog, schedule.generation, rank, wave_index);
        install_costs(s, &costs);
        // Production admits one wave per generation. Varying it per wave also
        // exercises the board's plan-wave guard instead of one boot value.
        s.generation = schedule.generation.wrapping_add(wave_index as u64);
        // The pre-plan local decision is the rank's own input evidence; the
        // post-boundary one (below) is the leader oracle for the actual set.
        // Record the first before any plan can install the leader's tables.
        let wave_slot = trace.waves.len();
        trace.waves.push(WaveTrace {
            wave: wave_index,
            choice: Choice::fail_closed(),
            local: local_choice(s, &boundary),
            actual_local: None,
            lanes: lane_facts(&boundary),
            costs: cost_samples,
        });
        rank_delay(schedule.generation, rank, wave_index, 0);
        let plan = match s.submit_step_plan(
            &boundary,
            &joining,
            wave.step,
            wave.prefill,
            &std::collections::BTreeSet::new(),
        ) {
            Ok(plan) => plan,
            Err(error) => {
                trace.error = Some(format!("boundary plan step {}: {error:#}", wave.step));
                trace.error_wave = Some(wave_index);
                abort.store(true, Ordering::SeqCst);
                world.abort(rank, format!("cohort fuzz rank {rank}: {error:#}"));
                break;
            }
        };
        let mut actual: Vec<Live> = Vec::with_capacity(wave.actual.len());
        let mut retired_lanes: Vec<(usize, Live)> = Vec::new();
        for (position, lane) in boundary.into_iter().enumerate() {
            let index = wave.lives[position];
            if wave.retired.contains(&index) {
                retired_lanes.push((index, lane));
            } else {
                actual.push(lane);
            }
        }
        actual.extend(joining);
        trace.waves[wave_slot].actual_local = local_choice(s, &actual);
        trace.waves[wave_slot].lanes = lane_facts(&actual);
        rank_delay(schedule.generation, rank, wave_index, 1);
        if plan.fallback_round {
            if let Err(error) = s.submit_fallback_plan(&actual, wave.step) {
                trace.error = Some(format!("fallback plan step {}: {error:#}", wave.step));
                trace.error_wave = Some(wave_index);
                abort.store(true, Ordering::SeqCst);
                world.abort(rank, format!("cohort fuzz rank {rank}: {error:#}"));
                break;
            }
        }
        let choice = choice_of_plan(s);
        let actual_slots: Vec<i64> = actual.iter().map(|lane| lane.slot).collect();
        trace.waves[wave_slot].choice = choice.clone();
        if choice.fail_closed {
            trace.error = Some(format!(
                "wave {wave_index} carried no exact round on {} masked lanes",
                actual.len()
            ));
            trace.error_wave = Some(wave_index);
            abort.store(true, Ordering::SeqCst);
            world.abort(rank, "the masked boundary carried no exact round");
            break;
        }
        if !choice.covers(&actual_slots) {
            trace.error = Some(format!(
                "wave {wave_index} carried a partition that does not cover {actual_slots:?}: {}",
                choice.describe()
            ));
            trace.error_wave = Some(wave_index);
            abort.store(true, Ordering::SeqCst);
            world.abort(rank, "the masked boundary carried an incomplete partition");
            break;
        }
        if choice.groups.len() > GATE_GROUPS_PER_WAVE {
            trace.error = Some(format!(
                "wave {wave_index} carried {} groups, over the {GATE_GROUPS_PER_WAVE}-group gate",
                choice.groups.len()
            ));
            trace.error_wave = Some(wave_index);
            abort.store(true, Ordering::SeqCst);
            world.abort(rank, "the masked boundary carried too many groups to gate");
            break;
        }
        // The gate is the wave barrier: every rank submits the same number of
        // entries, so a rank with a different graph or lane order fails the
        // gate instead of parking its peers at an ordinal they never reach.
        // The fingerprint is production's `wave_fingerprint(live)`, the shape
        // `decode_step_ready` votes before the step; the vote entry and each
        // carried group use that same fingerprint.
        let fingerprint = match s.wave_fingerprint(&actual) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                trace.error = Some(format!("wave {wave_index} wave fingerprint: {error:#}"));
                trace.error_wave = Some(wave_index);
                abort.store(true, Ordering::SeqCst);
                world.abort(rank, "the masked boundary could not fingerprint its rows");
                break;
            }
        };
        for entry in 0..=GATE_GROUPS_PER_WAVE {
            let ordinal = gate_ordinal + entry as u64;
            let (graph, fingerprint) = if entry == 0 {
                ("vote".to_string(), fingerprint)
            } else {
                match choice.groups.get(entry - 1) {
                    Some(group) => (group.graph.clone(), fingerprint),
                    None => (
                        "cohort-fuzz-none".to_string(),
                        ember_cuda::BatchFingerprint::new_with_slots(0, &[], &[]),
                    ),
                }
            };
            if let Err(error) = world.gate().wait(
                rank,
                ember_cuda::LaunchIdentity::new(s.generation, ordinal, &graph),
                fingerprint,
            ) {
                trace.error = Some(format!(
                    "wave {wave_index} gate entry {entry} {graph}: {error:#}"
                ));
                trace.error_wave = Some(wave_index);
                abort.store(true, Ordering::SeqCst);
                world.abort(
                    rank,
                    format!("cohort fuzz rank {rank} gate entry {entry}: {error:#}"),
                );
                break;
            }
        }
        gate_ordinal += GATE_ORDINALS_PER_WAVE;
        if trace.error.is_some() {
            break;
        }
        for (index, lane) in retired_lanes {
            lanes[index] = Some(lane);
        }
        for (index, lane) in wave.actual.iter().copied().zip(actual.into_iter()) {
            lanes[index] = Some(lane);
        }
    }
    trace
}

fn describe_mismatch(seed: u64, wave: usize, schedule: &Schedule, traces: &[RankTrace]) -> String {
    let wave_spec = &schedule.waves[wave];
    let mut text = format!(
        "seed {seed} wave {wave} step {}: ranks disagree\n  lives {:?} joining {:?} retired {:?} actual {:?}\n",
        wave_spec.step, wave_spec.lives, wave_spec.joining, wave_spec.retired, wave_spec.actual
    );
    for (rank, trace) in traces.iter().enumerate() {
        match trace.wave(wave) {
            Some(observation) => {
                let lanes = observation
                    .lanes
                    .iter()
                    .map(|lane| {
                        format!(
                            "slot {} ceiling {} forecast {:?} survival {:?}",
                            lane.slot, lane.ceiling, lane.forecast, lane.survival
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                text.push_str(&format!(
                    "  rank {rank} choice: {}\n    local: {}\n    actual-local: {}\n    lanes: {lanes}\n    costs: {:?}\n",
                    observation.choice.describe(),
                    observation
                        .local
                        .as_ref()
                        .map_or_else(|| "none".to_string(), Choice::describe),
                    observation
                        .actual_local
                        .as_ref()
                        .map_or_else(|| "none".to_string(), Choice::describe),
                    observation.costs,
                ));
            }
            None => {
                text.push_str(&format!(
                    "  rank {rank}: no choice at this wave (error {:?})\n",
                    trace.error
                ));
            }
        }
    }
    text
}

/// What a run exercised, printed beside the mismatch count.
#[derive(Default)]
struct Stats {
    schedules: u64,
    waves: u64,
    join_waves: u64,
    retire_waves: u64,
    churn_waves: u64,
    steady_waves: u64,
    local_disagreements: u64,
    packed_groups: u64,
    /// Waves at each ticket width, in `LANE_COUNTS` order.
    live_counts: [u64; LANE_COUNTS.len()],
    graphs: std::collections::BTreeMap<String, u64>,
}

impl Stats {
    fn observe(&mut self, schedule: &Schedule, traces: &[RankTrace]) {
        self.schedules += 1;
        for (index, wave) in schedule.waves.iter().enumerate() {
            if !traces.iter().all(|trace| trace.wave(index).is_some()) {
                continue;
            }
            self.waves += 1;
            if let Some(position) = LANE_COUNTS
                .iter()
                .position(|&count| count == wave.actual.len())
            {
                self.live_counts[position] += 1;
            }
            let joined = !wave.joining.is_empty();
            let retired = !wave.retired.is_empty();
            self.join_waves += u64::from(joined);
            self.retire_waves += u64::from(retired);
            if joined && retired {
                self.churn_waves += 1;
            } else if !joined && !retired && !wave.prefill {
                self.steady_waves += 1;
            }
            let locals: Vec<&Choice> = traces
                .iter()
                .filter_map(|trace| {
                    trace
                        .wave(index)
                        .and_then(|observation| observation.local.as_ref())
                })
                .collect();
            if locals.len() == traces.len() && locals.windows(2).any(|pair| pair[0] != pair[1]) {
                self.local_disagreements += 1;
            }
            if let Some(choice) = traces
                .first()
                .and_then(|trace| trace.wave(index))
                .map(|observation| &observation.choice)
            {
                for group in &choice.groups {
                    *self.graphs.entry(group.graph.clone()).or_default() += 1;
                    self.packed_groups += u64::from(group.kind == "packed");
                }
            }
        }
    }

    fn print(&self) {
        eprintln!(
            "[ cohort fuzz stats ] schedules {} waves {} live [8,12,16,24,32] {:?} join {} \
             retire {} churn {} steady {} local-disagreement {} packed-groups {} graphs {:?}",
            self.schedules,
            self.waves,
            self.live_counts,
            self.join_waves,
            self.retire_waves,
            self.churn_waves,
            self.steady_waves,
            self.local_disagreements,
            self.packed_groups,
            self.graphs,
        );
    }
}

/// The four rank threads' per-seed rendezvous. Rank 0 is the test thread;
/// ranks 1-3 are persistent workers that keep their `Serving` and lane pool.
struct Farm {
    world: Mutex<Option<Arc<crate::rank_group::RankWorld>>>,
    seed: Mutex<u64>,
    waves: usize,
    stop: AtomicBool,
    abort: AtomicBool,
    start: Barrier,
    done: Barrier,
    results: Mutex<Vec<Option<RankTrace>>>,
}

fn farm_worker(rank: usize, farm: &Farm) {
    let catalog = catalog();
    let mut s = serving(&catalog, rank);
    let mut lanes = make_lanes();
    loop {
        farm.start.wait();
        if farm.stop.load(Ordering::SeqCst) {
            break;
        }
        let seed = *farm.seed.lock().expect("the fuzz seed");
        let world = farm
            .world
            .lock()
            .expect("the fuzz world")
            .clone()
            .expect("the main thread published a world");
        let trace = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let schedule = schedule(seed, farm.waves);
            refill_lanes(&mut lanes);
            reset_serving(&mut s, Arc::clone(&world), schedule.generation);
            run_rank(
                &mut s,
                &mut lanes,
                &catalog,
                &schedule,
                rank,
                &world,
                &farm.abort,
            )
        })) {
            Ok(trace) => trace,
            Err(_) => {
                farm.abort.store(true, Ordering::SeqCst);
                world.abort(rank, format!("cohort fuzz rank {rank} panicked"));
                RankTrace {
                    error: Some(format!("rank {rank} panicked")),
                    ..RankTrace::default()
                }
            }
        };
        farm.results.lock().expect("fuzz results")[rank] = Some(trace);
        farm.done.wait();
    }
}

/// Compare every wave's four carried decisions. A rank that produced no
/// choice, or a different one, names the wave and prints all four choices and
/// the inputs each rank read.
fn compare_seed(seed: u64, schedule: &Schedule, traces: &[RankTrace]) -> Option<String> {
    if let Some(error) = traces.iter().find_map(|trace| trace.error.clone()) {
        let wave = traces
            .iter()
            .find_map(|trace| trace.error_wave)
            .unwrap_or(0);
        let mut text = describe_mismatch(seed, wave, schedule, traces);
        text.push_str(&format!("\n  error: {error}\n"));
        return Some(text);
    }
    for wave in 0..schedule.waves.len() {
        let choices: Vec<Option<&Choice>> = traces
            .iter()
            .map(|trace| trace.wave(wave).map(|observation| &observation.choice))
            .collect();
        if choices.iter().any(Option::is_none) {
            return Some(describe_mismatch(seed, wave, schedule, traces));
        }
        if choices.windows(2).any(|pair| pair[0] != pair[1]) {
            return Some(describe_mismatch(seed, wave, schedule, traces));
        }
        // The leader alone prices the actual post-boundary set. Rank 0's
        // pre-fallback local decision is an independent oracle: if the world
        // carried a follower's partition, or a different leader instant, the
        // installed plan and this local round differ.
        let Some(leader_local) = traces[0]
            .wave(wave)
            .and_then(|observation| observation.actual_local.as_ref())
        else {
            return Some(format!(
                "seed {seed} wave {wave}: the leader produced no actual-set local decision"
            ));
        };
        if choices
            .iter()
            .flatten()
            .any(|choice| *choice != leader_local)
        {
            let mut text = describe_mismatch(seed, wave, schedule, traces);
            text.push_str(
                "\n  the world carried a decision that is not the leader's actual-set local round\n",
            );
            return Some(text);
        }
    }
    None
}

/// The ignored fuzz harness: one seed range, one process per range.
#[test]
#[ignore = "randomised four-rank cohort fuzz: set SIM4_COHORT_FUZZ_SEEDS=START-END"]
fn cohort_fuzz_schedules() {
    let range = std::env::var("SIM4_COHORT_FUZZ_SEEDS").unwrap_or_else(|_| "0".to_string());
    let (start, end) = range.split_once('-').map_or_else(
        || {
            let seed: u64 = range.parse().expect("a seed or START-END");
            (seed, seed)
        },
        |(start, end)| {
            (
                start.parse().expect("the range start"),
                end.parse().expect("the range end"),
            )
        },
    );
    assert!(start <= end, "the seed range runs upwards: {start}-{end}");
    let waves: usize = std::env::var("SIM4_COHORT_FUZZ_WAVES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(6);
    let report = std::env::var_os("SIM4_COHORT_FUZZ_REPORT").is_some();
    let farm = Farm {
        world: Mutex::new(None),
        seed: Mutex::new(0),
        waves,
        stop: AtomicBool::new(false),
        abort: AtomicBool::new(false),
        start: Barrier::new(4),
        done: Barrier::new(4),
        results: Mutex::new(vec![None, None, None, None]),
    };
    let catalog = catalog();
    let mut s = serving(&catalog, 0);
    let mut lanes = make_lanes();
    let mut failures = Vec::new();
    let mut stats = Stats::default();
    let mut signatures: std::collections::BTreeMap<String, u64> = Default::default();
    let started = Instant::now();
    let mut ran = 0u64;
    std::thread::scope(|scope| {
        for rank in 1..4 {
            let farm = &farm;
            scope.spawn(move || farm_worker(rank, farm));
        }
        for seed in start..=end {
            let schedule = schedule(seed, waves);
            let world = crate::rank_group::RankWorld::with_gate_timeout(
                vec![0, 1, 2, 3],
                Duration::from_secs(5),
            )
            .expect("a four-rank fuzz world");
            *farm.seed.lock().expect("the fuzz seed") = seed;
            *farm.world.lock().expect("the fuzz world") = Some(Arc::clone(&world));
            *farm.results.lock().expect("fuzz results") = vec![None, None, None, None];
            farm.abort.store(false, Ordering::SeqCst);
            farm.start.wait();
            refill_lanes(&mut lanes);
            let trace = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                reset_serving(&mut s, Arc::clone(&world), schedule.generation);
                run_rank(
                    &mut s,
                    &mut lanes,
                    &catalog,
                    &schedule,
                    0,
                    &world,
                    &farm.abort,
                )
            })) {
                Ok(trace) => trace,
                Err(_) => {
                    farm.abort.store(true, Ordering::SeqCst);
                    world.abort(0, "cohort fuzz rank 0 panicked");
                    RankTrace {
                        error: Some("rank 0 panicked".to_string()),
                        ..RankTrace::default()
                    }
                }
            };
            farm.results.lock().expect("fuzz results")[0] = Some(trace);
            farm.done.wait();
            ran += 1;
            let traces: Vec<RankTrace> = farm
                .results
                .lock()
                .expect("fuzz results")
                .iter()
                .cloned()
                .map(Option::unwrap_or_default)
                .collect();
            stats.observe(&schedule, &traces);
            if let Some(problem) = compare_seed(seed, &schedule, &traces) {
                let first = problem.lines().next().unwrap_or(&problem);
                let signature = first
                    .split_once(": ")
                    .map_or(first, |(_, rest)| rest)
                    .to_string();
                *signatures.entry(signature).or_default() += 1;
                eprintln!("[ cohort fuzz MISMATCH ]\n{problem}");
                failures.push(problem);
                if !report {
                    break;
                }
            }
            if ran.is_multiple_of(1_000) {
                let elapsed = started.elapsed();
                eprintln!(
                    "[ cohort fuzz ] {ran} schedules, {} mismatches, {:.1} schedules/s",
                    failures.len(),
                    ran as f64 / elapsed.as_secs_f64().max(1e-9)
                );
            }
        }
        farm.stop.store(true, Ordering::SeqCst);
        farm.start.wait();
    });
    let elapsed = started.elapsed();
    eprintln!(
        "[ cohort fuzz ] {ran} schedules in {elapsed:?} ({:.1}/s), {} mismatch(es), {} distinct",
        ran as f64 / elapsed.as_secs_f64().max(1e-9),
        failures.len(),
        signatures.len()
    );
    for (signature, count) in &signatures {
        eprintln!("[ cohort fuzz distinct ] {count}x {signature}");
    }
    stats.print();
    assert!(
        failures.is_empty(),
        "{} of {ran} schedules diverged; first:\n{}",
        failures.len(),
        failures.first().cloned().unwrap_or_default()
    );
    if ran >= 10 {
        assert!(
            stats.local_disagreements > 0,
            "the {ran}-seed range never produced a rank-local divergence; the fuzz schedule is inert"
        );
        assert!(
            stats.packed_groups > 0,
            "the {ran}-seed range never carried a packed group; the mask is not packing"
        );
    }
    if ran >= 100 {
        assert!(
            stats.live_counts[2] > 0 && stats.live_counts[4] > 0,
            "the {ran}-seed range never exercised both 16 and 32 live lanes: {:?}",
            stats.live_counts
        );
    }
}
