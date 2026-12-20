//! The mask-on world fuzzer: four simulated ranks, one real step board and one
//! real launch gate, random lane schedules.
//!
//! The ticket shape (`FUZZ THE WORLD`): a wave of 8 to 32 masked live lanes,
//! random joins and finishes at every round, and a
//! per-rank random view of every rank-local timing input. The plan, the board,
//! the vote and the gate are production code; the device is absent, so the
//! gate is the execution seam a CPU test can run.
//!
//! Every round submits one boundary report from each rank, takes the world's
//! fallback round when the boundary reports a join or a retirement, and then
//! executes the plan's decode launches through [`Serving::launch`] and the
//! shared [`crate::rank_group::RankWorld`] gate. The four rank threads must
//! agree on the ordered graph list and on the physical lane order; a
//! disagreement reports the seed, the four choices and the local inputs that
//! produced them.
//!
//! Every seed runs from both start states. [`Start::Cold`] is the boot's first
//! wave: a fresh world and four fresh `Serving`s, no plan yet, generation 1,
//! gate ordinals at zero. [`Start::Warm`] first runs one complete earlier wave
//! on every rank — eight fixed lanes, two boundaries, the second retiring all
//! eight and admitting eight fixed replacement lanes — through the same
//! production boundary the measured rounds use, then drops the wave's
//! remaining lanes and calls `begin_wave(2)` so the measured schedule starts
//! on a fresh generation. The prefix draws its lane records from its own RNG stream
//! salted from the seed, so the measured schedule's stream is byte-identical
//! between the two arms.
//!
//! Warm reaches: each rank's `plan_seq` (three after the prefix), `generation`
//! (two), gate ordinals and the gate's prior-generation history; the step
//! board's plan keys and two completed earlier rounds; the `begin_wave`
//! abandon/reap hooks (on empty state, see below); and the retired physical
//! slots 0..=7 the earlier wave used, which the measured schedule's lanes
//! start at and reuse. It does not reach the parts of a real boot this replay
//! has no seam for: `built` stays empty and `request_ready` false (no graph is
//! instantiated), there is no CUDA session (nothing is staged or launched on a
//! device), no admission through `Serving` (lanes are built directly, so they
//! carry no prefix ticket or session-cache row), no KV pool (`replay_serving`
//! leaves `kv_pool` empty) and no Engram delivery (the mailbox and delivery
//! FIFO are untouched, which is also why
//! `abandon_prepared_successor`/`reap_fenced_specs` run with nothing to
//! abandon or reap). `submission` stays zero too: only the prefill and
//! spec-staging paths bump it, and this harness runs neither.
//!
//! `SIM4_WORLD_FUZZ_START=cold|warm|both` selects the arms (default `both`),
//! for bisecting a failure to one start state. The arms must see the same
//! measured lane state (the prefix's rounds and gate entries are sliced off
//! before any per-round comparison). Each arm checks its own launch list for
//! agreement across the four ranks.
//!
//! The sweep is ignored by default. Run one shard with:
//!
//! ```text
//! SIM4_WORLD_FUZZ_SEED=1000000 SIM4_WORLD_FUZZ_COUNT=500 \
//! SIM4_WORLD_FUZZ_SHARD=0 SIM4_WORLD_FUZZ_SHARDS=6 \
//!   tools/sim4 --ignored sim4_fuzz_world_schedules --nocapture
//! ```
//!
//! `SIM4_WORLD_FUZZ_TRACE=1` prints every round's four choices (for replaying
//! one seed); mismatches always print.

use super::*;
use crate::mtp_serve::{RoundKind, VerificationPolicy};
use crate::serve::mtp::CohortKind;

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

/// The live-lane draws the ticket names.
const FUZZ_LANES: [usize; 5] = [8, 12, 16, 24, 32];

/// The most rounds one seed may hold.
const MAX_ROUNDS: usize = 12;

/// The warm prefix's earlier wave: eight fixed lanes over two boundaries. The
/// second boundary retires all eight and admits eight fixed replacements, so
/// the wave stays at the wide planner's minimum lane count.
const WARM_LANES: usize = 8;
const WARM_ROUNDS: usize = 2;

/// The prefix's own RNG salt. The measured stream starts from `seed` in both
/// arms, so the prefix must never draw from it.
const WARM_SALT: u64 = 0x5741_524D_5F50_5245;

/// The generation the prefix's closing `begin_wave` opens; the measured
/// schedule runs from here in a warm arm.
const WARM_NEXT_WAVE: u64 = 2;

/// Whether one seed's measured schedule starts from the boot's cold state or
/// from the state one complete earlier wave left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Start {
    Cold,
    Warm,
}

impl Start {
    /// The arms this run asks for: `SIM4_WORLD_FUZZ_START=cold|warm|both`
    /// (default `both`). An unrecognised value is a bisect typo, not a silent
    /// default.
    fn selected() -> Vec<Start> {
        match std::env::var("SIM4_WORLD_FUZZ_START").as_deref() {
            Ok("cold") => vec![Start::Cold],
            Ok("warm") => vec![Start::Warm],
            Ok("both") | Err(_) => vec![Start::Cold, Start::Warm],
            Ok(other) => panic!("SIM4_WORLD_FUZZ_START must be cold, warm or both, not {other:?}"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Start::Cold => "cold",
            Start::Warm => "warm",
        }
    }

    /// The launch generation a measured round runs in. `fresh` opens a new
    /// wave at every boundary (the skew arm, which treats each round as its
    /// own wave); otherwise the rounds stay in the generation this start
    /// opened: 1 for a cold boot, the prefix's closing generation for warm.
    fn measured_wave(self, round: usize, fresh: bool) -> u64 {
        let base = match self {
            Start::Cold => 1,
            Start::Warm => WARM_NEXT_WAVE,
        };
        if fresh {
            base + round as u64
        } else {
            base
        }
    }
}

/// SplitMix64: the fuzzer's one generator. A seed is reproducible from this
/// state alone, and the same value chooses a lane's record on every rank.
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

/// One lane the schedule can put in a wave. The slot is the physical request
/// row; the acceptance is the per-lane record every rank observes.
#[derive(Clone, Copy, Debug)]
struct LaneSpec {
    slot: i64,
    /// The request generation a reused slot carries. A fresh slot keeps the
    /// same generation for every rank; a slot reused after a retirement gets
    /// a new one, so the fingerprint sees a replaced lane, not a renamed row.
    generation: i64,
    prompt: usize,
    budget: usize,
    accepted: usize,
    join_at: usize,
    retire_at: Option<usize>,
}

/// One seed's complete schedule. The four rank threads read it; nothing in it
/// depends on a rank.
#[derive(Clone, Debug)]
struct Schedule {
    seed: u64,
    lanes: Vec<LaneSpec>,
    rounds: usize,
    target: usize,
}

fn schedule_for(seed: u64) -> Schedule {
    let mut rng = Rng::new(seed);
    let target = FUZZ_LANES[rng.below(FUZZ_LANES.len())];
    let rounds = 4 + rng.below(MAX_ROUNDS - 3);
    let mut lanes = Vec::new();
    let mut next_slot = 0i64;
    let mut free_slots: Vec<(i64, i64)> = Vec::new();
    for _ in 0..target {
        lanes.push(fresh_lane(&mut rng, &mut next_slot, &mut free_slots, 0));
    }
    let mut live: Vec<usize> = (0..lanes.len()).collect();
    for round in 1..rounds {
        // Finish zero to two lanes, never below eight: this fuzzer's draws
        // start at the wide planner's minimum lane count. The retired slots
        // enter the free list only after this round's joiners, so a slot is
        // replaced at a later boundary, never at the retirement itself.
        let finishes = rng.below(3);
        let mut retired_now = Vec::new();
        for _ in 0..finishes.min(live.len().saturating_sub(FUZZ_LANES[0])) {
            let at = rng.below(live.len());
            let index = live.remove(at);
            lanes[index].retire_at = Some(round);
            retired_now.push((lanes[index].slot, lanes[index].generation));
        }
        // Join zero to three lanes, so the count moves through the
        // 8/12/16/24/32 bands instead of staying at the first draw. A joiner
        // reuses an earlier retired slot when one is free.
        let joins = rng.below(4);
        for _ in 0..joins.min(FUZZ_LANES[FUZZ_LANES.len() - 1].saturating_sub(live.len())) {
            live.push(lanes.len());
            lanes.push(fresh_lane(&mut rng, &mut next_slot, &mut free_slots, round));
        }
        free_slots.extend(retired_now);
    }
    Schedule {
        seed,
        lanes,
        rounds,
        target,
    }
}

fn fresh_lane(
    rng: &mut Rng,
    next_slot: &mut i64,
    free_slots: &mut Vec<(i64, i64)>,
    join_at: usize,
) -> LaneSpec {
    let (slot, previous_generation) = free_slots.pop().unwrap_or_else(|| {
        let slot = *next_slot;
        *next_slot += 1;
        (slot, 0)
    });
    let mut generation = rng.range(1, 3) as i64;
    if previous_generation != 0 && generation == previous_generation {
        // Keep the same single RNG draw so a seed's stream is unchanged, but
        // advance to the next generation in the band: a reused physical slot
        // must never look like the retired lane it replaced.
        generation = generation % 3 + 1;
    }
    LaneSpec {
        slot,
        generation,
        prompt: rng.range(8, 48),
        // Enough budget for every draft pass in a 12-round schedule; a finish
        // is an explicit client retirement, not a budget accident.
        budget: rng.range(64, 192),
        accepted: rng.below(8),
        join_at,
        retire_at: None,
    }
}

/// The catalog the replay prices: the fixture's bindings under the ML8 graph
/// names. Built once per test; every rank clones it.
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

fn fuzz_policy(catalog: &crate::mtp_serve::SpeculativeCatalog) -> VerificationPolicy {
    VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: 128,
        ..mtp_seam_policy(catalog)
    }
}

fn fuzz_lane(conn: &RankConn, spec: &LaneSpec) -> Live {
    let (host, _device) = mtp_seam_lane(spec.generation, spec.prompt, 41, spec.budget, 512);
    let mut live = test_live(conn.lane());
    live.sink.set_slot(spec.slot);
    live.slot = spec.slot;
    live.ids = vec![1; spec.prompt].into();
    live.budget = spec.budget as u32;
    live.out = host.lane.text.clone();
    live.pending = host.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = host.lane.generated;
    live.steps = 0;
    live.streaming = false;
    live.mtp = Some(host);
    live.state_arm = StateArm::Speculative;
    live
}

/// The rank-local timing table: one median and one sample age per graph. The
/// age is what makes two ranks' views of the same round differ; the median is
/// what they price.
fn seeded_round_costs(rng: &mut Rng, now: std::time::Instant) -> crate::mtp_serve::RoundCosts {
    let mut costs = crate::mtp_serve::RoundCosts::new().freeze_at(now);
    for name in FUZZ_GRAPHS {
        let samples = crate::mtp_serve::ROUND_COST_MIN_SAMPLES
            + rng.below(crate::mtp_serve::ROUND_COST_FULL_SAMPLES + 1);
        let age = std::time::Duration::from_millis(rng.range(0, 40_000) as u64);
        let at = now.checked_sub(age).unwrap_or(now);
        for _ in 0..samples {
            let micros = rng.range(6_000, 40_000) as u64;
            costs.observe_at(at, name, micros, rng.range(8, 64), RoundKind::Steady);
        }
    }
    costs
}

/// A rank-local dense table. The leader reads its own; a follower's table must
/// never decide a launch.
fn seeded_dense_costs(rng: &mut Rng) -> crate::mtp_serve::DenseFallbackPolicy {
    let mut costs = crate::mtp_serve::DenseFallbackPolicy {
        cohort_mask_limit: usize::MAX,
        ..Default::default()
    };
    for lanes in [1usize, 2, 4, 8, 12, 16, 24, 32] {
        for _ in 0..rng.range(1, 3) {
            costs.observe_dense(lanes, rng.range(4_000, 30_000) as u64, RoundKind::Steady);
            costs.observe_spec(
                lanes,
                rng.range(1, 9),
                rng.range(4_000, 30_000) as u64,
                RoundKind::Steady,
            );
        }
    }
    costs
}

/// One rank's input view for one round. A mismatch prints these beside the
/// four choices, so the differing input is visible without a rerun.
#[derive(Clone, Debug, Default)]
struct RankInputs {
    delay_us: u64,
    sidecar_us: Vec<u64>,
    acceptance_rounds: usize,
    acceptance_curve: Vec<String>,
    round_median_us: Vec<(String, Option<u64>)>,
    dense_rate: Vec<(usize, Option<u64>)>,
}

impl RankInputs {
    /// The four input views in one line. This is an explicit read of every
    /// field, not the derived `Debug`: the mismatch report is the only consumer
    /// and a field that never reaches it is dead.
    fn describe(&self) -> String {
        format!(
            "delay {} us, sidecar arrivals {:?} us, acceptance rounds {}, curves {:?}, \
             round medians {:?}, dense rates {:?}",
            self.delay_us,
            self.sidecar_us,
            self.acceptance_rounds,
            self.acceptance_curve,
            self.round_median_us,
            self.dense_rate,
        )
    }
}

#[derive(Clone, Debug, Default)]
struct RankRound {
    round: usize,
    /// Ordered `(graph, physical slots)` the rank would gate.
    launched: Vec<(String, Vec<i64>)>,
    vote: Option<String>,
    live: Vec<i64>,
    ceilings: Vec<usize>,
    sidecars: Vec<bool>,
    /// The world plan asked this boundary for the actual-set fallback round.
    fallback: bool,
    inputs: RankInputs,
    error: Option<String>,
    /// The round's error was a wave-scoped launch-gate failure: it fails this
    /// wave only, and the harness may continue to the next one.
    gate_wave_scoped: bool,
    /// After this round's launches the rank ran the wide successor's window
    /// board: `Some(true)` when it discarded the window plan.
    window_discarded: Option<bool>,
}

/// One negative-control arm: `rank` renames its `entry`-th gated entry of the
/// measured `round`'s wave through the production fault-injection seam. The
/// harness treats each measured round as its own wave in this arm, so
/// `round = 1` is the second round in both start states.
#[derive(Clone, Copy, Debug)]
struct SkewArm {
    rank: usize,
    round: usize,
    entry: u64,
}

/// The wide-successor arm (#998): every rank runs the window board after each
/// steady wide round's launches; `fault` names what `rank` does late at the
/// `board`-th one (0-based).
#[derive(Clone, Copy, Debug)]
struct WindowArm {
    rank: usize,
    board: usize,
    fault: WindowFault,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowFault {
    /// `rank` reaches the board only after every peer's has timed out.
    LateBoard,
    /// Every client hangs up while the board's round is on the device: the
    /// peers see it at that round's publication, `rank` one round later, as a
    /// socket a rank writes after its peers does. No client arrives after it
    /// (the cell ended), so the wave drains to empty.
    LateHangup,
}

/// What a rank returns after the whole schedule.
#[derive(Clone, Debug, Default)]
struct RankRun {
    /// The warm prefix's rounds first, then the measured schedule's. Both are
    /// indexed by their own local round number; `prefix_rounds` is the split.
    rounds: Vec<RankRound>,
    abort: Option<String>,
    /// The warm prefix's gate entries first, then the measured schedule's.
    launches: Vec<(u64, u64, String)>,
    /// Rounds the warm prefix ran before the measured schedule (0 for cold).
    prefix_rounds: usize,
    /// Gate-log entries the warm prefix produced (0 for cold).
    prefix_launches: usize,
}

impl RankRun {
    /// The rounds the measured schedule asked for, with the warm prefix sliced
    /// off. Every cross-rank and cross-arm comparison reads this, never the
    /// combined log.
    fn measured_rounds(&self) -> &[RankRound] {
        &self.rounds[self.prefix_rounds..]
    }

    /// The gated entries the measured schedule produced, with the warm prefix
    /// sliced off.
    fn measured_launches(&self) -> &[(u64, u64, String)] {
        &self.launches[self.prefix_launches..]
    }
}

/// One boundary the warm prefix or the measured schedule asks a rank to run.
struct RoundJob {
    /// The boundary's number inside its own phase (the prefix's or the
    /// measured schedule's).
    round: usize,
    step: u64,
    /// The lanes this boundary admits, in admission order.
    joining: Vec<Live>,
    /// The joiners' rank-local sidecar arrival delays, as recorded in the
    /// round's input view.
    sidecar_us: Vec<u64>,
    /// The slots that retire at this boundary.
    retiring: std::collections::BTreeSet<i64>,
    /// This rank's first gated launch becomes the negative control's graph.
    diverge_here: bool,
}

/// One round's record and, when its plan or gate failed, the error before the
/// harness classifies it as wave-scoped or world-aborting.
struct RoundOutcome {
    record: RankRound,
    error: Option<anyhow::Error>,
    /// The boundary retired every lane and admitted none: the wave drained.
    drained: bool,
}

/// One rank's wide-successor arm across the measured rounds.
struct WindowRank<'a> {
    arm: WindowArm,
    /// The late rank's window board waits here until every peer's has
    /// returned.
    late: &'a LatePlanRank,
    /// The window boards this rank has run.
    boards: usize,
    /// The hang-up arm: the round the cell ended (no client arrives after it)
    /// and the round whose publication this rank observes the hang-up at.
    cell_end: Option<usize>,
    hangup_at: Option<usize>,
}

/// The lane state after one round: a packed round advances every lane in it, a
/// dense group drops the sidecars the dense step demoted, and a width-one
/// group keeps them.
fn advance_group(lane: &mut Live, kind: CohortKind) {
    match kind {
        CohortKind::Dense => {
            lane.mtp = None;
            lane.state_arm = StateArm::Dense;
        }
        CohortKind::Packed | CohortKind::WidthOne => {
            if let Some(sidecar) = lane.mtp.as_mut() {
                sidecar.lane.generated = sidecar.lane.generated.saturating_add(1);
                sidecar.lane.consumed = sidecar.lane.consumed.saturating_add(1);
            }
            lane.generated = lane.generated.saturating_add(1);
            lane.steps += 1;
            lane.out.push(66);
        }
    }
}

/// The dense launches one group of `slots` rows stages, exactly as
/// `decode_dense_wave_group`'s local ladder does: one exact `decodeN` launch
/// for a single-width partition, or one launch per width the boot ladder
/// decomposes.
fn dense_launches(serving: &Serving, slots: &[i64]) -> Result<Vec<(String, Vec<i64>)>> {
    let sizes = crate::serve::width::decode_graph_groups_with(
        &serving.contracts.model,
        slots.len(),
        serving.decode_wave,
        &serving.decode_exclude,
    );
    if sizes.is_empty() && !slots.is_empty() {
        anyhow::bail!("no dense graph partition for {} rows", slots.len());
    }
    if sizes.len() <= 1 {
        let graph = serving
            .decode_graph_for(slots.len())
            .ok_or_else(|| anyhow::anyhow!("no dense graph for {} rows", slots.len()))?;
        return Ok(vec![(graph, slots.to_vec())]);
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut at = 0usize;
    for width in sizes {
        let end = at.saturating_add(width);
        if end > slots.len() {
            anyhow::bail!(
                "the dense ladder names {} rows past a {}-row group",
                end,
                slots.len()
            );
        }
        let graph = serving
            .decode_graph_for(width)
            .ok_or_else(|| anyhow::anyhow!("no dense graph for width {width}"))?;
        out.push((graph, slots[at..end].to_vec()));
        at = end;
    }
    Ok(out)
}

/// Turn the installed plan's partition into the ordered gated launches. The
/// plan is the world's copy on every rank; the slot vector is this rank's live
/// set, so a rank whose lanes moved computes a different list and the gate
/// refuses it. Every launch carries the kind of the group it came from, so a
/// dense group that decomposes into several launches demotes exactly its own
/// lanes.
fn planned_launches(
    serving: &Serving,
    live: &[Live],
) -> Result<(Vec<(String, Vec<i64>)>, Vec<CohortKind>)> {
    let Some(wide) = serving.wide_round.clone() else {
        anyhow::bail!(
            "the mask-on world plan named no wide decode round for {} live lanes",
            live.len()
        );
    };
    let mut launches = Vec::new();
    let mut kinds = Vec::new();
    for group in &wide.groups {
        let slots: Vec<i64> = group
            .lanes
            .iter()
            .map(|&position| {
                live.get(position)
                    .map(|lane| lane.slot)
                    .ok_or_else(|| anyhow::anyhow!("wide group position {position} left the wave"))
            })
            .collect::<Result<_>>()?;
        match group.kind {
            CohortKind::Dense => {
                for launch in dense_launches(serving, &slots)? {
                    launches.push(launch);
                    kinds.push(CohortKind::Dense);
                }
            }
            CohortKind::Packed | CohortKind::WidthOne => {
                let spec = group
                    .spec
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("a speculative group carries no round"))?;
                launches.push((spec.named.name.clone(), slots));
                kinds.push(group.kind);
            }
        }
    }
    Ok((launches, kinds))
}

/// Seed one lane's rank-local acceptance record exactly as the measured arms
/// do: the same accepted draw per observation and the same number of
/// observations. `accepted` is the lane's schedule fact; `rank` and the RNG
/// draws are the rank-local part.
fn seed_sidecar(lane: &mut Live, rank: usize, accepted: usize, rng: &mut Rng) {
    if let Some(sidecar) = lane.mtp.as_mut() {
        let rounds = rng.range(1, 3);
        for _ in 0..rounds {
            let observed = (accepted + rank + rng.below(3)) % 8;
            sidecar.observe_round(7, observed, false, lane.generated as u32, None);
        }
    }
}

/// The lanes already admitted before one phase's first boundary, in admission
/// order. Every rank builds its own `Live`s from the same specs.
fn joined_lives<'a>(
    conn: &RankConn,
    specs: impl Iterator<Item = &'a LaneSpec>,
    rank: usize,
    rng: &mut Rng,
) -> Vec<Live> {
    specs
        .map(|spec| {
            let mut lane = fuzz_lane(conn, spec);
            seed_sidecar(&mut lane, rank, spec.accepted, rng);
            lane
        })
        .collect()
}

/// One joiner at this boundary: the lane, then its rank-local sidecar arrival
/// delay and acceptance draws. The delays become the round's input view.
fn fuzz_joiner(
    conn: &RankConn,
    spec: &LaneSpec,
    rank: usize,
    rng: &mut Rng,
    sidecar_us: &mut Vec<u64>,
) -> Live {
    let mut lane = fuzz_lane(conn, spec);
    if lane.mtp.is_some() {
        let arrival_us = rng.range(0, 100) as u64;
        sidecar_us.push(arrival_us);
        if arrival_us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(arrival_us));
        }
        seed_sidecar(&mut lane, rank, spec.accepted, rng);
    }
    lane
}

/// The warm prefix's fixed lane records, drawn from the prefix's own stream.
/// Eight lanes open the earlier wave; its second boundary retires all eight
/// and admits eight replacements in slots 8..=15. A replacement cohort (rather
/// than one lane) keeps the prefix's own boundary at the wide planner's
/// minimum lane count. The measured schedule starts its own slots at zero and
/// reuses the retired rows, which is exactly the retired-slot reuse a later
/// wave sees.
fn warm_specs(rng: &mut Rng) -> Vec<LaneSpec> {
    let mut lanes: Vec<LaneSpec> = (0..WARM_LANES)
        .map(|index| LaneSpec {
            slot: index as i64,
            generation: rng.range(1, 3) as i64,
            prompt: rng.range(8, 48),
            budget: rng.range(64, 192),
            accepted: rng.below(8),
            join_at: 0,
            retire_at: Some(WARM_ROUNDS - 1),
        })
        .collect();
    for index in 0..WARM_LANES {
        lanes.push(LaneSpec {
            slot: (WARM_LANES + index) as i64,
            generation: rng.range(1, 3) as i64,
            prompt: rng.range(8, 48),
            budget: rng.range(64, 192),
            accepted: rng.below(8),
            join_at: WARM_ROUNDS - 1,
            retire_at: None,
        });
    }
    lanes
}

/// Run one boundary through the production plan/fallback/vote/launch chain and
/// return its record. The warm prefix and the measured schedule call this same
/// function; only the lane records and the RNG stream differ. The rank-local
/// input view is drawn before the round mutates state, and a round error is
/// returned raw so the caller can classify a wave-scoped failure exactly as
/// the dispatch loop does. `window` runs the wide successor's window board
/// after a steady wide round's launches (measured rounds only).
fn run_round(
    serving: &mut Serving,
    lives: &mut Vec<Live>,
    rank: usize,
    rng: &mut Rng,
    job: RoundJob,
    window: Option<&mut WindowRank>,
) -> RoundOutcome {
    let RoundJob {
        round,
        step,
        mut joining,
        sidecar_us,
        retiring,
        diverge_here,
    } = job;
    // A lane whose retirement lands this boundary reports `gone`, so the
    // boundary plan agrees the retirement on every rank.
    for lane in lives.iter_mut() {
        if retiring.contains(&lane.slot) {
            lane.gone = true;
        }
    }
    // Record the rank's input view before the round mutates state.
    let now = std::time::Instant::now();
    let mut inputs = RankInputs {
        sidecar_us,
        acceptance_rounds: rng.range(0, 3),
        ..Default::default()
    };
    for lane in lives.iter_mut().chain(joining.iter_mut()) {
        if let Some(sidecar) = lane.mtp.as_mut() {
            if inputs.acceptance_rounds > 0 {
                let accepted = (7usize + rank + rng.below(2)) % 8;
                sidecar.observe_round(7, accepted, false, lane.generated as u32, None);
            }
            let curve = sidecar.survival.curve();
            inputs.acceptance_curve.push(format!(
                "{:.3}/{:.3}/{:.3}",
                curve.first().copied().unwrap_or(0.0),
                curve.get(2).copied().unwrap_or(0.0),
                curve.get(6).copied().unwrap_or(0.0),
            ));
        } else {
            inputs.acceptance_curve.push("dense".to_string());
        }
    }
    serving.measured_round_costs = seeded_round_costs(rng, now);
    serving.mtp_round_costs = serving.measured_round_costs.clone();
    serving.mtp_costs = seeded_dense_costs(rng);
    for name in FUZZ_GRAPHS {
        inputs.round_median_us.push((
            name.to_string(),
            serving.measured_round_costs.median_at(now, name),
        ));
    }
    for lanes in [1usize, 8, 16, 32] {
        inputs.dense_rate.push((
            lanes,
            serving
                .mtp_costs
                .dense
                .get(lanes)
                .and_then(|window| window.rate())
                .map(|rate| rate as u64),
        ));
    }
    // Rank-local delay: stagger the reports inside the board round.
    let delay_us = rng.range(0, 150) as u64;
    inputs.delay_us = delay_us;
    if delay_us > 0 {
        std::thread::sleep(std::time::Duration::from_micros(delay_us));
    }
    let mut record = RankRound {
        round,
        inputs,
        live: lives.iter().map(|lane| lane.slot).collect(),
        ceilings: lives
            .iter()
            .map(|lane| crate::serve::mtp::cohort_lane_ceiling(lane, &serving.mtp_policy))
            .collect(),
        sidecars: lives.iter().map(|lane| lane.mtp.is_some()).collect(),
        ..Default::default()
    };
    let decoded = (|| -> Result<bool> {
        // Every decoder is pre-filled before it joins, so this boundary never
        // prices a prefill. `submit_step_plan` also forces the flag false
        // while `joining` is non-empty.
        let plan = serving.submit_step_plan(
            lives,
            &joining,
            step,
            false,
            &std::collections::BTreeSet::new(),
        )?;
        let fallback = serving.fallback_round;
        record.fallback = fallback;
        // The retirement and the join are world facts now. Remove the rows
        // the plan retired (as `retire_planned_lanes` does) and make the
        // joiners live before the actual decode set is priced.
        lives.retain(|lane| !plan.retires(lane.slot));
        if lives.is_empty() && joining.is_empty() {
            // The wave drained: nothing left to price or launch.
            record.live.clear();
            record.ceilings.clear();
            record.sidecars.clear();
            return Ok(true);
        }
        lives.append(&mut joining);
        record.live = lives.iter().map(|lane| lane.slot).collect();
        record.ceilings = lives
            .iter()
            .map(|lane| crate::serve::mtp::cohort_lane_ceiling(lane, &serving.mtp_policy))
            .collect();
        record.sidecars = lives.iter().map(|lane| lane.mtp.is_some()).collect();
        if fallback {
            serving.submit_fallback_plan(lives, step)?;
        }
        let fingerprint = serving.wave_fingerprint(lives)?;
        serving.vote_wave(fingerprint)?;
        serving.launch_fingerprint = Some(fingerprint);
        record.vote = Some(format!("{fingerprint:?}"));
        let (launches, kinds) = planned_launches(serving, lives)?;
        for (index, (graph, slots)) in launches.iter().enumerate() {
            let graph = if diverge_here && index == 0 {
                "decode1"
            } else {
                graph.as_str()
            };
            serving.launch(step, graph)?;
            record.launched.push((graph.to_string(), slots.clone()));
            if let Some(kind) = kinds.get(index).copied() {
                for slot in slots {
                    if let Some(lane) = lives.iter_mut().find(|lane| lane.slot == *slot) {
                        advance_group(lane, kind);
                    }
                }
            }
        }
        // The wide successor's window board runs while a steady wide round is
        // on the device, under `decode_cohort_plan`'s `staged_next` rule on
        // the world plan, so every rank runs the same boards. The armed rank
        // reaches its board only after every peer's has timed out and
        // returned.
        if let Some(window) = window {
            let wide_min = crate::serve::mtp::cohort_plan_min_lanes(
                serving.mtp_costs.cohort_mask_limit,
                serving.mtp_costs.wide_cohort,
            );
            let steady = serving.wide_round.as_ref().is_some_and(|wide| {
                wide.priced
                    && wide.groups.len() == 1
                    && lives.len() >= wide_min
                    && wide.groups[0].kind != CohortKind::Dense
            });
            if steady {
                let arm = window.arm;
                let armed = arm.board == window.boards;
                let late_board = armed && arm.fault == WindowFault::LateBoard;
                window.boards += 1;
                serving.spec_next_step = Some(step + 1);
                if late_board && arm.rank == rank {
                    let world = serving.rank_world().expect("the fuzz rank's world");
                    window.late.expire(&world, serving.plan_seq + 1, rank);
                }
                let discards = serving.window_discards;
                let prepared = serving.prepare_wide_window(lives, &[]);
                if late_board && arm.rank != rank {
                    window.late.peer_returned();
                }
                prepared?;
                record.window_discarded = Some(serving.window_discards > discards);
                if armed && arm.fault == WindowFault::LateHangup {
                    window.cell_end = Some(round);
                    window.hangup_at = Some(if rank == arm.rank { round + 1 } else { round });
                }
            }
            // The round's publication: a socket write that fails is this
            // rank's own observation of the hang-up, and `apply_mtp_commit`
            // holds the lane through a pending window plan.
            if window.hangup_at == Some(round) {
                for lane in lives.iter_mut() {
                    let gone = anyhow::Error::new(ClientGone);
                    assert!(cancel_gone_lane(lane, &gone, &mut serving.metrics));
                    serving.hold_window_hangup(lane);
                }
            }
        }
        serving.wide_round = None;
        serving.legacy_round = None;
        Ok(false)
    })();
    let (error, drained) = match decoded {
        Ok(drained) => (None, drained),
        Err(error) => {
            record.error = Some(format!("{error:#}"));
            record.gate_wave_scoped = error
                .downcast_ref::<ember_cuda::LaunchGateError>()
                .is_some_and(ember_cuda::LaunchGateError::wave_scoped);
            (Some(error), false)
        }
    };
    RoundOutcome {
        record,
        error,
        drained,
    }
}

/// Run the warm prefix: one complete earlier wave of eight fixed lanes through
/// the measured round body, then drop its remaining lane and cross the wave
/// boundary the boot's next wave crosses. The prefix has its own RNG stream so
/// the measured schedule's stream is byte-identical to the cold arm's.
fn run_warm_prefix(
    serving: &mut Serving,
    conn: &RankConn,
    rank: usize,
    schedule: &Schedule,
    run: &mut RankRun,
) -> Result<()> {
    let mut rng = Rng::new(schedule.seed ^ WARM_SALT);
    let specs = warm_specs(&mut rng);
    let mut lives = joined_lives(
        conn,
        specs.iter().filter(|lane| lane.join_at == 0),
        rank,
        &mut rng,
    );
    for round in 0..WARM_ROUNDS {
        let mut sidecar_us = Vec::new();
        let joining: Vec<Live> = specs
            .iter()
            .filter(|lane| lane.join_at == round && round > 0)
            .map(|spec| fuzz_joiner(conn, spec, rank, &mut rng, &mut sidecar_us))
            .collect();
        let retiring = specs
            .iter()
            .filter(|lane| lane.retire_at == Some(round))
            .map(|lane| lane.slot)
            .collect();
        let RoundOutcome { record, error, .. } = run_round(
            serving,
            &mut lives,
            rank,
            &mut rng,
            RoundJob {
                round,
                step: round as u64,
                joining,
                sidecar_us,
                retiring,
                diverge_here: false,
            },
            None,
        );
        if let Some(error) = error {
            run.rounds.push(record);
            return Err(error.context(format!("warm prefix round {round}")));
        }
        if std::env::var_os("SIM4_WORLD_FUZZ_TRACE").is_some() {
            eprintln!(
                "[ world fuzz trace ] seed {} warm round {round} rank {rank} live {:?} \
                 ceilings {:?} launched {:?}",
                schedule.seed, record.live, record.ceilings, record.launched
            );
        }
        run.rounds.push(record);
    }
    // The earlier wave's surviving replacement lanes leave with the wave; the
    // production boundary is what abandons whatever the next generation
    // staged. The eight original lanes already retired through the second
    // boundary's plan and fallback.
    lives.clear();
    serving.begin_wave(WARM_NEXT_WAVE);
    Ok(())
}

/// Run one seed's four ranks. Every rank reads the same schedule and the same
/// lane records; only the rank-local timing and acceptance views differ.
fn run_seed(schedule: &Schedule, start: Start) -> Vec<Result<RankRun>> {
    // The CI tests share the machine with the rest of the suite; a desync is
    // typed at once, so a long deadline costs nothing on the agreeing path.
    run_seed_with_timeout(schedule, start, std::time::Duration::from_secs(60), None)
}

/// `diverge` names one rank that launches a different graph than the plan at
/// round 2. It is the harness's negative control: the four choices must differ
/// and be reported.
fn run_seed_with_divergence(
    schedule: &Schedule,
    start: Start,
    diverge: Option<usize>,
) -> Vec<Result<RankRun>> {
    run_seed_with_timeout(schedule, start, std::time::Duration::from_secs(60), diverge)
}

/// The wave-scoped skew arm: run one seed and keep the world so the caller can
/// assert it survived.
fn run_seed_with_skew(
    schedule: &Schedule,
    start: Start,
    skew: SkewArm,
    timeout: std::time::Duration,
) -> (
    std::sync::Arc<crate::rank_group::RankWorld>,
    Vec<Result<RankRun>>,
) {
    run_seed_world(schedule, start, timeout, None, Some(skew), None)
}

fn run_seed_with_timeout(
    schedule: &Schedule,
    start: Start,
    timeout: std::time::Duration,
    diverge: Option<usize>,
) -> Vec<Result<RankRun>> {
    run_seed_world(schedule, start, timeout, diverge, None, None).1
}

/// The wide-successor arm: run one seed with the window board on every rank.
fn run_seed_with_window(
    schedule: &Schedule,
    start: Start,
    window: WindowArm,
    timeout: std::time::Duration,
) -> (
    std::sync::Arc<crate::rank_group::RankWorld>,
    Vec<Result<RankRun>>,
) {
    run_seed_world(schedule, start, timeout, None, None, Some(window))
}

fn run_seed_world(
    schedule: &Schedule,
    start: Start,
    timeout: std::time::Duration,
    diverge: Option<usize>,
    skew: Option<SkewArm>,
    window: Option<WindowArm>,
) -> (
    std::sync::Arc<crate::rank_group::RankWorld>,
    Vec<Result<RankRun>>,
) {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], timeout)
        .expect("a four-rank test world");
    let catalog = fuzz_catalog();
    // The late rank's window board waits here until every peer's has returned.
    let late = LatePlanRank::default();
    let results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world = std::sync::Arc::clone(&world);
            let schedule = schedule.clone();
            let catalog = catalog.clone();
            let window = window.map(|arm| (arm, &late));
            handles.push(scope.spawn(move || {
                run_rank(
                    rank, &world, &schedule, &catalog, start, diverge, skew, window,
                )
            }));
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a rank thread panicked")))
            })
            .collect()
    });
    (world, results)
}

fn run_rank(
    rank: usize,
    world: &std::sync::Arc<crate::rank_group::RankWorld>,
    schedule: &Schedule,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
    start: Start,
    diverge: Option<usize>,
    skew: Option<SkewArm>,
    window: Option<(WindowArm, &LatePlanRank)>,
) -> Result<RankRun> {
    let mut serving = replay_serving(false, &[], false);
    let mut window = window.map(|(arm, late)| WindowRank {
        arm,
        late,
        boards: 0,
        cell_end: None,
        hangup_at: None,
    });
    serving.rank = rank;
    serving.world = true;
    serving.test_world = Some(std::sync::Arc::clone(world));
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = fuzz_policy(catalog);
    serving.mtp_costs = crate::mtp_serve::DenseFallbackPolicy {
        cohort_mask_limit: usize::MAX,
        ..Default::default()
    };
    serving.decode_wave = DecodeWave::Batched;
    // The gb202 contract names the dense decode ladder (decode16/8/4/2/1) the
    // mask's dense groups price.
    let manifest = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    serving.contracts.model = ember_core::Metadata::parse(manifest, u64::MAX)
        .expect("the gb202 manifest")
        .model_contract()
        .expect("a model contract");
    serving.begin_wave(1);

    let launches = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let hooks = crate::serve::sim4::Hooks {
        world: std::sync::Arc::clone(world),
        rank,
        ordinal: 0,
        launches: std::sync::Arc::clone(&launches),
        prefill_delay: std::time::Duration::ZERO,
        decode_delay: std::sync::Arc::new(|_| std::time::Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };

    let mut run = RankRun::default();
    let conn = RankConn::new();
    let mut rng = Rng::new(schedule.seed ^ (0xA5A5_5A5A_0000_0000 | rank as u64));

    let result = crate::serve::sim4::with_hooks(hooks, || -> Result<()> {
        if start == Start::Warm {
            run_warm_prefix(&mut serving, &conn, rank, schedule, &mut run)?;
            run.prefix_rounds = run.rounds.len();
            run.prefix_launches = launches.lock().map(|log| log.len()).unwrap_or(0);
            if std::env::var_os("SIM4_WORLD_FUZZ_TRACE").is_some() {
                eprintln!(
                    "[ world fuzz trace ] seed {} rank {rank} warm state: generation {} \
                     plan_seq {} submission {} prefix rounds {} prefix launches {}",
                    schedule.seed,
                    serving.generation,
                    serving.plan_seq,
                    serving.submission,
                    run.prefix_rounds,
                    run.prefix_launches
                );
            }
        }

        // The lanes joined before the first measured round, in admission order.
        let mut lives = joined_lives(
            &conn,
            schedule.lanes.iter().filter(|lane| lane.join_at == 0),
            rank,
            &mut rng,
        );

        for round in 0..schedule.rounds {
            // The skew arm treats each round as one front wave, so a failed
            // wave is followed by a genuinely fresh launch generation (the
            // production wave boundary). The agreeing arms keep their single
            // wave and their unchanged gate ordinals; a warm arm keeps the
            // generation the prefix's closing boundary opened.
            if skew.is_some() {
                let generation = start.measured_wave(round, true);
                serving.begin_wave(generation);
                let armed = skew.filter(|skew| skew.rank == rank && skew.round == round);
                serving.arm_gate_skew(armed.map(|skew| crate::serve::gate_skew::GateSkew {
                    wave: generation,
                    entry: skew.entry,
                }));
            }
            // The joiners this boundary admits, in admission order. No client
            // arrives after the hang-up arm's cell ended.
            let cell_end = window.as_ref().and_then(|window| window.cell_end);
            let mut sidecar_us: Vec<u64> = Vec::new();
            let joining: Vec<Live> = schedule
                .lanes
                .iter()
                .filter(|lane| {
                    lane.join_at == round && round > 0 && cell_end.is_none_or(|end| round <= end)
                })
                .map(|spec| fuzz_joiner(&conn, spec, rank, &mut rng, &mut sidecar_us))
                .collect();
            let retiring = schedule
                .lanes
                .iter()
                .filter(|lane| lane.retire_at == Some(round))
                .map(|lane| lane.slot)
                .collect();
            let RoundOutcome {
                record,
                error,
                drained,
            } = run_round(
                &mut serving,
                &mut lives,
                rank,
                &mut rng,
                RoundJob {
                    round,
                    step: round as u64,
                    joining,
                    sidecar_us,
                    retiring,
                    diverge_here: diverge == Some(rank) && round == 2,
                },
                window.as_mut(),
            );
            if let Some(error) = error {
                let reason = format!("seed {} round {round}: {error:#}", schedule.seed);
                // Classify exactly as the production dispatch loop does. A
                // wave-scoped gate failure fails this round's wave only: every
                // rank took the same entry, the generation is skipped, and the
                // next round is a fresh wave. Any other failure still aborts
                // the world.
                let aborts_world =
                    crate::serve::wave_failure_aborts_world(&BatchFailure::Wave(error));
                let continue_wave = skew.is_some() && record.gate_wave_scoped && !aborts_world;
                run.rounds.push(record);
                if continue_wave {
                    continue;
                }
                world.abort(rank, &reason);
                run.abort = Some(reason);
                return Ok(());
            }
            if std::env::var_os("SIM4_WORLD_FUZZ_TRACE").is_some() {
                eprintln!(
                    "[ world fuzz trace ] seed {} round {round} rank {rank} live {:?} \
                     ceilings {:?} launched {:?}",
                    schedule.seed, record.live, record.ceilings, record.launched
                );
            }
            run.rounds.push(record);
            if drained {
                break;
            }
        }
        Ok(())
    });
    run.launches = launches.lock().map(|log| log.clone()).unwrap_or_default();
    match result {
        Ok(()) => Ok(run),
        Err(error) => {
            run.abort = Some(format!("{error:#}"));
            Err(error)
        }
    }
}

/// The four rank runs' agreement: the ordered graph list, the voted shape and
/// the physical lane order on every round. `None` is agreement; `Some` names
/// the first round that differs.
fn disagreement(results: &[Result<RankRun>]) -> Option<(usize, String)> {
    let mut runs = results
        .iter()
        .enumerate()
        .filter_map(|(rank, result)| result.as_ref().ok().map(|run| (rank, run)));
    let Some((base_rank, base)) = runs.next() else {
        return Some((0, "no rank produced a run".to_string()));
    };
    for (rank, other) in runs {
        // Only the measured part is compared. The warm prefix is the same
        // fixed wave on every rank, and its rounds and gate entries precede
        // the schedule's; a comparison that included them would index the
        // schedule's rounds wrongly.
        if other.measured_rounds().len() != base.measured_rounds().len() {
            return Some((
                0,
                format!(
                    "rank {rank} ran {} measured rounds, rank {base_rank} ran {}",
                    other.measured_rounds().len(),
                    base.measured_rounds().len()
                ),
            ));
        }
        // The gate's ordered log is the first witness: it names the graph and
        // ordinal that split, even when the abort wakes a peer inside its vote
        // and that peer never records the vote shape.
        if let Some((at, expected, got)) =
            first_log_split(base.measured_launches(), other.measured_launches())
        {
            return Some((
                at.min(other.measured_rounds().len().saturating_sub(1)),
                format!(
                    "rank {rank} gated a different entry {at} from rank {base_rank}: \
                     expected {expected:?}, got {got:?}"
                ),
            ));
        }
        for (round, (a, b)) in other
            .measured_rounds()
            .iter()
            .zip(base.measured_rounds())
            .enumerate()
        {
            if a.launched != b.launched
                || a.vote != b.vote
                || a.live != b.live
                || a.ceilings != b.ceilings
                || a.sidecars != b.sidecars
            {
                return Some((
                    round,
                    format!(
                        "rank {rank} chose {:?} (live {:?}, ceilings {:?}, sidecars {:?}) \
                         where rank {base_rank} chose {:?} (live {:?}, ceilings {:?}, \
                         sidecars {:?}); votes {:?} != {:?}",
                        a.launched,
                        a.live,
                        a.ceilings,
                        a.sidecars,
                        b.launched,
                        b.live,
                        b.ceilings,
                        b.sidecars,
                        a.vote,
                        b.vote
                    ),
                ));
            }
        }
    }
    for (rank, result) in results.iter().enumerate() {
        match result {
            Ok(run) => {
                if let Some(reason) = &run.abort {
                    return Some((
                        run.measured_rounds().len().saturating_sub(1),
                        format!("rank {rank} aborted: {reason}"),
                    ));
                }
            }
            Err(error) => {
                return Some((0, format!("rank {rank} failed: {error:#}")));
            }
        }
    }
    None
}

/// The last few gated entries, for a diagnostic line that does not dump a
/// whole schedule's launch log.
fn short_log(log: &[(u64, u64, String)]) -> String {
    if log.len() <= 8 {
        return format!("{log:?}");
    }
    format!("[{} entries; tail {:?}]", log.len(), &log[log.len() - 4..])
}

/// The first gated entry where two ranks diverged, with the entries on each
/// side. `None` is an identical ordered log.
fn first_log_split(
    base: &[(u64, u64, String)],
    other: &[(u64, u64, String)],
) -> Option<(usize, (u64, u64, String), Option<(u64, u64, String)>)> {
    let at = base
        .iter()
        .zip(other)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| base.len().min(other.len()));
    if at == base.len() && base.len() == other.len() {
        return None;
    }
    Some((
        at,
        base.get(at)
            .cloned()
            .unwrap_or((0, 0, "<none>".to_string())),
        other.get(at).cloned(),
    ))
}

/// Print one mismatch with the four choices and the four input views. Called
/// the moment a seed disagrees; the sweep keeps running.
fn report_mismatch(
    seed: u64,
    schedule: &Schedule,
    start: Start,
    round: usize,
    detail: &str,
    results: &[Result<RankRun>],
) {
    eprintln!(
        "[ world fuzz MISMATCH ] seed {seed} start {} round {round} lanes {} (target {}) \
         rounds {}",
        start.label(),
        schedule
            .lanes
            .iter()
            .filter(|lane| lane.join_at <= round && lane.retire_at.is_none_or(|at| at > round))
            .count(),
        schedule.target,
        schedule.rounds
    );
    eprintln!("[ world fuzz MISMATCH ] {detail}");
    for (rank, result) in results.iter().enumerate() {
        match result {
            Ok(run) => {
                let chosen = run.measured_rounds().get(round);
                eprintln!(
                    "[ world fuzz MISMATCH ] rank {rank} launches {}",
                    short_log(run.measured_launches())
                );
                match chosen {
                    Some(chosen) => eprintln!(
                        "[ world fuzz MISMATCH ] rank {rank} round {} launched {:?} vote {:?} \
                         live {:?} ceilings {:?} sidecars {:?} error {:?} inputs {}",
                        chosen.round,
                        chosen.launched,
                        chosen.vote,
                        chosen.live,
                        chosen.ceilings,
                        chosen.sidecars,
                        chosen.error,
                        chosen.inputs.describe()
                    ),
                    None => eprintln!(
                        "[ world fuzz MISMATCH ] rank {rank} stopped after {} measured rounds \
                         ({} measured gated entries, {} warm prefix entries)",
                        run.measured_rounds().len(),
                        run.measured_launches().len(),
                        run.prefix_launches,
                    ),
                }
            }
            Err(error) => {
                eprintln!("[ world fuzz MISMATCH ] rank {rank} failed: {error:#}");
            }
        }
    }
}

/// Compare the two arms' measured per-round lane state for one seed: the live
/// slots, their ceilings and their sidecars. These are the inputs both arms
/// derived from the same schedule and the same salted rank-local streams.
///
/// Launch agreement is checked within each arm (`disagreement`); the
/// cross-arm check compares the measured lane state after different warm-up
/// histories. `None` is equality, or only one arm ran (`SIM4_WORLD_FUZZ_START`).
fn arm_state_split(
    schedule: &Schedule,
    cold: &[Result<RankRun>],
    warm: &[Result<RankRun>],
) -> Option<String> {
    for (rank, (cold, warm)) in cold.iter().zip(warm).enumerate() {
        match (cold, warm) {
            (Ok(cold), Ok(warm)) => {
                let cold_rounds = cold.measured_rounds();
                let warm_rounds = warm.measured_rounds();
                if cold_rounds.len() != warm_rounds.len() {
                    return Some(format!(
                        "seed {} rank {rank} ran {} cold / {} warm measured rounds",
                        schedule.seed,
                        cold_rounds.len(),
                        warm_rounds.len()
                    ));
                }
                for (round, (cold, warm)) in cold_rounds.iter().zip(warm_rounds).enumerate() {
                    if cold.live != warm.live
                        || cold.ceilings != warm.ceilings
                        || cold.sidecars != warm.sidecars
                    {
                        return Some(format!(
                            "seed {} rank {rank} measured round {round} read different lanes: \
                             cold (live {:?}, ceilings {:?}, sidecars {:?}), warm (live {:?}, \
                             ceilings {:?}, sidecars {:?})",
                            schedule.seed,
                            cold.live,
                            cold.ceilings,
                            cold.sidecars,
                            warm.live,
                            warm.ceilings,
                            warm.sidecars
                        ));
                    }
                }
            }
            (Err(_), Err(_)) => {}
            (cold, warm) => {
                return Some(format!(
                    "seed {} rank {rank} finished in one start state only: cold {:?}, warm {:?}",
                    schedule.seed,
                    cold.as_ref().err().map(|error| format!("{error:#}")),
                    warm.as_ref().err().map(|error| format!("{error:#}")),
                ));
            }
        }
    }
    None
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// One fast schedule, in CI: the harness itself must agree on a real
/// four-rank boot. The sweep below is the exploration arm.
#[test]
fn sim4_world_fuzz_agrees_on_one_schedule() {
    let _serial = fuzz_gate_serial();
    // This seed draws the 32-lane target, so the CI arm gates the widest
    // shape the ticket names, not only the 16/17-lane band.
    let schedule = schedule_for(1_000_008);
    let mut cold_results: Option<Vec<Result<RankRun>>> = None;
    let mut warm_results: Option<Vec<Result<RankRun>>> = None;
    for start in Start::selected() {
        let results = run_seed(&schedule, start);
        if let Some((round, detail)) = disagreement(&results) {
            report_mismatch(1_000_008, &schedule, start, round, &detail, &results);
            panic!("seed 1000008 ({}) disagreed: {detail}", start.label());
        }
        let runs: Vec<&RankRun> = results
            .iter()
            .filter_map(|result| result.as_ref().ok())
            .collect();
        assert_eq!(runs.len(), 4, "{}: four ranks must finish", start.label());
        // The dimension must be real: cold starts with no prefix, warm gates
        // one earlier generation through the production boundary.
        match start {
            Start::Cold => {
                assert_eq!(runs[0].prefix_rounds, 0, "cold must have no prefix");
                assert_eq!(runs[0].prefix_launches, 0, "cold must have no prefix");
            }
            Start::Warm => {
                assert_eq!(
                    runs[0].prefix_rounds, WARM_ROUNDS,
                    "the warm arm must run its earlier wave"
                );
                assert!(
                    runs[0].prefix_launches > 0,
                    "the warm prefix must gate launches"
                );
                assert_eq!(
                    runs[0].rounds[0].live.len(),
                    WARM_LANES,
                    "the prefix opens with the fixed lane cohort"
                );
                assert!(
                    runs[0].rounds[1].fallback,
                    "the prefix's retirement/join boundary must take the fallback round"
                );
                assert!(
                    runs[0].launches[..runs[0].prefix_launches]
                        .iter()
                        .all(|(generation, _, _)| *generation == 1),
                    "the prefix must gate in the boot's first generation: {:?}",
                    &runs[0].launches[..runs[0].prefix_launches]
                );
            }
        }
        let measured = runs[0].measured_rounds();
        assert_eq!(measured.len(), schedule.rounds, "{}", start.label());
        assert_eq!(
            measured[0].live.len(),
            32,
            "{}: the CI seed must open at the 32-lane target: {:?}",
            start.label(),
            measured[0].live.len()
        );
        assert!(
            measured.iter().all(|round| !round.launched.is_empty()),
            "{}: every round must gate at least one graph: {:?}",
            start.label(),
            measured
                .iter()
                .map(|r| r.launched.len())
                .collect::<Vec<_>>()
        );
        assert!(
            measured.iter().any(|round| round.fallback),
            "{}: the schedule must enter the fallback round: {:?}",
            start.label(),
            measured
                .iter()
                .map(|round| round.fallback)
                .collect::<Vec<_>>()
        );
        match start {
            Start::Cold => cold_results = Some(results),
            Start::Warm => warm_results = Some(results),
        }
    }
    // Both arms must read the same measured lanes. Warm state may move gate
    // ordinals and generations; it must not move the schedule's live slots,
    // ceilings or sidecar set (the launch plan's cross-run clock sensitivity
    // is why `arm_state_split`, not the launch list, is the invariant here).
    if let (Some(cold), Some(warm)) = (&cold_results, &warm_results) {
        if let Some(detail) = arm_state_split(&schedule, cold, warm) {
            eprintln!("[ world fuzz MISMATCH ] {detail}");
            panic!("{detail}");
        }
    }
}

/// A physical slot reused after its lane retired must carry a new request
/// generation. The executor ledger, the state-row fingerprint and stale-row
/// validation all key on `(slot, generation)`; if a replacement lane kept the
/// old generation, the fuzzer would silently exercise a renamed row instead of
/// a replaced one and could not catch a stale completion accepted across the
/// retirement.
#[test]
fn sim4_world_fuzz_reused_slots_get_a_new_generation() {
    let mut reused = 0usize;
    for seed in 1_000_000..1_000_064 {
        let schedule = schedule_for(seed);
        let mut owners: std::collections::BTreeMap<i64, i64> = Default::default();
        for lane in &schedule.lanes {
            if let Some(previous) = owners.insert(lane.slot, lane.generation) {
                reused += 1;
                assert_ne!(
                    lane.generation, previous,
                    "seed {seed}: slot {} reused at round {} kept generation {previous}",
                    lane.slot, lane.join_at
                );
            }
        }
    }
    assert!(reused > 0, "the seed band never reused a retired slot");
}

/// The negative control: one rank launching a graph the plan did not name is a
/// disagreement, reported with the round and the four errors. A harness that
/// cannot see this split cannot see a real one either.
#[test]
fn sim4_world_fuzz_reports_a_rank_that_launches_a_different_graph() {
    let _serial = fuzz_gate_serial();
    let schedule = schedule_for(1_000_003);
    let mut reported = Vec::new();
    for start in Start::selected() {
        let results = run_seed_with_divergence(&schedule, start, Some(2));
        let (round, detail) = disagreement(&results)
            .unwrap_or_else(|| panic!("{}: the divergent graph was not reported", start.label()));
        report_mismatch(1_000_003, &schedule, start, round, &detail, &results);
        assert_eq!(
            round,
            2,
            "{}: the divergence is at round 2: {detail}",
            start.label()
        );
        assert!(
            results.iter().any(|result| match result {
                Ok(run) => run
                    .measured_launches()
                    .iter()
                    .any(|(_, _, graph)| graph == "decode1"),
                Err(_) => false,
            }),
            "{}: the divergent launch was not attempted: {detail}",
            start.label()
        );
        assert!(
            results.iter().any(|result| match result {
                Ok(run) => run
                    .measured_rounds()
                    .get(2)
                    .is_some_and(|round| round.error.is_some()),
                Err(_) => true,
            }),
            "{}: the gate did not record the refused round: {results:?}",
            start.label()
        );
        reported.push(round);
    }
    assert!(
        reported.windows(2).all(|pair| pair[0] == pair[1]),
        "the negative control must be reported at the same round in every start state: \
         {reported:?}"
    );
}

/// The wave-scoped arm: one rank renames a gated entry of the second round's
/// wave through the production fault-injection seam. Every rank takes that
/// entry, the wave fails typed, and the harness continues instead of aborting
/// the world; the next wave must serve on all four ranks.
#[test]
fn sim4_world_fuzz_survives_a_wave_scoped_gate_skew() {
    let _serial = fuzz_gate_serial();
    let schedule = schedule_for(1_000_008);
    let skew = SkewArm {
        rank: 0,
        round: 1,
        entry: 2,
    };
    for start in Start::selected() {
        let (world, results) =
            run_seed_with_skew(&schedule, start, skew, std::time::Duration::from_secs(10));
        assert_eq!(
            world.abort_reason(),
            None,
            "{}: a wave-scoped gate failure must not abort the world",
            start.label()
        );
        let gate = world.gate();
        assert!(
            !gate.is_aborted(),
            "{}: the launch gate must stay open",
            start.label()
        );
        assert!(
            !gate.failure_open(),
            "{}: every rank took the failed entry, so its generation must be closed",
            start.label()
        );
        assert_eq!(results.len(), 4, "{}: four rank outcomes", start.label());
        let runs: Vec<&RankRun> = results
            .iter()
            .map(|result| result.as_ref().expect("every rank finishes"))
            .collect();
        for (rank, run) in runs.iter().enumerate() {
            assert!(
                run.abort.is_none(),
                "{}: rank {rank} aborted: {:?}",
                start.label(),
                run.abort
            );
            let measured = run.measured_rounds();
            assert_eq!(
                run.rounds.len(),
                run.prefix_rounds + schedule.rounds,
                "{}: rank {rank} dropped a round after the failed wave",
                start.label()
            );
            assert_eq!(
                measured.len(),
                schedule.rounds,
                "{}: rank {rank} ran a different measured schedule",
                start.label()
            );
            let failed: Vec<usize> = measured
                .iter()
                .filter(|round| round.error.is_some())
                .map(|round| round.round)
                .collect();
            assert_eq!(
                failed,
                vec![1],
                "{}: the skew fails exactly the second measured wave, not a later one",
                start.label()
            );
            assert!(
                measured[1].gate_wave_scoped,
                "{}: the failed round is a wave-scoped gate failure: {:?}",
                start.label(),
                measured[1].error
            );
            // The next wave serves: it has no error and gates its plan's
            // launches.
            assert!(
                measured[2].error.is_none(),
                "{}: the wave after the skew failed: {:?}",
                start.label(),
                measured[2].error
            );
            assert!(
                !measured[2].launched.is_empty(),
                "{}: the next wave gated no launch",
                start.label()
            );
            let last = measured.last().expect("the schedule has a last round");
            assert!(
                last.error.is_none(),
                "{}: the schedule did not finish",
                start.label()
            );
            assert!(
                !last.launched.is_empty(),
                "{}: the last wave gated no launch",
                start.label()
            );
        }
        // The ranks re-converge: the first wave after the failure gates the
        // same ordered launches on every rank.
        let expected = &runs[0].measured_rounds()[2].launched;
        for (rank, run) in runs.iter().enumerate().skip(1) {
            assert_eq!(
                &run.measured_rounds()[2].launched,
                expected,
                "{}: rank {rank} gated a different launch list after the skew",
                start.label()
            );
        }
    }
}

/// The wide-successor arm (#998, review point 1): one rank reaches a window
/// board only after every peer's has timed out. Every rank discards that
/// window plan, the boundary's fresh board decides, the ranks agree on every
/// round and the world is not aborted.
#[test]
fn sim4_world_fuzz_discards_a_timed_out_window_board_on_every_rank() {
    let _serial = fuzz_gate_serial();
    // Seed 1_000_041 runs six steady single-group wide rounds (eight lanes,
    // twelve rounds), so the late board 1 sits between ordinary ones.
    let schedule = schedule_for(1_000_041);
    for late in [0usize, 3] {
        let arm = WindowArm {
            rank: late,
            board: 1,
            fault: WindowFault::LateBoard,
        };
        let (world, results) = run_seed_with_window(
            &schedule,
            Start::Cold,
            arm,
            std::time::Duration::from_secs(30),
        );
        assert_eq!(world.abort_reason(), None, "late rank {late}");
        assert!(!world.gate().is_aborted(), "late rank {late}");
        assert_eq!(disagreement(&results), None, "late rank {late}");
        let windows: Vec<Vec<(usize, bool)>> = results
            .iter()
            .map(|result| {
                let run = result.as_ref().expect("every rank finishes");
                assert!(run.abort.is_none(), "late rank {late}: {:?}", run.abort);
                let measured = run.measured_rounds();
                assert_eq!(measured.len(), schedule.rounds);
                assert!(measured.iter().all(|round| round.error.is_none()));
                measured
                    .iter()
                    .filter_map(|round| round.window_discarded.map(|d| (round.round, d)))
                    .collect()
            })
            .collect();
        assert!(
            windows[0].len() >= 3,
            "the seed runs {} window boards",
            windows[0].len()
        );
        assert!(
            windows[0][1].1,
            "the late board is discarded: {:?}",
            windows[0]
        );
        for (rank, boards) in windows.iter().enumerate() {
            assert_eq!(
                boards, &windows[0],
                "rank {rank} discards the world's boards"
            );
        }
    }
}

/// The C8 wedge (#998 c57006 part 3): every client hangs up while a window
/// board's round is on the device, as at the end of a bench cell. The peers
/// see the hang-up at that round's publication, one rank a round later. The
/// window plan was agreed before any rank saw it, so whether the boundary
/// installs it, or takes a fresh board with the next key, must not depend on
/// which round a rank saw the socket close: one rank off by one key timed out
/// the board and paired every later plan round with the wrong wave. Every
/// rank must take the same boards, retire the lanes at the same boundary and
/// drain the wave without an abort.
#[test]
fn sim4_world_fuzz_drains_a_hangup_one_rank_sees_a_round_late() {
    let _serial = fuzz_gate_serial();
    let schedule = schedule_for(1_000_041);
    for late in [0usize, 3] {
        let arm = WindowArm {
            rank: late,
            board: 1,
            fault: WindowFault::LateHangup,
        };
        let (world, results) = run_seed_with_window(
            &schedule,
            Start::Cold,
            arm,
            std::time::Duration::from_secs(30),
        );
        assert_eq!(world.abort_reason(), None, "late rank {late}");
        assert!(!world.gate().is_aborted(), "late rank {late}");
        assert_eq!(disagreement(&results), None, "late rank {late}");
        let mut drained_at = Vec::new();
        let mut boards = Vec::new();
        for result in &results {
            let run = result.as_ref().expect("every rank finishes");
            assert!(run.abort.is_none(), "late rank {late}: {:?}", run.abort);
            let measured = run.measured_rounds();
            assert!(measured.iter().all(|round| round.error.is_none()));
            let last = measured.last().expect("the rank ran rounds");
            assert!(
                last.live.is_empty() && last.ceilings.is_empty() && last.sidecars.is_empty(),
                "late rank {late}: the wave drains every lane record: live {:?}, ceilings {:?}, \
                 sidecars {:?}",
                last.live,
                last.ceilings,
                last.sidecars
            );
            drained_at.push(last.round);
            boards.push(
                measured
                    .iter()
                    .filter_map(|round| round.window_discarded.map(|d| (round.round, d)))
                    .collect::<Vec<_>>(),
            );
        }
        assert!(
            drained_at.iter().all(|&at| at == drained_at[0]),
            "late rank {late}: every rank retires the lanes at one boundary: {drained_at:?}"
        );
        assert!(boards[0].len() >= 2, "the seed reaches the armed board");
        assert!(
            !boards[0][1].1,
            "late rank {late}: the armed board agreed a plan every rank may install"
        );
        for (rank, ran) in boards.iter().enumerate() {
            assert_eq!(ran, &boards[0], "rank {rank} runs the world's boards");
        }
    }
}

/// The sweep: every seed in the requested band, one shard at a time.
///
/// ```text
/// SIM4_WORLD_FUZZ_SEED=1000000 SIM4_WORLD_FUZZ_COUNT=1000 \
/// SIM4_WORLD_FUZZ_SHARDS=6 SIM4_WORLD_FUZZ_SHARD=0 \
///   tools/sim4 --ignored sim4_fuzz_world_schedules --nocapture
/// ```
///
/// A disagreement is printed with its seed, round, four choices and four
/// input views; the sweep continues to the end of its band, then fails with
/// every failing seed.
#[test]
#[ignore = "the mask-on world fuzzer: set SIM4_WORLD_FUZZ_SEED/COUNT and run --nocapture"]
fn sim4_fuzz_world_schedules() {
    let seed_start = std::env::var("SIM4_WORLD_FUZZ_SEED")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(1_000_000);
    let count = env_usize("SIM4_WORLD_FUZZ_COUNT", 1);
    let shard = env_usize("SIM4_WORLD_FUZZ_SHARD", 0);
    let shards = env_usize("SIM4_WORLD_FUZZ_SHARDS", 1).max(1);
    let stride = env_usize("SIM4_WORLD_FUZZ_STRIDE", 1).max(1);
    assert!(shard < shards, "shard {shard} is outside {shards} shards");
    let starts = Start::selected();
    let started = std::time::Instant::now();
    let mut failing = Vec::new();
    let mut distinct = std::collections::BTreeSet::new();
    let mut rounds = 0usize;
    let mut lane_hist: std::collections::BTreeMap<usize, usize> = Default::default();
    let mut graph_hist: std::collections::BTreeMap<String, usize> = Default::default();
    let mut max_rounds = 0usize;
    for index in 0..count {
        // Shards interleave; the stride samples a wider band without
        // claiming every seed in it (the ticket's range is 1,000,000 to
        // 1,999,999).
        let seed = seed_start + shard as u64 + index as u64 * (shards * stride) as u64;
        let schedule = schedule_for(seed);
        let mut cold_results: Option<Vec<Result<RankRun>>> = None;
        let mut warm_results: Option<Vec<Result<RankRun>>> = None;
        for start in &starts {
            let results =
                run_seed_with_timeout(&schedule, *start, std::time::Duration::from_secs(5), None);
            rounds += schedule.rounds;
            max_rounds = max_rounds.max(schedule.rounds);
            for run in results.iter().flatten() {
                for record in run.measured_rounds() {
                    *lane_hist.entry(record.live.len()).or_default() += 1;
                    for (graph, _) in &record.launched {
                        *graph_hist.entry(graph.clone()).or_default() += 1;
                    }
                }
            }
            if let Some((round, detail)) = disagreement(&results) {
                report_mismatch(seed, &schedule, *start, round, &detail, &results);
                distinct.insert(format!(
                    "{} round {round}: {}",
                    start.label(),
                    detail.split(';').next().unwrap_or(&detail)
                ));
                if !failing.contains(&seed) {
                    failing.push(seed);
                }
            }
            match start {
                Start::Cold => cold_results = Some(results),
                Start::Warm => warm_results = Some(results),
            }
        }
        // A seed fails if either arm fails, and also if the two arms read
        // different measured lane state.
        if let (Some(cold), Some(warm)) = (&cold_results, &warm_results) {
            if let Some(detail) = arm_state_split(&schedule, cold, warm) {
                eprintln!("[ world fuzz MISMATCH ] {detail}");
                distinct.insert("start-state measured lane split".to_string());
                if !failing.contains(&seed) {
                    failing.push(seed);
                }
            }
        }
        if (index + 1) % 50 == 0 {
            eprintln!(
                "[ world fuzz ] shard {shard}/{shards} {}/{} schedules ({} arm(s) each), \
                 {rounds} arm rounds, {} mismatch seed(s), {:?}",
                index + 1,
                count,
                starts.len(),
                failing.len(),
                started.elapsed()
            );
        }
    }
    let last_seed =
        seed_start + shard as u64 + count.saturating_sub(1) as u64 * (shards * stride) as u64;
    eprintln!(
        "[ world fuzz ] shard {shard}/{shards} done: {count} schedules x {} arm(s), seeds \
         {seed_start}..={last_seed} (stride {}), {rounds} arm rounds, max {max_rounds} \
         rounds/seed, {} mismatch seed(s), {} distinct, {:?}",
        starts.len(),
        shards * stride,
        failing.len(),
        distinct.len(),
        started.elapsed()
    );
    eprintln!("[ world fuzz ] live-lane histogram: {lane_hist:?}");
    eprintln!("[ world fuzz ] graph histogram: {graph_hist:?}");
    // A regression that stopped drawing a ticket width would otherwise pass
    // this sweep. A band of 500 seeds cannot miss any of the five targets
    // (each has probability 1/5 per seed); shorter diagnostic runs print the
    // histograms without the assertion.
    if count >= 500 {
        for lanes in FUZZ_LANES {
            assert!(
                lane_hist.contains_key(&lanes),
                "the sweep never reached {lanes} live lanes: {lane_hist:?}"
            );
        }
        assert!(
            !graph_hist.is_empty(),
            "the sweep never gated a graph: {lane_hist:?}"
        );
    }
    assert!(
        failing.is_empty(),
        "{} failing seed(s) in this shard: {:?}\ndistinct: {:#?}",
        failing.len(),
        failing,
        distinct
    );
}

/// A disagreement must name the actual ranks. If an earlier rank produced no
/// run, filtering the errors out must not renumber the survivors or call the
/// first survivor "rank 0".
#[test]
fn sim4_world_fuzz_disagreement_names_the_actual_ranks() {
    let run = |graph: &str| RankRun {
        launches: vec![(1, 1, graph.to_string())],
        rounds: vec![RankRound {
            round: 0,
            launched: vec![(graph.to_string(), vec![0])],
            ..Default::default()
        }],
        ..Default::default()
    };
    let results = vec![
        Err(anyhow::anyhow!("rank 0 failed before its run")),
        Ok(run("packed-a")),
        Ok(run("packed-b")),
        Ok(run("packed-a")),
    ];
    let (round, detail) = disagreement(&results).expect("rank 2 split from rank 1");
    assert_eq!(round, 0);
    assert!(
        detail.contains("rank 2"),
        "detail must name the diverging rank: {detail}"
    );
    assert!(
        detail.contains("rank 1"),
        "detail must name the comparison base rank: {detail}"
    );
    assert!(
        !detail.contains("rank 0"),
        "rank 0 failed; it is not the comparison base: {detail}"
    );
}
