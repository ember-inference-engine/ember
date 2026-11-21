//! The mask-on world fuzzer: four simulated ranks, one real step board and one
//! real launch gate, random lane schedules.
//!
//! The ticket shape (`FUZZ THE WORLD`): a wave of 8 to 32 live lanes under
//! `EMBER_MTP_COHORT_MASK`, random joins and finishes at every round, and a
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
//! The sweep is ignored by default. Run one shard with:
//!
//! ```text
//! SIM4_WORLD_FUZZ_SEED=1000000 SIM4_WORLD_FUZZ_COUNT=500 \
//! SIM4_WORLD_FUZZ_SHARD=0 SIM4_WORLD_FUZZ_SHARDS=6 \
//!   the simulator --ignored sim4_fuzz_world_schedules --nocapture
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
    let mut free_slots: Vec<i64> = Vec::new();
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
            retired_now.push(lanes[index].slot);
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
    free_slots: &mut Vec<i64>,
    join_at: usize,
) -> LaneSpec {
    let slot = free_slots.pop().unwrap_or_else(|| {
        let slot = *next_slot;
        *next_slot += 1;
        slot
    });
    LaneSpec {
        slot,
        generation: rng.range(1, 3) as i64,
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
    live.ids = vec![1; spec.prompt];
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
    let mut costs = crate::mtp_serve::RoundCosts::new();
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
}

/// What a rank returns after the whole schedule.
#[derive(Clone, Debug, Default)]
struct RankRun {
    rounds: Vec<RankRound>,
    abort: Option<String>,
    launches: Vec<(u64, u64, String)>,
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

/// Run one seed's four ranks. Every rank reads the same schedule and the same
/// lane records; only the rank-local timing and acceptance views differ.
fn run_seed(schedule: &Schedule) -> Vec<Result<RankRun>> {
    // The CI tests share the machine with the rest of the suite; a desync is
    // typed at once, so a long deadline costs nothing on the agreeing path.
    run_seed_with_timeout(schedule, std::time::Duration::from_secs(60), None)
}

/// `diverge` names one rank that launches a different graph than the plan at
/// round 2. It is the harness's negative control: the four choices must differ
/// and be reported.
fn run_seed_with_divergence(schedule: &Schedule, diverge: Option<usize>) -> Vec<Result<RankRun>> {
    run_seed_with_timeout(schedule, std::time::Duration::from_secs(60), diverge)
}

fn run_seed_with_timeout(
    schedule: &Schedule,
    timeout: std::time::Duration,
    diverge: Option<usize>,
) -> Vec<Result<RankRun>> {
    let world = std::sync::Arc::new(
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], timeout)
            .expect("a four-rank test world"),
    );
    let catalog = fuzz_catalog();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world = std::sync::Arc::clone(&world);
            let schedule = schedule.clone();
            let catalog = catalog.clone();
            handles.push(scope.spawn(move || run_rank(rank, &world, &schedule, &catalog, diverge)));
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a rank thread panicked")))
            })
            .collect()
    })
}

fn run_rank(
    rank: usize,
    world: &std::sync::Arc<crate::rank_group::RankWorld>,
    schedule: &Schedule,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
    diverge: Option<usize>,
) -> Result<RankRun> {
    let mut serving = replay_serving(false, &[], false);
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
        // The lanes joined before the first round, in admission order.
        let mut lives: Vec<Live> = schedule
            .lanes
            .iter()
            .filter(|lane| lane.join_at == 0)
            .map(|spec| {
                let mut lane = fuzz_lane(&conn, spec);
                if let Some(sidecar) = lane.mtp.as_mut() {
                    let rounds = rng.range(1, 3);
                    for _ in 0..rounds {
                        let accepted = (spec.accepted + rank + rng.below(3)) % 8;
                        sidecar.observe_round(7, accepted, false, lane.generated as u32, None);
                    }
                }
                lane
            })
            .collect();

        for round in 0..schedule.rounds {
            // The joiners this boundary admits, in admission order.
            let mut sidecar_delays: Vec<u64> = Vec::new();
            let mut joining: Vec<Live> = schedule
                .lanes
                .iter()
                .filter(|lane| lane.join_at == round && round > 0)
                .map(|spec| {
                    let mut lane = fuzz_lane(&conn, spec);
                    if let Some(sidecar) = lane.mtp.as_mut() {
                        // The sidecar's arrival on this rank: a rank-local
                        // delay, then its own acceptance observations.
                        let arrival_us = rng.range(0, 100) as u64;
                        sidecar_delays.push(arrival_us);
                        if arrival_us > 0 {
                            std::thread::sleep(std::time::Duration::from_micros(arrival_us));
                        }
                        let rounds = rng.range(1, 3);
                        for _ in 0..rounds {
                            let accepted = (spec.accepted + rank + rng.below(3)) % 8;
                            sidecar.observe_round(7, accepted, false, lane.generated as u32, None);
                        }
                    }
                    lane
                })
                .collect();
            // A lane whose retirement lands this round reports `gone`, so the
            // boundary plan agrees the retirement on every rank.
            let retiring: std::collections::BTreeSet<i64> = schedule
                .lanes
                .iter()
                .filter(|lane| lane.retire_at == Some(round))
                .map(|lane| lane.slot)
                .collect();
            for lane in &mut lives {
                if retiring.contains(&lane.slot) {
                    lane.gone = true;
                }
            }

            // Record the rank's input view before the round mutates state.
            let now = std::time::Instant::now();
            let mut inputs = RankInputs {
                sidecar_us: sidecar_delays,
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
            serving.measured_round_costs = seeded_round_costs(&mut rng, now);
            serving.mtp_round_costs = serving.measured_round_costs.clone();
            serving.mtp_costs = seeded_dense_costs(&mut rng);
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

            let step = round as u64;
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
            let decoded = (|| -> Result<()> {
                // Every decoder is pre-filled before it joins, so this
                // boundary never prices a prefill. `submit_step_plan` also
                // forces the flag false while `joining` is non-empty.
                serving.submit_step_plan(
                    &lives,
                    &joining,
                    step,
                    false,
                    &std::collections::BTreeSet::new(),
                )?;
                let fallback = serving.fallback_round;
                record.fallback = fallback;
                // The retirement and the join are world facts now. Remove the
                // retired rows and make the joiners live before the actual
                // decode set is priced.
                lives.retain(|lane| !lane.gone);
                lives.append(&mut joining);
                record.live = lives.iter().map(|lane| lane.slot).collect();
                record.ceilings = lives
                    .iter()
                    .map(|lane| crate::serve::mtp::cohort_lane_ceiling(lane, &serving.mtp_policy))
                    .collect();
                record.sidecars = lives.iter().map(|lane| lane.mtp.is_some()).collect();
                if fallback {
                    serving.submit_fallback_plan(&lives, step)?;
                }
                let fingerprint = serving.wave_fingerprint(&lives)?;
                serving.vote_wave(fingerprint)?;
                serving.launch_fingerprint = Some(fingerprint);
                record.vote = Some(format!("{fingerprint:?}"));
                let (launches, kinds) = planned_launches(&serving, &lives)?;
                for (index, (graph, slots)) in launches.iter().enumerate() {
                    let graph = if diverge == Some(rank) && round == 2 && index == 0 {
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
                serving.wide_round = None;
                serving.legacy_round = None;
                Ok(())
            })();
            match decoded {
                Ok(()) => {}
                Err(error) => {
                    record.error = Some(format!("{error:#}"));
                    let reason = format!("seed {} round {round}: {error:#}", schedule.seed);
                    world.abort(rank, &reason);
                    run.rounds.push(record);
                    run.abort = Some(reason);
                    return Ok(());
                }
            }
            if std::env::var_os("SIM4_WORLD_FUZZ_TRACE").is_some() {
                eprintln!(
                    "[ world fuzz trace ] seed {} round {round} rank {rank} live {:?} \
                     ceilings {:?} launched {:?}",
                    schedule.seed, record.live, record.ceilings, record.launched
                );
            }
            run.rounds.push(record);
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
    let runs: Vec<&RankRun> = results
        .iter()
        .filter_map(|result| result.as_ref().ok())
        .collect();
    let Some(base) = runs.first() else {
        return Some((0, "no rank produced a run".to_string()));
    };
    for (rank, other) in runs.iter().enumerate().skip(1) {
        let other = *other;
        if other.rounds.len() != base.rounds.len() {
            return Some((
                0,
                format!(
                    "rank {rank} ran {} rounds, rank 0 ran {}",
                    other.rounds.len(),
                    base.rounds.len()
                ),
            ));
        }
        // The gate's ordered log is the first witness: it names the graph and
        // ordinal that split, even when the abort wakes a peer inside its vote
        // and that peer never records the vote shape.
        if let Some((at, expected, got)) = first_log_split(&base.launches, &other.launches) {
            return Some((
                at.min(other.rounds.len().saturating_sub(1)),
                format!(
                    "rank {rank} gated a different entry {at}: expected {expected:?}, got {got:?}"
                ),
            ));
        }
        for (round, (a, b)) in other.rounds.iter().zip(&base.rounds).enumerate() {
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
                         where rank 0 chose {:?} (live {:?}, ceilings {:?}, sidecars {:?}); \
                         votes {:?} != {:?}",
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
                        run.rounds.len().saturating_sub(1),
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
    round: usize,
    detail: &str,
    results: &[Result<RankRun>],
) {
    eprintln!(
        "[ world fuzz MISMATCH ] seed {seed} round {round} lanes {} (target {}) \
         rounds {}",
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
                let chosen = run.rounds.get(round);
                eprintln!(
                    "[ world fuzz MISMATCH ] rank {rank} launches {}",
                    short_log(&run.launches)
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
                        "[ world fuzz MISMATCH ] rank {rank} stopped after {} rounds",
                        run.rounds.len()
                    ),
                }
            }
            Err(error) => {
                eprintln!("[ world fuzz MISMATCH ] rank {rank} failed: {error:#}");
            }
        }
    }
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
    let results = run_seed(&schedule);
    if let Some((round, detail)) = disagreement(&results) {
        report_mismatch(1_000_008, &schedule, round, &detail, &results);
        panic!("seed 1000008 disagreed: {detail}");
    }
    let runs: Vec<&RankRun> = results
        .iter()
        .filter_map(|result| result.as_ref().ok())
        .collect();
    assert_eq!(runs.len(), 4, "four ranks must finish");
    assert_eq!(runs[0].rounds.len(), schedule.rounds);
    assert_eq!(
        runs[0].rounds[0].live.len(),
        32,
        "the CI seed must open at the 32-lane target: {:?}",
        runs[0].rounds[0].live.len()
    );
    assert!(
        runs[0]
            .rounds
            .iter()
            .all(|round| !round.launched.is_empty()),
        "every round must gate at least one graph: {:?}",
        runs[0]
            .rounds
            .iter()
            .map(|r| r.launched.len())
            .collect::<Vec<_>>()
    );
    assert!(
        runs[0].rounds.iter().any(|round| round.fallback),
        "the schedule must enter the fallback round: {:?}",
        runs[0]
            .rounds
            .iter()
            .map(|round| round.fallback)
            .collect::<Vec<_>>()
    );
}

/// The negative control: one rank launching a graph the plan did not name is a
/// disagreement, reported with the round and the four errors. A harness that
/// cannot see this split cannot see a real one either.
#[test]
fn sim4_world_fuzz_reports_a_rank_that_launches_a_different_graph() {
    let _serial = fuzz_gate_serial();
    let schedule = schedule_for(1_000_003);
    let results = run_seed_with_divergence(&schedule, Some(2));
    let (round, detail) =
        disagreement(&results).unwrap_or_else(|| panic!("the divergent graph was not reported"));
    report_mismatch(1_000_003, &schedule, round, &detail, &results);
    assert_eq!(round, 2, "the divergence is at round 2: {detail}");
    assert!(
        results.iter().any(|result| match result {
            Ok(run) => run.launches.iter().any(|(_, _, graph)| graph == "decode1"),
            Err(_) => false,
        }),
        "the divergent launch was not attempted: {detail}"
    );
    assert!(
        results.iter().any(|result| match result {
            Ok(run) => run.rounds.get(2).is_some_and(|round| round.error.is_some()),
            Err(_) => true,
        }),
        "the gate did not record the refused round: {results:?}"
    );
}

/// The sweep: every seed in the requested band, one shard at a time.
///
/// ```text
/// SIM4_WORLD_FUZZ_SEED=1000000 SIM4_WORLD_FUZZ_COUNT=1000 \
/// SIM4_WORLD_FUZZ_SHARDS=6 SIM4_WORLD_FUZZ_SHARD=0 \
///   the simulator --ignored sim4_fuzz_world_schedules --nocapture
/// ```
///
/// A disagreement is printed with its seed, round, four choices and four
/// input views; the sweep continues to the end of its band, then fails with
/// every failing seed.
#[test]
#[ignore = "the mask-on world fuzzer: set SIM4_WORLD_FUZZ_SEED/COUNT and run --nocapture"]
fn sim4_fuzz_world_schedules() {
    let start = std::env::var("SIM4_WORLD_FUZZ_SEED")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(1_000_000);
    let count = env_usize("SIM4_WORLD_FUZZ_COUNT", 1);
    let shard = env_usize("SIM4_WORLD_FUZZ_SHARD", 0);
    let shards = env_usize("SIM4_WORLD_FUZZ_SHARDS", 1).max(1);
    let stride = env_usize("SIM4_WORLD_FUZZ_STRIDE", 1).max(1);
    assert!(shard < shards, "shard {shard} is outside {shards} shards");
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
        let seed = start + shard as u64 + index as u64 * (shards * stride) as u64;
        let schedule = schedule_for(seed);
        let results = run_seed_with_timeout(&schedule, std::time::Duration::from_secs(5), None);
        rounds += schedule.rounds;
        max_rounds = max_rounds.max(schedule.rounds);
        for run in results.iter().flatten() {
            for record in &run.rounds {
                *lane_hist.entry(record.live.len()).or_default() += 1;
                for (graph, _) in &record.launched {
                    *graph_hist.entry(graph.clone()).or_default() += 1;
                }
            }
        }
        if let Some((round, detail)) = disagreement(&results) {
            report_mismatch(seed, &schedule, round, &detail, &results);
            distinct.insert(format!(
                "round {round}: {}",
                detail.split(';').next().unwrap_or(&detail)
            ));
            failing.push(seed);
        }
        if (index + 1) % 50 == 0 {
            eprintln!(
                "[ world fuzz ] shard {shard}/{shards} {}/{} schedules, {rounds} rounds, \
                 {} mismatch seed(s), {:?}",
                index + 1,
                count,
                failing.len(),
                started.elapsed()
            );
        }
    }
    let last_seed =
        start + shard as u64 + count.saturating_sub(1) as u64 * (shards * stride) as u64;
    eprintln!(
        "[ world fuzz ] shard {shard}/{shards} done: {count} schedules, seeds {start}..={last_seed} \
         (stride {}), {rounds} rounds, max {max_rounds} rounds/seed, {} mismatch seed(s), \
         {} distinct, {:?}",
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
