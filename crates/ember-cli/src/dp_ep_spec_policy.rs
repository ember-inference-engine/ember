//! World-measured adaptive packed speculative token budget (`P`) selection for
//! lockstep DP-Attention + EP-MoE waves.
//!
//! Under DP4-EP4 (`world.parallelism().is_dp_ep()`), all `W` ranks execute the
//! same `packed-speculative{B}x{W}-drafts{D}-tokens{P}` graph in lockstep, so
//! each extra speculative draft token per rank multiplies fleet-wide EP MoE
//! and PCIe All-to-All traffic by `active_ranks`. On `package-dpx3` (`C_rank =
//! 32`, ABI-6 `device_prefix = true`), the catalog declares multiple packed
//! token capacities `P` at each batch width `B` (e.g. `16x8-tokens{47,78,128}`
//! at C64, `12x8-tokens{35,58,96}`, `8x8-tokens{24,64}`, `4x8-tokens{13,32}`,
//! `2x8-tokens{7,16}`, `1x8-tokens{4,8}`), and the GPU's causal prefix
//! allocator distributes `P` tokens across each rank's active lanes by highest
//! on-device draft confidence.
//!
//! Previously, DP-EP always requested `W * lanes` tokens and elected the widest
//! `P` at every batch `B` (`16x8-tokens128` = 512 fleet tokens at C64). This
//! module separates:
//! 1. **Hardware step latency** `T_us(B, P, load_bucket)`: rolling 5-sample
//!    median of lockstep steady-state GPU round times (excluding lazy CUDA
//!    graph build rounds), bucketed by effective full-rank load
//!    `ceil(fleet_lanes / B)` so partial/skewed waves (e.g. C8 `b4` at 8 fleet
//!    lanes) never poison full-occupancy waves (e.g. C16 `b4` at 16 fleet
//!    lanes), learned online across all `W` ranks with zero extra barriers
//!    (piggybacked on `dp_ep_agree_step`).
//! 2. **Per-lane draft survival**: unbiased right-censored geometric hazard MLE
//!    (`trials = min(offered, accepted + 1)`) updated from committed token
//!    counts with zero extra D2H feedback DMAs, blended with the world's live
//!    population hazard (updated only on widest-incumbent / non-tighter rounds
//!    so `device_prefix` selective draft dropping on tighter rungs cannot bias
//!    the population prior upward).
//! 3. **Calibrated `device_prefix` yield ratio**: EWMA of `actual_fleet_emit /
//!    predicted_fleet_emit` per `(B, P, load_bucket)` capturing on-device
//!    confidence water-filling surplus and rung-specific acceptance anomalies.
//! 4. **Rung-local cross-batch survival**: each `(B, P, load_bucket)` keeps an
//!    EWMA of its own accepted drafts and censored trials. When wider batches
//!    compete, their predictions use this measured hazard rather than the
//!    native graph's shared lane history, which may itself be collapsed.
//!
//! On each speculative step, the coordinator elects the candidate `P` maximizing
//! `(predicted_fleet_emit(P) * cal_ratio) / median_wall_us`, with a 2%
//! hysteresis margin favoring the widest incumbent `max_P` on near-ties and
//! periodic stalest-non-winner refreshes so neither warm-up jitter nor context
//! growth can permanently lock out a faster rung.
//!
//! At 5–8 live lanes/rank, a widest-native-`P` incumbent also competes with
//! wider same-width batches (up to the two nearest wider batches below `B8`, or
//! the single nearest wider batch from `B8` upward so `B8` competes with `B12`
//! without pulling 2×-padded `B16` into C32 elections) using each wider batch's
//! widest `P` and the smallest `P` covering every owner's demand. A batch-up
//! launch pads its unused rows, but only real lanes contribute predicted or
//! measured committed IDs. Thus a measured B12 can replace an unhealthy B6/B8
//! without a name blacklist, and a healthy native rung wins again as soon as
//! its committed-token rate recovers.

use std::collections::BTreeMap;

use crate::rank_group::DpEpRankStepReport;

mod hazards;
use self::hazards::RankLaneSummary;
pub(crate) use self::hazards::{DpEpLaneHazard, DpEpLaneHazards};
pub(crate) mod hybrid;
mod waterfill;
use self::waterfill::{
    accumulate_hetero_waterfill, predict_hetero_waterfill_single, HeteroScratch, UniformCurve,
};

/// Inline per-rank speculative lane storage covering `C_rank = 32`
/// (`package-dpx3`), `C_rank = 64` (C256), `C_rank = 128` (C512),
/// `C_rank = 256` (C1024), and `C_rank = 512` (C2048) without heap
/// allocation or `BTreeMap` fallback.
pub(crate) const MAX_INLINE_SPEC_LANES: usize = 512;
/// Rolling steady wall-time window per `(batch, packed, load_bucket)` rung.
/// Five samples still reject up to two outlier spikes (40% breakdown) while
/// tracking context-length growth and regime shifts in three refreshes.
const WALL_RING_CAPACITY: usize = 5;
/// Steady rounds required per candidate rung before trusting its median wall.
pub(crate) const MIN_STEADY_SAMPLES: u64 = 4;
/// Hard attempt cap so a path with repeated lazy builds cannot loop in
/// exploration indefinitely.
const MAX_EXPLORE_ATTEMPTS: u64 = 8;
/// Steady exploitation steps between periodic refreshes of the stalest
/// non-winning candidate rung.
const REFRESH_INTERVAL_STEPS: u64 = 48;
/// Hysteresis multiplier favoring the widest incumbent `max_P` on near-ties.
const INCUMBENT_HYSTERESIS: f64 = 1.02;
/// One full eight-row lane is enough demand to compare packed budgets.
/// Short remaining tails below this floor keep the demand-selected incumbent.
const MIN_ADAPTIVE_FLEET_TOKENS: usize = 8;
/// Effective trial window cap for the world population draft hazard.
const POP_TRIALS_CAP: f64 = 600.0;
/// Per-round decay for one lane's local censored-MLE hazard accumulator.
const LANE_HAZARD_DECAY: f32 = 0.80;
/// Pseudo-trial prior weight shrinking a lane's hazard toward the live world
/// population hazard.
const LANE_PRIOR_WEIGHT: f64 = 4.0;
/// EWMA decay for per-rung `actual / predicted` yield calibration (half-life
/// ~4.3 rung observations, matching `MIN_STEADY_SAMPLES`).
const CAL_DECAY: f64 = 0.85;
/// Pseudo-token prior shrinking `cal_ratio` toward `1.0`.
const CAL_PRIOR_WEIGHT: f64 = 30.0;
const CAL_RATIO_MIN: f64 = 0.30;
const CAL_RATIO_MAX: f64 = 1.80;
const HAZARD_MIN: f64 = 0.05;
const HAZARD_MAX: f64 = 0.97;
/// Maximum draft depths per lane supported inline on the stack (`W <= 16`,
/// covering `D=5`/`D=7` DSpark waves plus `DSpark[1..5] + SA[6..15]` and
/// deeper High-C `D=8..15` water-filling).
pub(super) const MAX_INLINE_DRAFTS: usize = 15;
/// Three native candidates and up to two packed budgets at each wider batch.
const MAX_ELECTION_CANDIDATES: usize = 3 + 2 * 2;

/// One candidate draft-bearing speculative graph at a rank's covering batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpSpecCandidate {
    pub(crate) graph: String,
    pub(crate) batch: usize,
    pub(crate) width: usize,
    pub(crate) packed: usize,
}

/// Effective full-rank load bucket `ceil(fleet_lanes / batch)` clamped to
/// `1..=world`. Isolates partial/skewed waves (e.g. C8 `b4` at 8 fleet lanes ->
/// bucket 2) from full-occupancy waves (e.g. C16 `b4` at 16 fleet lanes ->
/// bucket 4) without fragmenting near-full steady cohorts (`[16,16,15,14]` ->
/// bucket 4).
pub(crate) fn spec_load_bucket(fleet_lanes: usize, batch: usize, world: usize) -> usize {
    if fleet_lanes == 0 || batch == 0 {
        return 0;
    }
    fleet_lanes.div_ceil(batch).clamp(1, world.max(1))
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotHazard {
    generation: i64,
    succ: f32,
    trials: f32,
}

/// Rank-local censored-MLE draft hazard state for active DP-EP lanes.
#[derive(Clone, Debug, Default)]
pub(crate) struct DpEpRankSpecLanes {
    // DP-EP admission numbers local slots from zero and refill reuses holes.
    // Grow on first observation only, up to MAX_INLINE_SPEC_LANES entries.
    dense: Vec<SlotHazard>,
    sparse: BTreeMap<i64, SlotHazard>,
}

impl DpEpRankSpecLanes {
    /// Look up `(succ, trials)` for `(slot, generation)`, returning `(0.0, 0.0)`
    /// for fresh or re-allocated requests so reused slots never inherit prior
    /// request evidence.
    pub(crate) fn get(&self, slot: i64, generation: i64) -> (f32, f32) {
        let entry = if (slot as u64) < self.dense.len() as u64 {
            Some(&self.dense[slot as usize])
        } else {
            self.sparse.get(&slot)
        };
        entry
            .filter(|e| e.generation == generation)
            .map_or((0.0, 0.0), |e| (e.succ, e.trials))
    }

    /// Update a lane's censored-MLE draft hazard from one committed round.
    ///
    /// Returns `(accepted_clamped, tested_trials)` so the caller can accumulate
    /// rank-wide population trials in the same pass.
    pub(crate) fn observe(
        &mut self,
        slot: i64,
        generation: i64,
        offered: usize,
        accepted: usize,
    ) -> (u32, u32) {
        let acc = accepted.min(offered);
        let trials = offered.min(acc.saturating_add(1));
        if trials == 0 {
            return (0, 0);
        }
        let entry = if (slot as u64) < MAX_INLINE_SPEC_LANES as u64 {
            let index = slot as usize;
            if index >= self.dense.len() {
                self.dense.resize(index + 1, SlotHazard::default());
            }
            &mut self.dense[index]
        } else {
            self.sparse.entry(slot).or_default()
        };
        if entry.generation == generation {
            entry.succ = entry.succ * LANE_HAZARD_DECAY + acc as f32;
            entry.trials = entry.trials * LANE_HAZARD_DECAY + trials as f32;
        } else {
            *entry = SlotHazard {
                generation,
                succ: acc as f32,
                trials: trials as f32,
            };
        }
        (
            u32::try_from(acc).unwrap_or(u32::MAX),
            u32::try_from(trials).unwrap_or(u32::MAX),
        )
    }
}

/// Completed DP-EP speculative step telemetry carried back to the world
/// coordinator on the next lockstep `dp_ep_agree_step` report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpSpecStepObs {
    pub(crate) world_step: u64,
    /// `true` for two-phase split verifier rounds (`packed-verify*`), `false`
    /// for fused speculative rounds (`packed-speculative*`). Keeps split and
    /// fused wall-time medians, calibration ratios, population priors, and
    /// per-rung hazards disjoint when mixed waves share the same
    /// `(batch, packed, load_bucket)`.
    pub(crate) split: bool,
    pub(crate) batch: usize,
    pub(crate) packed: usize,
    /// Actual executed `packed` capacity when split midpoint depth selection
    /// narrowed `packed-verify*` below `packed`; `None` when the elected
    /// `(batch, packed)` executed verbatim. Keeps outer ceiling wall/emission
    /// pricing distinct from narrowed trial censoring and rung survival.
    pub(crate) executed_packed: Option<usize>,
    pub(crate) submitted_lanes: usize,
    pub(crate) emitted_tokens: usize,
    pub(crate) offered_trials: u32,
    pub(crate) accepted_drafts: u32,
    pub(crate) wall_us: u64,
    pub(crate) steady: bool,
}

#[derive(Clone, Debug)]
struct RungStats {
    wall_ring: [u64; WALL_RING_CAPACITY],
    wall_len: usize,
    wall_next: usize,
    wall_median: u64,
    steady_samples: u64,
    total_attempts: u64,
    last_used_step: u64,
    cal_actual: f64,
    cal_pred: f64,
    observed_succ: f64,
    observed_trials: f64,
    /// Exponentially weighted realized `(emitted_tokens / fleet_lanes)` paired
    /// 1-to-1 with `rate_wall_us` on steady complete steps.
    rate_emit_per_lane: f64,
    /// Exponentially weighted steady step wall time (microseconds) paired
    /// 1-to-1 with `rate_emit_per_lane`.
    rate_wall_us: f64,
}

impl Default for RungStats {
    fn default() -> Self {
        Self {
            wall_ring: [0; WALL_RING_CAPACITY],
            wall_len: 0,
            wall_next: 0,
            wall_median: 0,
            steady_samples: 0,
            total_attempts: 0,
            last_used_step: 0,
            cal_actual: 0.0,
            cal_pred: 0.0,
            observed_succ: 0.0,
            observed_trials: 0.0,
            rate_emit_per_lane: 0.0,
            rate_wall_us: 0.0,
        }
    }
}

/// Exact 6-comparison median of five `u64` values, matching
/// `sort_unstable()[2]` for every permutation and tie pattern.
#[inline]
fn median5(mut a: u64, mut b: u64, mut c: u64, mut d: u64, e: u64) -> u64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if c > d {
        std::mem::swap(&mut c, &mut d);
    }
    if a < c {
        a = e;
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
    } else {
        c = e;
        if c > d {
            std::mem::swap(&mut c, &mut d);
        }
    }
    if a < c {
        b.min(c)
    } else {
        a.min(d)
    }
}

impl RungStats {
    fn push_wall(&mut self, wall_us: u64) {
        self.wall_ring[self.wall_next] = wall_us;
        let next = self.wall_next + 1;
        self.wall_next = if next == WALL_RING_CAPACITY { 0 } else { next };
        if self.wall_len < WALL_RING_CAPACITY {
            self.wall_len += 1;
        }
        self.wall_median = if self.wall_len == WALL_RING_CAPACITY {
            let [a, b, c, d, e] = self.wall_ring;
            median5(a, b, c, d, e)
        } else {
            let mut sorted = self.wall_ring;
            sorted[..self.wall_len].sort_unstable();
            sorted[self.wall_len / 2]
        };
        self.steady_samples = self.steady_samples.saturating_add(1);
    }

    fn median_wall_us(&self) -> Option<u64> {
        (self.wall_len != 0).then_some(self.wall_median)
    }

    fn observe_steady_rate(&mut self, fleet_emitted: usize, fleet_lanes: usize, wall_us: u64) {
        if fleet_lanes == 0 || wall_us == 0 {
            return;
        }
        let emit_per_lane = fleet_emitted as f64 / fleet_lanes as f64;
        self.rate_emit_per_lane = self.rate_emit_per_lane * CAL_DECAY + emit_per_lane;
        self.rate_wall_us = self.rate_wall_us * CAL_DECAY + wall_us as f64;
    }

    fn realized_rate_per_lane_us(&self) -> Option<f64> {
        (self.rate_wall_us > 0.0).then_some(self.rate_emit_per_lane / self.rate_wall_us)
    }

    fn observe_hazard(&mut self, accepted: u64, trials: u64) {
        if trials == 0 {
            return;
        }
        self.observed_succ = self.observed_succ * CAL_DECAY + accepted as f64;
        self.observed_trials = self.observed_trials * CAL_DECAY + trials as f64;
    }

    fn observed_hazard(&self) -> Option<f64> {
        (self.observed_trials > 0.0)
            .then(|| (self.observed_succ / self.observed_trials).clamp(HAZARD_MIN, HAZARD_MAX))
    }

    fn cal_ratio(&self) -> f64 {
        ((self.cal_actual + CAL_PRIOR_WEIGHT) / (self.cal_pred + CAL_PRIOR_WEIGHT))
            .clamp(CAL_RATIO_MIN, CAL_RATIO_MAX)
    }

    fn needs_exploration(&self) -> bool {
        self.steady_samples < MIN_STEADY_SAMPLES && self.total_attempts < MAX_EXPLORE_ATTEMPTS
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingPrediction {
    world_step: u64,
    split: bool,
    batch: usize,
    packed: usize,
    load_bucket: usize,
    selective: bool,
    predicted_fleet_emit: f64,
}

trait KeyTag: Copy + Eq {
    fn tag(self) -> u64;
}

type RungKey = (bool, usize, usize, usize);
type RefreshKey = (bool, usize, usize);

impl KeyTag for RungKey {
    #[inline(always)]
    fn tag(self) -> u64 {
        let (split, batch, packed, load_bucket) = self;
        u64::from(split)
            | ((load_bucket as u64 & 0xFF) << 1)
            | ((batch as u64 & 0xFFFF) << 9)
            | ((packed as u64 & 0xFFFF_FFFF) << 25)
    }
}

impl KeyTag for RefreshKey {
    #[inline(always)]
    fn tag(self) -> u64 {
        let (split, batch, load_bucket) = self;
        u64::from(split) | ((load_bucket as u64 & 0xFF) << 1) | ((batch as u64) << 9)
    }
}

/// Cache-local flat map for the small set of DP-EP policy rungs (`<= 30` in
/// production). Scans packed `u64` tags linearly in one L1 cache line and
/// verifies exact key equality, avoiding `BTreeMap` node allocations and
/// pointer chasing on every speculative step.
#[derive(Clone, Debug)]
struct SmallKeyMap<K, V> {
    tags: Vec<u64>,
    keys: Vec<K>,
    vals: Vec<V>,
}

impl<K, V> Default for SmallKeyMap<K, V> {
    fn default() -> Self {
        Self {
            tags: Vec::new(),
            keys: Vec::new(),
            vals: Vec::new(),
        }
    }
}

struct SmallEntry<'a, K, V> {
    map: &'a mut SmallKeyMap<K, V>,
    key: K,
    tag: u64,
    index: Option<usize>,
}

impl<'a, K: KeyTag, V: Default> SmallEntry<'a, K, V> {
    #[inline]
    fn or_default(self) -> &'a mut V {
        if let Some(idx) = self.index {
            return &mut self.map.vals[idx];
        }
        let idx = self.map.vals.len();
        self.map.tags.push(self.tag);
        self.map.keys.push(self.key);
        self.map.vals.push(V::default());
        &mut self.map.vals[idx]
    }
}

impl<'a, K: KeyTag, V> SmallEntry<'a, K, V> {
    #[inline]
    fn or_insert(self, default: V) -> &'a mut V {
        if let Some(idx) = self.index {
            return &mut self.map.vals[idx];
        }
        let idx = self.map.vals.len();
        self.map.tags.push(self.tag);
        self.map.keys.push(self.key);
        self.map.vals.push(default);
        &mut self.map.vals[idx]
    }
}

impl<K: KeyTag, V> SmallKeyMap<K, V> {
    #[inline]
    fn index_of_tagged(&self, target: u64, key: &K) -> Option<usize> {
        for (i, &t) in self.tags.iter().enumerate() {
            if t == target && self.keys[i] == *key {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn index_of(&self, key: &K) -> Option<usize> {
        self.index_of_tagged(key.tag(), key)
    }

    #[cfg(test)]
    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        self.index_of(key).map(|i| &self.vals[i])
    }

    #[cfg(test)]
    #[inline]
    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.index_of(key).map(|i| &mut self.vals[i])
    }

    #[inline]
    fn value_at(&self, index: usize) -> &V {
        &self.vals[index]
    }

    #[inline]
    fn value_mut(&mut self, index: usize) -> &mut V {
        &mut self.vals[index]
    }

    #[inline]
    fn entry(&mut self, key: K) -> SmallEntry<'_, K, V> {
        let tag = key.tag();
        let index = self.index_of_tagged(tag, &key);
        SmallEntry {
            map: self,
            key,
            tag,
            index,
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.vals.len()
    }
}

/// World-shared adaptive speculative packed-budget controller for DP4-EP4.
#[derive(Debug)]
pub(crate) struct DpEpSpecPolicy {
    /// Disjoint uncensored population survival priors indexed by
    /// `usize::from(split)` (`0` = fused, `1` = split).
    pop_succ: [f64; 2],
    pop_trials: [f64; 2],
    rungs: SmallKeyMap<RungKey, RungStats>,
    steps_since_refresh: SmallKeyMap<RefreshKey, u64>,
    /// Disjoint pending calibration predictions indexed by `usize::from(split)`
    /// (`0` = fused, `1` = split) so observations in one mode never clear or
    /// overwrite an open prediction from the opposite mode.
    pending: [Option<PendingPrediction>; 2],
    /// Lazily boxed reusable scratch buffers for heterogeneous per-lane
    /// survival selection, keeping uniform `DpEpSpecPolicy` compact while
    /// avoiding per-call stack zeroing and heap allocations on heterogeneous
    /// waves.
    hetero_scratch: Option<Box<HeteroScratch>>,
}

impl Default for DpEpSpecPolicy {
    fn default() -> Self {
        Self {
            pop_succ: [8.0; 2],
            pop_trials: [10.0; 2],
            rungs: SmallKeyMap::default(),
            steps_since_refresh: SmallKeyMap::default(),
            pending: [None; 2],
            hetero_scratch: None,
        }
    }
}

impl DpEpSpecPolicy {
    #[cfg(test)]
    pub(crate) fn pop_hazard(&self) -> f64 {
        self.pop_hazard_for(false)
    }

    pub(crate) fn pop_hazard_for(&self, split: bool) -> f64 {
        let idx = usize::from(split);
        if self.pop_trials[idx] > 1e-6 {
            (self.pop_succ[idx] / self.pop_trials[idx]).clamp(HAZARD_MIN, HAZARD_MAX)
        } else {
            0.80
        }
    }

    /// Aggregate per-rank observations from the most recently completed
    /// lockstep speculative step across all `W` ranks.
    pub(crate) fn ingest_observations(&mut self, reports: &[DpEpRankStepReport]) {
        let mut target_step_opt: Option<u64> = None;
        let mut split = false;
        let mut split_consistent = true;
        let mut batch = 0usize;
        let mut packed = 0usize;
        let mut executed_packed: Option<usize> = None;
        let mut consistent = true;
        let mut fleet_lanes = 0usize;
        let mut max_wall_us = 0u64;
        let mut all_steady = true;
        let mut fleet_emitted = 0usize;
        let mut fleet_trials = 0u64;
        let mut fleet_accepted = 0u64;
        let mut count = 0usize;

        for report in reports {
            let Some(obs) = report.last_spec_obs.as_ref() else {
                continue;
            };
            match target_step_opt {
                None => {
                    target_step_opt = Some(obs.world_step);
                    count = 1;
                    split = obs.split;
                    split_consistent = true;
                    batch = obs.batch;
                    packed = obs.packed;
                    executed_packed = obs.executed_packed;
                    consistent = true;
                    fleet_lanes = obs.submitted_lanes;
                    max_wall_us = obs.wall_us;
                    all_steady = obs.steady;
                    fleet_emitted = obs.emitted_tokens;
                    fleet_trials = u64::from(obs.offered_trials);
                    fleet_accepted = u64::from(obs.accepted_drafts);
                }
                Some(ts) if obs.world_step > ts => {
                    target_step_opt = Some(obs.world_step);
                    count = 1;
                    split = obs.split;
                    split_consistent = true;
                    batch = obs.batch;
                    packed = obs.packed;
                    executed_packed = obs.executed_packed;
                    consistent = true;
                    fleet_lanes = obs.submitted_lanes;
                    max_wall_us = obs.wall_us;
                    all_steady = obs.steady;
                    fleet_emitted = obs.emitted_tokens;
                    fleet_trials = u64::from(obs.offered_trials);
                    fleet_accepted = u64::from(obs.accepted_drafts);
                }
                Some(ts) if obs.world_step == ts => {
                    count += 1;
                    if split != obs.split {
                        consistent = false;
                        split_consistent = false;
                    }
                    if batch != obs.batch {
                        consistent = false;
                    }
                    if packed != obs.packed {
                        consistent = false;
                    }
                    if executed_packed != obs.executed_packed {
                        consistent = false;
                    }
                    fleet_lanes = fleet_lanes.saturating_add(obs.submitted_lanes);
                    max_wall_us = max_wall_us.max(obs.wall_us);
                    all_steady &= obs.steady;
                    fleet_emitted = fleet_emitted.saturating_add(obs.emitted_tokens);
                    fleet_trials = fleet_trials.saturating_add(u64::from(obs.offered_trials));
                    fleet_accepted = fleet_accepted.saturating_add(u64::from(obs.accepted_drafts));
                }
                Some(_) => {}
            }
        }
        let Some(target_step) = target_step_opt else {
            return;
        };
        let narrowed_packed = executed_packed.filter(|&p| p > 0 && p < packed);
        let midpoint_narrowed = narrowed_packed.is_some();
        let load_bucket = spec_load_bucket(fleet_lanes, batch, reports.len());
        let complete_fleet = consistent && count == reports.len();
        if count == 0 || !consistent || batch == 0 || packed == 0 || load_bucket == 0 {
            if split_consistent {
                let slot = &mut self.pending[usize::from(split)];
                if slot.is_some_and(|p| p.world_step <= target_step) {
                    *slot = None;
                }
            } else {
                for slot in &mut self.pending {
                    if slot.is_some_and(|p| p.world_step <= target_step) {
                        *slot = None;
                    }
                }
            }
            return;
        }

        // Skip population-hazard updates on steps whose tighter packed budget
        // lets `device_prefix` selectively grant drafts or whose split midpoint
        // narrowed verification below the elected ceiling (censored at the
        // narrowed depth and conditioned on low midpoint confidence). A
        // full-budget batch-up rung running its ceiling verbatim is uncensored
        // even though it is not the native incumbent; excluding it would freeze
        // `pop_h` at the broken native rung's acceptance level.
        let mode_idx = usize::from(split);
        let is_selective_adaptive = self.pending[mode_idx].is_some_and(|p| {
            p.world_step == target_step
                && p.split == split
                && p.batch == batch
                && p.packed == packed
                && p.selective
        });
        if complete_fleet && fleet_trials > 0 && !is_selective_adaptive && !midpoint_narrowed {
            self.pop_succ[mode_idx] += fleet_accepted as f64;
            self.pop_trials[mode_idx] += fleet_trials as f64;
            if self.pop_trials[mode_idx] > POP_TRIALS_CAP {
                let scale = POP_TRIALS_CAP / self.pop_trials[mode_idx];
                self.pop_succ[mode_idx] *= scale;
                self.pop_trials[mode_idx] = POP_TRIALS_CAP;
            }
        }

        let key = (split, batch, packed, load_bucket);
        let stats = self.rungs.entry(key).or_default();
        if complete_fleet {
            stats.total_attempts = stats.total_attempts.saturating_add(1);
            // Attribute trial survival to the actual executed rung: do not
            // record a midpoint-narrowed P2's acceptance as uncensored P8
            // survival on the outer ceiling.
            if !midpoint_narrowed {
                stats.observe_hazard(fleet_accepted, fleet_trials);
            }
            if all_steady && max_wall_us > 0 {
                stats.push_wall(max_wall_us);
                stats.observe_steady_rate(fleet_emitted, fleet_lanes, max_wall_us);
            }
        }
        if let Some(pending) = self.pending[mode_idx] {
            if pending.world_step <= target_step {
                if complete_fleet
                    && pending.world_step == target_step
                    && pending.split == split
                    && pending.batch == batch
                    && pending.packed == packed
                    && pending.load_bucket == load_bucket
                    && (fleet_emitted > 0 || (split && all_steady && max_wall_us > 0))
                    && pending.predicted_fleet_emit > 0.0
                {
                    stats.cal_actual = stats.cal_actual * CAL_DECAY + fleet_emitted as f64;
                    stats.cal_pred = stats.cal_pred * CAL_DECAY + pending.predicted_fleet_emit;
                }
                self.pending[mode_idx] = None;
            }
        }
        if complete_fleet && fleet_trials > 0 {
            if let Some(exec_packed) = narrowed_packed {
                self.rungs
                    .entry((split, batch, exec_packed, load_bucket))
                    .or_default()
                    .observe_hazard(fleet_accepted, fleet_trials);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn steady_samples(&self, batch: usize, packed: usize, load_bucket: usize) -> u64 {
        self.rungs
            .get(&(false, batch, packed, load_bucket))
            .map_or(0, |s| s.steady_samples)
    }

    #[cfg(test)]
    pub(crate) fn split_steady_samples(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> u64 {
        self.rungs
            .get(&(true, batch, packed, load_bucket))
            .map_or(0, |s| s.steady_samples)
    }

    #[cfg(test)]
    pub(crate) fn split_median_wall_us(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<u64> {
        self.rungs
            .get(&(true, batch, packed, load_bucket))
            .and_then(RungStats::median_wall_us)
    }

    #[cfg(test)]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }

    #[cfg(test)]
    pub(crate) fn has_pending_for(&self, split: bool) -> bool {
        self.pending[usize::from(split)].is_some()
    }

    #[cfg(test)]
    pub(crate) fn split_cal_ratio(&self, batch: usize, packed: usize, load_bucket: usize) -> f64 {
        self.rungs
            .get(&(true, batch, packed, load_bucket))
            .map_or(1.0, RungStats::cal_ratio)
    }

    #[cfg(test)]
    pub(crate) fn split_realized_rate_per_lane_us(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<f64> {
        self.rungs
            .get(&(true, batch, packed, load_bucket))
            .and_then(RungStats::realized_rate_per_lane_us)
    }

    #[cfg(test)]
    pub(crate) fn split_observed_hazard(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<f64> {
        self.rungs
            .get(&(true, batch, packed, load_bucket))
            .and_then(RungStats::observed_hazard)
    }

    #[cfg(test)]
    pub(crate) fn rung_count(&self) -> usize {
        self.rungs.len()
    }

    #[cfg(test)]
    pub(crate) fn refresh_counter_count(&self) -> usize {
        self.steps_since_refresh.len()
    }

    #[cfg(test)]
    pub(crate) fn median_wall_us(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<u64> {
        self.rungs
            .get(&(false, batch, packed, load_bucket))
            .and_then(RungStats::median_wall_us)
    }

    #[cfg(test)]
    pub(crate) fn cal_ratio(&self, batch: usize, packed: usize, load_bucket: usize) -> Option<f64> {
        self.rungs
            .get(&(false, batch, packed, load_bucket))
            .map(RungStats::cal_ratio)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EmitPrediction {
    expected: f64,
    capacity: usize,
}

#[inline(always)]
fn shrunk_lane_hazard(succ: f32, trials: f32, prior_num: f64) -> f64 {
    ((f64::from(succ) + prior_num) / (f64::from(trials) + LANE_PRIOR_WEIGHT))
        .clamp(HAZARD_MIN, HAZARD_MAX)
}

/// Exact O(MAX_INLINE_DRAFTS) water-filling for a rank where every active lane
/// shares the same geometric survival hazard `h` (`width <= 8`, `packed >= width`).
#[inline]
fn predict_rank_emit_uniform(
    lanes: usize,
    cap_hist: &[u16; MAX_INLINE_DRAFTS + 1],
    total_possible: usize,
    extra: usize,
    h: f64,
) -> EmitPrediction {
    UniformCurve::new(h).predict_rank(lanes, cap_hist, total_possible, extra)
}

/// Write `h^1..=h^7` as inverted IEEE-754 `u64` bits into `dst` using a
/// shallow multiplication tree (3 sequential multiplies instead of 6) and
/// return their sum when `WANT_SUM` is true.
#[inline(always)]
fn write_drafts7_inv_bits<const WANT_SUM: bool>(h: f64, dst: &mut [u64]) -> f64 {
    let h2 = h * h;
    let p3 = h2 * h;
    let h4 = h2 * h2;
    let p5 = h4 * h;
    let p6 = h4 * h2;
    let p7 = h4 * p3;
    dst.copy_from_slice(&[
        !h.to_bits(),
        !h2.to_bits(),
        !p3.to_bits(),
        !h4.to_bits(),
        !p5.to_bits(),
        !p6.to_bits(),
        !p7.to_bits(),
    ]);
    if WANT_SUM {
        (h + h2) + (p3 + h4) + (p5 + p6) + p7
    } else {
        0.0
    }
}

/// Predict expected committed tokens on one DP rank for a single candidate
/// `(packed, graph_width, observed_hazard)`, using the rank's precomputed
/// summary for the common `packed >= graph_width <= 8` uniform case and
/// reusing `scratch` (`!pow.to_bits()`) without stack zeroing or allocation.
#[allow(clippy::too_many_arguments)]
fn predict_rank_emit_with_scratch(
    hazards: &DpEpLaneHazards,
    summary: Option<&RankLaneSummary>,
    summary_width: usize,
    packed: usize,
    pop_h: f64,
    graph_width: usize,
    observed_hazard: Option<f64>,
    split: bool,
    scratch: &mut HeteroScratch,
) -> EmitPrediction {
    let summary_matches =
        summary.is_some() && graph_width == summary_width && packed >= graph_width;
    let hazard_slice = hazards.as_slice();
    if let Some(h) = observed_hazard {
        if !summary_matches
            && graph_width > 1
            && graph_width.min(packed) <= MAX_INLINE_DRAFTS + 1
            && hazard_slice.len() <= u16::MAX as usize
        {
            let cap_limit = graph_width.min(packed);
            let mut lanes = 0usize;
            let mut total_possible = 0usize;
            let mut cap_hist = [0u16; MAX_INLINE_DRAFTS + 1];
            for lane in hazard_slice {
                let ceiling = lane.ceiling_for(split);
                if ceiling == 0 {
                    continue;
                }
                lanes += 1;
                let cap = ceiling.min(cap_limit).saturating_sub(1);
                total_possible += cap;
                cap_hist[cap] += 1;
            }
            let extra = packed.saturating_sub(lanes);
            return predict_rank_emit_uniform(lanes, &cap_hist, total_possible, extra, h);
        }
    }
    let lanes = match summary {
        Some(s) => s.lanes as usize,
        None => hazards.len_for(split),
    };
    if lanes == 0 || packed <= lanes || graph_width <= 1 {
        return EmitPrediction {
            expected: lanes as f64,
            capacity: lanes,
        };
    }
    let extra = packed.saturating_sub(lanes);
    let prior_num = LANE_PRIOR_WEIGHT * pop_h;

    if summary_matches {
        let s = summary.expect("summary_matches checked");
        if s.has_hist {
            let total_possible = s.total_possible as usize;
            if total_possible == 0 {
                return EmitPrediction {
                    expected: lanes as f64,
                    capacity: lanes,
                };
            }
            if let Some(h) = observed_hazard {
                return predict_rank_emit_uniform(lanes, &s.cap_hist, total_possible, extra, h);
            }
            if s.has_uniform_stats {
                let h = shrunk_lane_hazard(s.uniform_succ, s.uniform_trials, prior_num);
                return predict_rank_emit_uniform(lanes, &s.cap_hist, total_possible, extra, h);
            }
        }
    }

    let total_possible = if summary_matches {
        summary.expect("summary_matches checked").total_possible as usize
    } else {
        let cap_limit = graph_width.min(packed);
        let mut total = 0usize;
        for lane in hazard_slice {
            let ceiling = lane.ceiling_for(split);
            if ceiling == 0 {
                continue;
            }
            total = total.saturating_add(ceiling.min(cap_limit).saturating_sub(1));
        }
        total
    };
    if total_possible == 0 {
        return EmitPrediction {
            expected: lanes as f64,
            capacity: lanes,
        };
    }

    let cap_limit = graph_width.min(packed);
    if extra >= total_possible {
        let mut expected = lanes as f64;
        for lane in hazard_slice {
            let ceiling = lane.ceiling_for(split);
            if ceiling == 0 {
                continue;
            }
            let drafts = ceiling.min(cap_limit).saturating_sub(1);
            if drafts == 0 {
                continue;
            }
            let h = observed_hazard.unwrap_or_else(|| {
                let (succ, trials) = lane.stats_for(split);
                shrunk_lane_hazard(succ, trials, prior_num)
            });
            let mut pow = h;
            for _ in 0..drafts {
                expected += pow;
                pow *= h;
            }
        }
        return EmitPrediction {
            expected,
            capacity: lanes + total_possible,
        };
    }

    if observed_hazard.is_none()
        && total_possible <= u16::MAX as usize
        && cap_limit <= u8::MAX as usize + 1
    {
        let uniform_depth = if summary_matches
            && matches!(cap_limit, 6 | 8 | 11 | 12 | 16)
            && summary.is_some_and(|s| s.has_hist && s.cap_hist[cap_limit - 1] as usize == lanes)
        {
            cap_limit - 1
        } else {
            0
        };
        return predict_hetero_waterfill_single(
            hazards,
            lanes,
            total_possible,
            cap_limit,
            uniform_depth,
            packed,
            extra,
            prior_num,
            split,
            scratch,
        );
    }

    if scratch.slots.len() < total_possible {
        scratch.slots.resize(total_possible, 0);
    }
    let buf = &mut scratch.slots[..total_possible];
    let mut pos = 0usize;
    let mut fill = |slice: &[DpEpLaneHazard]| {
        for lane in slice {
            let ceiling = lane.ceiling_for(split);
            if ceiling == 0 {
                continue;
            }
            let drafts = ceiling.min(cap_limit).saturating_sub(1);
            if drafts == 0 {
                continue;
            }
            let h = observed_hazard.unwrap_or_else(|| {
                let (succ, trials) = lane.stats_for(split);
                shrunk_lane_hazard(succ, trials, prior_num)
            });
            if drafts == 7 {
                write_drafts7_inv_bits::<false>(h, &mut buf[pos..pos + 7]);
            } else {
                let mut pow = h;
                for dst in &mut buf[pos..pos + drafts] {
                    // `pow` is strictly in `(0.0, 1.0)` (positive finite IEEE-754
                    // `f64`), so ascending `!pow.to_bits()` order matches
                    // descending `f64::total_cmp` order bit-for-bit.
                    *dst = !pow.to_bits();
                    pow *= h;
                }
            }
            pos += drafts;
        }
    };
    fill(hazard_slice);
    let active = &mut buf[..pos];
    active.select_nth_unstable(extra - 1);
    let mut gain = 0.0f64;
    for &inv_bits in &active[..extra] {
        gain += f64::from_bits(!inv_bits);
    }
    EmitPrediction {
        expected: lanes as f64 + gain,
        capacity: packed,
    }
}

/// Evaluate all scored candidates sharing the per-lane hazard curve on one
/// heterogeneous rank in a single pass: computes each lane's hazard once,
/// populates `scratch` once with `!pow.to_bits()`, runs nested
/// `u64::select_nth_unstable` in descending budget order, and accumulates every
/// candidate's sum in one ascending sweep.
#[allow(clippy::too_many_arguments)]
fn accumulate_rank_hetero_multi(
    hazards: &DpEpLaneHazards,
    summary: &RankLaneSummary,
    win_width: usize,
    pop_h: f64,
    split: bool,
    cands: &[SpecCandidateRef<'_>],
    cand_indices: &[usize],
    fleet_out: &mut [EmitPrediction; MAX_ELECTION_CANDIDATES],
    scratch: &mut HeteroScratch,
) {
    let lanes = summary.lanes as usize;
    let total_possible = summary.total_possible as usize;
    if lanes == 0 || win_width <= 1 || total_possible == 0 {
        for &ci in cand_indices {
            fleet_out[ci].expected += lanes as f64;
            fleet_out[ci].capacity += lanes;
        }
        return;
    }

    let mut need_full = false;
    let mut full_indices = [0usize; MAX_ELECTION_CANDIDATES];
    let mut full_len = 0usize;
    let mut constrained = [(0usize, 0usize); MAX_ELECTION_CANDIDATES];
    let mut constrained_len = 0usize;

    for &ci in cand_indices {
        let packed = cands[ci].packed;
        if packed <= lanes {
            fleet_out[ci].expected += lanes as f64;
            fleet_out[ci].capacity += lanes;
        } else {
            let extra = packed - lanes;
            if extra >= total_possible {
                need_full = true;
                full_indices[full_len] = ci;
                full_len += 1;
            } else {
                constrained[constrained_len] = (ci, extra);
                constrained_len += 1;
            }
        }
    }

    let prior_num = LANE_PRIOR_WEIGHT * pop_h;
    let hazard_slice = hazards.as_slice();
    if constrained_len == 0 {
        if need_full {
            let mut full_gain = 0.0f64;
            for lane in hazard_slice {
                let ceiling = lane.ceiling_for(split);
                if ceiling == 0 {
                    continue;
                }
                let drafts = ceiling.min(win_width).saturating_sub(1);
                if drafts == 0 {
                    continue;
                }
                let (succ, trials) = lane.stats_for(split);
                let h = shrunk_lane_hazard(succ, trials, prior_num);
                let mut pow = h;
                for _ in 0..drafts {
                    full_gain += pow;
                    pow *= h;
                }
            }
            let expected = lanes as f64 + full_gain;
            let capacity = lanes + total_possible;
            for &ci in &full_indices[..full_len] {
                fleet_out[ci].expected += expected;
                fleet_out[ci].capacity += capacity;
            }
        }
        return;
    }

    if total_possible <= u16::MAX as usize && win_width <= u8::MAX as usize + 1 {
        // Insertion-sort `constrained[..constrained_len]` by ascending `extra`
        // for incremental frontier / single-pass radix accumulation.
        for i in 1..constrained_len {
            let mut j = i;
            while j > 0 && constrained[j - 1].1 > constrained[j].1 {
                constrained.swap(j - 1, j);
                j -= 1;
            }
        }
        let uniform_depth = if matches!(win_width, 6 | 8 | 11 | 12 | 16)
            && summary.has_hist
            && summary.cap_hist[win_width - 1] as usize == lanes
        {
            win_width - 1
        } else {
            0
        };
        accumulate_hetero_waterfill(
            hazards,
            lanes,
            total_possible,
            win_width,
            uniform_depth,
            prior_num,
            split,
            if need_full {
                &full_indices[..full_len]
            } else {
                &[]
            },
            &constrained[..constrained_len],
            fleet_out,
            scratch,
        );
        return;
    }

    // Insertion-sort `constrained[..constrained_len]` by descending `extra`.
    for i in 1..constrained_len {
        let mut j = i;
        while j > 0 && constrained[j - 1].1 < constrained[j].1 {
            constrained.swap(j - 1, j);
            j -= 1;
        }
    }

    if scratch.slots.len() < total_possible {
        scratch.slots.resize(total_possible, 0);
    }
    let buf = &mut scratch.slots[..total_possible];
    let mut pos = 0usize;
    let mut full_gain = 0.0f64;
    if need_full {
        let mut fill = |slice: &[DpEpLaneHazard]| {
            for lane in slice {
                let ceiling = lane.ceiling_for(split);
                if ceiling == 0 {
                    continue;
                }
                let drafts = ceiling.min(win_width).saturating_sub(1);
                if drafts == 0 {
                    continue;
                }
                let (succ, trials) = lane.stats_for(split);
                let h = shrunk_lane_hazard(succ, trials, prior_num);
                if drafts == 7 {
                    full_gain += write_drafts7_inv_bits::<true>(h, &mut buf[pos..pos + 7]);
                } else {
                    let mut pow = h;
                    for dst in &mut buf[pos..pos + drafts] {
                        full_gain += pow;
                        *dst = !pow.to_bits();
                        pow *= h;
                    }
                }
                pos += drafts;
            }
        };
        fill(hazard_slice);
        let expected = lanes as f64 + full_gain;
        let capacity = lanes + total_possible;
        for &ci in &full_indices[..full_len] {
            fleet_out[ci].expected += expected;
            fleet_out[ci].capacity += capacity;
        }
    } else {
        let mut fill = |slice: &[DpEpLaneHazard]| {
            for lane in slice {
                let ceiling = lane.ceiling_for(split);
                if ceiling == 0 {
                    continue;
                }
                let drafts = ceiling.min(win_width).saturating_sub(1);
                if drafts == 0 {
                    continue;
                }
                let (succ, trials) = lane.stats_for(split);
                let h = shrunk_lane_hazard(succ, trials, prior_num);
                if drafts == 7 {
                    write_drafts7_inv_bits::<false>(h, &mut buf[pos..pos + 7]);
                } else {
                    let mut pow = h;
                    for dst in &mut buf[pos..pos + drafts] {
                        *dst = !pow.to_bits();
                        pow *= h;
                    }
                }
                pos += drafts;
            }
        };
        fill(hazard_slice);
    }

    // Nested partitioning: each smaller budget partitions only the already
    // selected prefix of the next larger budget.
    let active = &mut buf[..pos];
    let mut end = pos;
    for &(_, extra) in &constrained[..constrained_len] {
        if extra < end {
            active[..end].select_nth_unstable(extra - 1);
            end = extra;
        }
    }

    // Single ascending accumulation pass across nested prefixes.
    let mut gain = 0.0f64;
    let mut cursor = 0usize;
    for &(ci, extra) in constrained[..constrained_len].iter().rev() {
        for &inv_bits in &active[cursor..extra] {
            gain += f64::from_bits(!inv_bits);
        }
        cursor = extra;
        fleet_out[ci].expected += lanes as f64 + gain;
        fleet_out[ci].capacity += lanes + extra;
    }
}

/// Elected lockstep DP-EP speculative graph and geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ElectedDpEpSpec<'a> {
    pub(crate) graph: &'a str,
    pub(crate) packed: usize,
    pub(crate) width: usize,
}

/// Whether `packed` is eligible for adaptive exploration alongside
/// `incumbent_packed` for `max_spec_lanes` and `fleet_tokens`.
///
/// Requires at least `2` verification rows per active lane (`>= 1` average
/// draft per lane) and at least `ceil(incumbent_packed / 3)` so degenerate
/// width-1 (`B + 1`) rungs stay pruned while non-degenerate rungs on both
/// `P <= 128` (`12x8-t35`, `16x8-t47`, `24x8-t57`, `32x8-t65`) and
/// `P <= 256` (`12x8-t35`, `16x8-t47`, `24x8-t69`, `32x8-t92`, `64x8-t129`)
/// remain eligible.
pub(crate) fn is_adaptive_candidate_packed(
    packed: usize,
    incumbent_packed: usize,
    max_spec_lanes: usize,
    fleet_tokens: usize,
) -> bool {
    if packed == incumbent_packed {
        return true;
    }
    if packed > incumbent_packed || fleet_tokens < MIN_ADAPTIVE_FLEET_TOKENS {
        return false;
    }
    let min_packed = max_spec_lanes
        .saturating_mul(2)
        .max(incumbent_packed.div_ceil(3));
    packed >= min_packed
}

/// Elect the lockstep speculative graph across all `W` DP-EP ranks.
///
/// Preserves exact existing semantics for:
/// - pending-only (`width == 1`) worlds,
/// - overflow waves exceeding the catalog's widest batch,
/// - non-adaptive (`--deterministic` or non-packed catalog) boots,
/// - demand-tightened low-ceiling waves (e.g. near `max_tokens`), and
/// - unit tests without an attached [`DpEpSpecPolicy`].
///
/// When adaptive selection is active and the covering batch declares eligible
/// intermediate packed rungs (e.g. `16x8-tokens{47,78,128}` on `package-dpx3`
/// and `package-dp4ep4-c64`), explores unmeasured rungs and selects the rung
/// maximizing calibrated predicted fleet tokens per microsecond. At 5–8 live
/// lanes/rank, a widest-native-`P` incumbent also prices the bounded batch-up
/// candidates described in the module documentation.
#[cfg(test)]
pub(crate) fn elect_dp_ep_spec<'a>(
    reports: &'a [DpEpRankStepReport],
    max_spec_lanes: usize,
    pending_world: bool,
    world_step: u64,
) -> Option<ElectedDpEpSpec<'a>> {
    elect_dp_ep_spec_with_policy(reports, max_spec_lanes, pending_world, world_step, None)
}

pub(crate) fn elect_dp_ep_spec_with_policy<'a>(
    reports: &'a [DpEpRankStepReport],
    max_spec_lanes: usize,
    pending_world: bool,
    world_step: u64,
    policy: Option<&mut DpEpSpecPolicy>,
) -> Option<ElectedDpEpSpec<'a>> {
    // 1. Pending-only world fast path (width-1 graph covers all active ranks).
    if pending_world {
        let pending_winner = reports
            .iter()
            .filter(|r| r.spec_lanes > 0 && r.pending_only_batch >= max_spec_lanes)
            .filter_map(|r| {
                r.spec_width_one_graph.as_deref().map(|g| {
                    (
                        std::cmp::Reverse(r.pending_only_batch),
                        r.pending_only_batch,
                        g,
                    )
                })
            })
            .max();
        if let Some((_, batch, graph)) = pending_winner {
            return Some(ElectedDpEpSpec {
                graph,
                packed: batch,
                width: 1,
            });
        }
    }

    // 2. Determine the baseline incumbent winner across covering reports (or
    //    overflow fallback when `max_spec_lanes` exceeds the catalog's widest
    //    batch), preserving exact non-adaptive order.
    let baseline_covering = reports
        .iter()
        .filter(|r| r.spec_lanes > 0 && r.spec_batch >= max_spec_lanes)
        .filter_map(|r| {
            r.spec_graph.as_deref().map(|g| {
                let has_drafts = r.spec_width > 1;
                (
                    has_drafts,
                    std::cmp::Reverse(r.spec_batch),
                    r.spec_packed,
                    r.spec_width,
                    g,
                    r,
                )
            })
        })
        .max_by(|a, b| (a.0, a.1, a.2, a.3, a.4).cmp(&(b.0, b.1, b.2, b.3, b.4)));

    let Some((
        has_drafts,
        std::cmp::Reverse(win_batch),
        win_packed,
        win_width,
        win_graph,
        win_report,
    )) = baseline_covering
    else {
        // Overflow fallback: active lanes exceed the catalog's widest batch.
        let overflow = reports
            .iter()
            .filter(|r| r.spec_lanes > 0)
            .filter_map(|r| {
                r.spec_graph.as_deref().map(|g| {
                    let has_drafts = r.spec_width > 1;
                    (r.spec_batch, has_drafts, r.spec_packed, r.spec_width, g)
                })
            })
            .max()?;
        return Some(ElectedDpEpSpec {
            graph: overflow.4,
            packed: overflow.2,
            width: overflow.3,
        });
    };

    let incumbent = ElectedDpEpSpec {
        graph: win_graph,
        packed: win_packed,
        width: win_width,
    };

    if !has_drafts {
        return Some(incumbent);
    }

    let Some(report_cands) = win_report.spec_candidates.as_deref() else {
        return Some(incumbent);
    };
    let inc_ref = SpecCandidateRef {
        graph: win_graph,
        batch: win_batch,
        width: win_width,
        packed: win_packed,
        allow_tighter: true,
        source_idx: u16::MAX,
    };
    let policy_ref = match policy {
        Some(p) => PolicyRef::Borrowed(p),
        None => match reports.iter().find_map(|r| r.spec_policy.as_ref()) {
            Some(lock) => PolicyRef::Lock(lock),
            None => return Some(incumbent),
        },
    };
    let winner = elect_priced_candidate(
        report_cands.iter().map(|c| SpecCandidateRef {
            graph: c.graph.as_str(),
            batch: c.batch,
            width: c.width,
            packed: c.packed,
            allow_tighter: true,
            source_idx: u16::MAX,
        }),
        inc_ref,
        reports,
        max_spec_lanes,
        world_step,
        false,
        policy_ref,
    );
    Some(ElectedDpEpSpec {
        graph: winner.graph,
        packed: winner.packed,
        width: winner.width,
    })
}

/// Apply the shared world-measured adaptive packed-budget and bounded
/// cross-batch (`B6/B8 -> B12`) policy to a grammar-constrained DP-EP split
/// verifier ladder (`packed-verify*`).
///
/// Preserves exact fail-closed / baseline selection for overflow waves,
/// non-draft verifiers, `--deterministic` / non-adaptive ranks, tight
/// `max_packed` caps, and unit tests without an attached [`DpEpSpecPolicy`].
/// Every returned verifier is guaranteed to belong to `ladder` and obey
/// `packed <= max_packed`.
#[cfg(test)]
pub(crate) fn elect_dp_ep_split<'a>(
    ladder: &'a [crate::mtp_serve::NamedSpecGraph],
    incumbent: &'a crate::mtp_serve::NamedSpecGraph,
    max_packed: usize,
    reports: &[DpEpRankStepReport],
    max_spec_lanes: usize,
    world_step: u64,
) -> &'a crate::mtp_serve::NamedSpecGraph {
    elect_dp_ep_split_with_policy(
        ladder,
        incumbent,
        max_packed,
        reports,
        max_spec_lanes,
        world_step,
        None,
    )
}

pub(crate) fn elect_dp_ep_split_with_policy<'a>(
    ladder: &'a [crate::mtp_serve::NamedSpecGraph],
    incumbent: &'a crate::mtp_serve::NamedSpecGraph,
    max_packed: usize,
    reports: &[DpEpRankStepReport],
    max_spec_lanes: usize,
    world_step: u64,
    policy: Option<&mut DpEpSpecPolicy>,
) -> &'a crate::mtp_serve::NamedSpecGraph {
    let s = incumbent.graph;
    if s.batch < max_spec_lanes || s.width <= 1 {
        return incumbent;
    }
    let policy_ref = match policy {
        Some(p) => PolicyRef::Borrowed(p),
        None => match reports.iter().find_map(|r| r.spec_policy.as_ref()) {
            Some(lock) => PolicyRef::Lock(lock),
            None => return incumbent,
        },
    };
    let inc_ref = SpecCandidateRef {
        graph: incumbent.name.as_str(),
        batch: s.batch,
        width: s.width,
        packed: s.packed,
        allow_tighter: incumbent.device_prefix,
        source_idx: u16::MAX,
    };
    let winner = elect_priced_candidate(
        ladder
            .iter()
            .enumerate()
            .filter(|(_, g)| {
                g.graph.packed <= max_packed
                    && g.graph.width == s.width
                    && g.graph.drafts == s.drafts
                    && g.graph.batch >= s.batch
            })
            .map(|(idx, g)| SpecCandidateRef {
                graph: g.name.as_str(),
                batch: g.graph.batch,
                width: g.graph.width,
                packed: g.graph.packed,
                allow_tighter: g.device_prefix,
                source_idx: u16::try_from(idx).unwrap_or(u16::MAX),
            }),
        inc_ref,
        reports,
        max_spec_lanes,
        world_step,
        true,
        policy_ref,
    );
    if std::ptr::eq(winner.graph, incumbent.name.as_str())
        || winner.graph == incumbent.name.as_str()
    {
        incumbent
    } else if usize::from(winner.source_idx) < ladder.len() {
        &ladder[usize::from(winner.source_idx)]
    } else {
        ladder
            .iter()
            .find(|g| g.name.as_str() == winner.graph)
            .unwrap_or(incumbent)
    }
}

enum PolicyRef<'p> {
    Borrowed(&'p mut DpEpSpecPolicy),
    Lock(&'p std::sync::Mutex<DpEpSpecPolicy>),
}

#[derive(Clone, Copy)]
struct UpBatchTrack<'a> {
    batch: usize,
    widest: Option<SpecCandidateRef<'a>>,
    full: Option<SpecCandidateRef<'a>>,
    mid_count: usize,
    mid_all_prefix: bool,
}

impl<'a> UpBatchTrack<'a> {
    const EMPTY: Self = Self {
        batch: usize::MAX,
        widest: None,
        full: None,
        mid_count: 0,
        mid_all_prefix: true,
    };

    #[inline]
    fn record(&mut self, cand: SpecCandidateRef<'a>, escape_demand: usize, midpoint_enabled: bool) {
        if midpoint_enabled {
            self.mid_count += 1;
            self.mid_all_prefix &= cand.allow_tighter;
        }
        if self
            .widest
            .is_none_or(|w| (cand.packed, cand.graph) > (w.packed, w.graph))
        {
            self.widest = Some(cand);
        }
        if cand.packed >= escape_demand
            && self.full.is_none_or(|f| {
                cand.packed < f.packed || (cand.packed == f.packed && cand.graph > f.graph)
            })
        {
            self.full = Some(cand);
        }
    }
}

#[derive(Clone, Copy)]
struct SpecCandidateRef<'a> {
    graph: &'a str,
    batch: usize,
    width: usize,
    packed: usize,
    allow_tighter: bool,
    source_idx: u16,
}

fn elect_priced_candidate<'a, I>(
    candidates: I,
    incumbent: SpecCandidateRef<'a>,
    reports: &[DpEpRankStepReport],
    max_spec_lanes: usize,
    world_step: u64,
    split: bool,
    policy_ref: PolicyRef<'_>,
) -> SpecCandidateRef<'a>
where
    I: Iterator<Item = SpecCandidateRef<'a>> + Clone,
{
    let adaptive_enabled = reports.iter().all(|r| r.spec_lanes == 0 || r.spec_adaptive);
    if !adaptive_enabled {
        return incumbent;
    }

    let win_batch = incumbent.batch;
    let win_width = incumbent.width;
    let midpoint_enabled = split
        && reports
            .iter()
            .all(|r| r.spec_lanes == 0 || r.spec_split_midpoint);
    const INLINE_RANKS: usize = 8;
    let mut rank_summaries_stack = [RankLaneSummary::default(); INLINE_RANKS];
    let mut rank_summaries_heap: Vec<RankLaneSummary>;
    let mut has_summaries = false;
    let rank_summaries: &mut [RankLaneSummary] = if midpoint_enabled {
        &mut []
    } else if reports.len() <= INLINE_RANKS {
        has_summaries = true;
        &mut rank_summaries_stack[..reports.len()]
    } else {
        has_summaries = true;
        rank_summaries_heap = vec![RankLaneSummary::default(); reports.len()];
        &mut rank_summaries_heap
    };

    let mut fleet_lanes = 0usize;
    let mut actual_fleet_tokens = 0usize;
    let mut peak_demand = 0usize;
    let mut unreported_lanes = 0usize;
    for (r_idx, r) in reports.iter().enumerate() {
        fleet_lanes += r.spec_lanes.min(win_batch);
        if r.spec_lanes == 0 {
            continue;
        }
        let (demand, lanes) = if has_summaries {
            let summary = r.spec_lane_hazards.summarize_for(win_width, split);
            rank_summaries[r_idx] = summary;
            (summary.demand as usize, summary.lanes as usize)
        } else {
            r.spec_lane_hazards.demand_and_len_for(win_width, split)
        };
        if lanes != r.spec_lanes {
            // A partially reported owner cannot certify a smaller escape P.
            unreported_lanes = unreported_lanes.max(r.spec_lanes);
        }
        peak_demand = peak_demand.max(demand);
        actual_fleet_tokens += if demand == 0 {
            r.spec_lanes.saturating_mul(win_width)
        } else {
            demand
        }
        .min(incumbent.packed);
    }
    let load_bucket = spec_load_bucket(fleet_lanes, win_batch, reports.len());
    if load_bucket == 0 || actual_fleet_tokens < MIN_ADAPTIVE_FLEET_TOKENS {
        return incumbent;
    }

    // The owner covering the most lanes need not have the largest token demand:
    // six short tails can vote for B6/P18 while four long lanes need 32 rows.
    // Use the tightest sufficient native P as the incumbent, not a wider B.
    let incumbent = if peak_demand > incumbent.packed {
        candidates
            .clone()
            .filter(|c| c.batch == win_batch && c.width == win_width && c.packed > incumbent.packed)
            .min_by_key(|c| {
                (
                    peak_demand.saturating_sub(c.packed),
                    c.packed,
                    std::cmp::Reverse(c.graph),
                )
            })
            .unwrap_or(incumbent)
    } else {
        incumbent
    };
    let win_graph = incumbent.graph;
    let win_packed = incumbent.packed;

    // Collect eligible draft-bearing candidate rungs at `win_batch` and the
    // nearest wider batch-up tracks (widest anchor, tightest covering rung,
    // and midpoint family stats) in a single pass over `candidates`.
    let mut raw = [incumbent; 16];
    let mut raw_len = 0usize;
    let mut inc_count = 0usize;
    let mut max_native_packed: Option<usize> = None;
    let mut native_mid_count = 0usize;
    let mut native_mid_all_prefix = true;
    let may_batch_up = (5..=8).contains(&max_spec_lanes);
    let escape_demand = peak_demand.max(unreported_lanes.saturating_mul(win_width));
    let up_limit = if win_batch >= 8 { 1 } else { 2 };
    let mut up_tracks = [UpBatchTrack::EMPTY; 2];
    for cand in candidates.clone() {
        if cand.batch == win_batch {
            if midpoint_enabled && cand.width == win_width && cand.packed <= win_packed {
                native_mid_count += 1;
                native_mid_all_prefix &= cand.allow_tighter;
            }
            if cand.width <= 1 {
                continue;
            }
            max_native_packed = Some(max_native_packed.map_or(cand.packed, |p| p.max(cand.packed)));
            if cand.packed < win_packed && !cand.allow_tighter {
                continue;
            }
            if !is_adaptive_candidate_packed(
                cand.packed,
                win_packed,
                max_spec_lanes,
                actual_fleet_tokens,
            ) {
                continue;
            }
            if raw_len < raw.len() {
                if cand.packed == win_packed && cand.graph == win_graph {
                    inc_count += 1;
                }
                raw[raw_len] = cand;
                raw_len += 1;
            }
        } else if may_batch_up && cand.batch > win_batch && cand.width == win_width {
            let slice = &mut up_tracks[..up_limit];
            if let Some(track) = slice.iter_mut().find(|t| t.batch == cand.batch) {
                track.record(cand, escape_demand, midpoint_enabled);
            } else if let Some(pos) = slice.iter().position(|t| cand.batch < t.batch) {
                for idx in (pos + 1..slice.len()).rev() {
                    slice[idx] = slice[idx - 1];
                }
                let mut track = UpBatchTrack {
                    batch: cand.batch,
                    ..UpBatchTrack::EMPTY
                };
                track.record(cand, escape_demand, midpoint_enabled);
                slice[pos] = track;
            }
        }
    }
    if raw_len == 0 {
        return incumbent;
    }
    let native_uses_midpoint = midpoint_enabled
        && native_mid_count > 1
        && native_mid_count <= crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS
        && native_mid_all_prefix;
    let batch_up_enabled = may_batch_up && max_native_packed == Some(win_packed);
    if native_uses_midpoint && !batch_up_enabled && inc_count <= 1 {
        return incumbent;
    }
    for i in 1..raw_len {
        let cur = raw[i];
        let mut j = i;
        while j > 0 {
            let prev = raw[j - 1];
            let swap = cur.packed > prev.packed
                || (cur.packed == prev.packed
                    && (cur.width > prev.width
                        || (cur.width == prev.width && cur.graph > prev.graph)));
            if !swap {
                break;
            }
            raw[j] = prev;
            j -= 1;
        }
        raw[j] = cur;
    }

    let mut eligible = [raw[0]; MAX_ELECTION_CANDIDATES];
    let mut eligible_len = 0usize;
    let mut incumbent_idx = None;
    let mut last_kept_packed = usize::MAX;
    for &cand in &raw[..raw_len] {
        let is_inc = cand.packed == win_packed && cand.graph == win_graph;
        if is_inc {
            if eligible_len < 3 {
                incumbent_idx = Some(eligible_len);
                eligible[eligible_len] = cand;
                eligible_len += 1;
                last_kept_packed = cand.packed;
            }
            continue;
        }
        if native_uses_midpoint || eligible_len >= 3 {
            break;
        }
        if incumbent_idx.is_some()
            && cand.packed.saturating_mul(5) <= last_kept_packed.saturating_mul(4)
        {
            eligible[eligible_len] = cand;
            eligible_len += 1;
            last_kept_packed = cand.packed;
        }
    }

    // The current device evidence targets 5–8 live lanes/rank. Do not widen a
    // demand-tightened native graph: batch-up starts only from its widest P.
    // Below B8 (e.g. B6), keep up to two wider batches so B6 can escape past an
    // unhealthy B8 to B12. From B8 upward, cap batch-up to the single nearest
    // wider batch (e.g. B12) so C32 never pulls 2x-padded B16 (whose coarse
    // load bucket spans 17..=32 fleet lanes) into B8/B12 elections.
    let mut any_uses_midpoint = native_uses_midpoint;
    if batch_up_enabled {
        for track in &up_tracks[..up_limit] {
            if track.batch == usize::MAX {
                break;
            }
            if let Some(anchor) = track.widest {
                eligible[eligible_len] = anchor;
                eligible_len += 1;
                let anchor_uses_midpoint = midpoint_enabled
                    && track.mid_count > 1
                    && track.mid_count
                        <= crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS
                    && track.mid_all_prefix;
                any_uses_midpoint |= anchor_uses_midpoint;
                if !anchor_uses_midpoint {
                    if let Some(tight) = track.full.filter(|c| c.packed < anchor.packed) {
                        eligible[eligible_len] = tight;
                        eligible_len += 1;
                        if midpoint_enabled && !any_uses_midpoint {
                            let mut tc = 0usize;
                            let mut tap = true;
                            for c in candidates.clone() {
                                if c.batch == track.batch
                                    && c.width == win_width
                                    && c.packed <= tight.packed
                                {
                                    tc += 1;
                                    tap &= c.allow_tighter;
                                }
                            }
                            any_uses_midpoint |= tc > 1
                                && tc <= crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS
                                && tap;
                        }
                    }
                }
            }
        }
    }
    if eligible_len <= 1 {
        return incumbent;
    }
    let cands = &eligible[..eligible_len];
    let Some(inc_pos) = incumbent_idx else {
        return incumbent;
    };

    let mut lock_guard;
    let policy: &mut DpEpSpecPolicy = match policy_ref {
        PolicyRef::Borrowed(p) => p,
        PolicyRef::Lock(lock) => {
            lock_guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            &mut lock_guard
        }
    };
    let pop_h = policy.pop_hazard_for(split);
    let prior_num = LANE_PRIOR_WEIGHT * pop_h;
    let cross_batch = cands.iter().any(|cand| cand.batch != win_batch);
    // Price each rung in the load bucket its own executed batch observes.
    // In particular, padded B12 at 5–6 lanes/rank is bucket 2, not native
    // B6's bucket 4; `ingest_observations` derives the same key from the launch.
    let mut rung_keys = [(false, 0usize, 0usize, 0usize); MAX_ELECTION_CANDIDATES];
    let mut rung_indices = [None; MAX_ELECTION_CANDIDATES];
    for (i, cand) in cands.iter().enumerate() {
        let bucket = if cand.batch == win_batch {
            load_bucket
        } else {
            spec_load_bucket(fleet_lanes, cand.batch, reports.len())
        };
        let key = (split, cand.batch, cand.packed, bucket);
        rung_keys[i] = key;
        rung_indices[i] = policy.rungs.index_of(&key);
    }

    // 3. Explore unmeasured candidates (measuring the widest incumbent first so
    //    the baseline reference is always anchored before testing another rung).
    let mut chosen_idx = None;
    if rung_indices[inc_pos].is_none_or(|idx| policy.rungs.value_at(idx).needs_exploration()) {
        chosen_idx = Some(inc_pos);
    } else {
        // Explore remaining unmeasured candidates from widest to narrowest.
        let mut best_explore: Option<(usize, usize)> = None;
        for (i, cand) in cands.iter().enumerate() {
            if i == inc_pos {
                continue;
            }
            if rung_indices[i].is_none_or(|idx| policy.rungs.value_at(idx).needs_exploration())
                && best_explore.is_none_or(|(_, best_p)| cand.packed > best_p)
            {
                best_explore = Some((i, cand.packed));
            }
        }
        if let Some((i, _)) = best_explore {
            chosen_idx = Some(i);
        }
    }

    // 4. Rate-optimal selection with periodic stalest-non-winner refresh:
    //    maximize calibrated predicted fleet tokens per measured steady
    //    microsecond (with a 2% hysteresis margin favoring the widest
    //    incumbent on near-ties). Every `REFRESH_INTERVAL_STEPS` steady
    //    exploitation steps, probe the stalest non-winning candidate (breaking
    //    ties toward `inc_pos`) so both uncensored baseline hazards and
    //    runner-up latencies stay fresh across context growth and regime
    //    shifts.
    if midpoint_enabled && !any_uses_midpoint {
        // Non-incumbent native rungs (only present when `!native_uses_midpoint`)
        // could still have a prefix-only sub-family in synthetic ladders.
        for cand in cands {
            if cand.batch == win_batch && cand.packed < win_packed {
                let mut tc = 0usize;
                let mut tap = true;
                for c in candidates.clone() {
                    if c.batch == cand.batch && c.width == win_width && c.packed <= cand.packed {
                        tc += 1;
                        tap &= c.allow_tighter;
                    }
                }
                if tc > 1 && tc <= crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS && tap
                {
                    any_uses_midpoint = true;
                    break;
                }
            }
        }
    }
    let mut predictions = [None; MAX_ELECTION_CANDIDATES];
    let picked = if let Some(idx) = chosen_idx {
        idx
    } else {
        let mut best_idx = inc_pos;
        let mut best_score = -1.0f64;
        if any_uses_midpoint {
            for (i, cand) in cands.iter().enumerate() {
                let Some(ridx) = rung_indices[i] else {
                    continue;
                };
                let stats = policy.rungs.value_at(ridx);
                let Some(rate_per_lane) = stats.realized_rate_per_lane_us() else {
                    continue;
                };
                let cand_lanes: usize = if cand.batch == win_batch {
                    fleet_lanes
                } else {
                    reports.iter().map(|r| r.spec_lanes.min(cand.batch)).sum()
                };
                let mut score = rate_per_lane * (cand_lanes as f64);
                if i == inc_pos {
                    score *= INCUMBENT_HYSTERESIS;
                }
                if score > best_score
                    || ((score - best_score).abs() <= f64::EPSILON
                        && cand.packed > cands[best_idx].packed)
                {
                    best_score = score;
                    best_idx = i;
                }
            }
        } else {
            let mut fleet_preds = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
            let mut scored_med = [None; MAX_ELECTION_CANDIDATES];
            let mut per_lane_batch = [0usize; MAX_ELECTION_CANDIDATES];
            let mut per_lane_len = 0usize;
            let mut individual = [(0usize, Option::<f64>::None); MAX_ELECTION_CANDIDATES];
            let mut individual_len = 0usize;

            for (i, cand) in cands.iter().enumerate() {
                let Some(ridx) = rung_indices[i] else {
                    continue;
                };
                let stats = policy.rungs.value_at(ridx);
                let Some(med_us) = stats.median_wall_us() else {
                    continue;
                };
                scored_med[i] = Some((med_us, stats.cal_ratio()));
                // A native rung's acceptance collapse also depresses its shared
                // lane hazards. Cross-batch candidates must use their own
                // measured survival curve, or running the broken native graph
                // lowers the predicted B-up yield and creates a self-reinforcing
                // lock on the broken graph.
                let observed_hazard = if cross_batch {
                    stats.observed_hazard()
                } else {
                    None
                };
                if observed_hazard.is_none() && cand.width == win_width && cand.packed >= win_width
                {
                    per_lane_batch[per_lane_len] = i;
                    per_lane_len += 1;
                } else {
                    individual[individual_len] = (i, observed_hazard);
                    individual_len += 1;
                }
            }

            if per_lane_len > 0 {
                let batch_slice = &per_lane_batch[..per_lane_len];
                for (r_idx, r) in reports.iter().enumerate() {
                    if r.spec_lanes == 0 {
                        continue;
                    }
                    let local_summary;
                    let summary = if has_summaries {
                        &rank_summaries[r_idx]
                    } else {
                        local_summary = r.spec_lane_hazards.summarize_for(win_width, split);
                        &local_summary
                    };
                    let lanes = summary.lanes as usize;
                    if summary.all_same_stats && summary.has_hist {
                        if summary.has_uniform_stats {
                            let curve = UniformCurve::new(shrunk_lane_hazard(
                                summary.uniform_succ,
                                summary.uniform_trials,
                                prior_num,
                            ));
                            for &ci in batch_slice {
                                let extra = cands[ci].packed.saturating_sub(lanes);
                                let rank = curve.predict_rank(
                                    lanes,
                                    &summary.cap_hist,
                                    summary.total_possible as usize,
                                    extra,
                                );
                                fleet_preds[ci].expected += rank.expected;
                                fleet_preds[ci].capacity += rank.capacity;
                            }
                        } else {
                            for &ci in batch_slice {
                                fleet_preds[ci].expected += lanes as f64;
                                fleet_preds[ci].capacity += lanes;
                            }
                        }
                    } else {
                        accumulate_rank_hetero_multi(
                            &r.spec_lane_hazards,
                            summary,
                            win_width,
                            pop_h,
                            split,
                            cands,
                            batch_slice,
                            &mut fleet_preds,
                            policy.hetero_scratch.get_or_insert_with(Default::default),
                        );
                    }
                }
            }

            for &(ci, observed_hazard) in &individual[..individual_len] {
                let cand = &cands[ci];
                fleet_preds[ci] = waterfill::predict_fleet_emit_single(
                    reports,
                    rank_summaries,
                    cand.width,
                    cand.packed,
                    win_width,
                    pop_h,
                    prior_num,
                    observed_hazard,
                    split,
                    &mut policy.hetero_scratch,
                );
            }

            for (i, cand) in cands.iter().enumerate() {
                let Some((med_us, cal_ratio)) = scored_med[i] else {
                    continue;
                };
                let emit = fleet_preds[i];
                predictions[i] = Some(emit.expected);
                // Calibration comes from earlier cohorts in this bucket. It can't
                // turn unfilled rows (or rows on another rank) into emitted tokens.
                let calibrated = (emit.expected * cal_ratio).min(emit.capacity as f64);
                let mut score = calibrated / (med_us.max(1) as f64);
                if i == inc_pos {
                    score *= INCUMBENT_HYSTERESIS;
                }
                if score > best_score
                    || ((score - best_score).abs() <= f64::EPSILON
                        && cand.packed > cands[best_idx].packed)
                {
                    best_score = score;
                    best_idx = i;
                }
            }
        }
        let counter = policy
            .steps_since_refresh
            .entry((split, win_batch, load_bucket))
            .or_insert(0);
        *counter = counter.saturating_add(1);
        if *counter >= REFRESH_INTERVAL_STEPS {
            *counter = 0;
            cands
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != best_idx)
                .min_by_key(|&(i, cand)| {
                    let last = rung_indices[i]
                        .map_or(0, |ridx| policy.rungs.value_at(ridx).last_used_step);
                    (last, i != inc_pos, std::cmp::Reverse(cand.packed))
                })
                .map_or(best_idx, |(i, _)| i)
        } else {
            best_idx
        }
    };

    let winner = cands[picked];
    let winner_key = rung_keys[picked];
    // Exploration and the no-price fallback only need the winner. Use the
    // same per-rung hazard here as in priced selection so calibration compares
    // the observation with the prediction that actually elected it.
    let predicted_fleet_emit = predictions[picked].unwrap_or_else(|| {
        let observed_hazard = if cross_batch {
            rung_indices[picked].and_then(|ridx| policy.rungs.value_at(ridx).observed_hazard())
        } else {
            None
        };
        waterfill::predict_fleet_emit_single(
            reports,
            rank_summaries,
            winner.width,
            winner.packed,
            win_width,
            pop_h,
            prior_num,
            observed_hazard,
            split,
            &mut policy.hetero_scratch,
        )
        .expected
    });
    let winner_stats = match rung_indices[picked] {
        Some(ridx) => policy.rungs.value_mut(ridx),
        None => policy.rungs.entry(winner_key).or_default(),
    };
    winner_stats.last_used_step = winner_stats.last_used_step.max(world_step);
    let full_budget = if winner.batch == win_batch {
        max_spec_lanes.saturating_mul(winner.width)
    } else {
        escape_demand
    };
    policy.pending[usize::from(split)] = Some(PendingPrediction {
        world_step,
        split,
        batch: winner.batch,
        packed: winner.packed,
        load_bucket: winner_key.3,
        selective: picked != inc_pos && winner.packed < full_budget,
        predicted_fleet_emit,
    });
    winner
}

#[cfg(test)]
mod tests;
