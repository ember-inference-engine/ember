//! Per-round depth-by-confidence verification width selection for two-phase
//! split speculative execution (`packed-proposal` -> `proposal_confidence` ->
//! `packed-verify`).
//!
//! A fused `packed-speculative{B}x{W}-drafts{D}-tokens{P}` graph forces the
//! host to choose `P` from historical EWMA before observing round `t`'s own
//! draft confidence. Splitting proposal generation (`packed-proposal{B}x{W}-drafts{D}`)
//! from target verification (`packed-verify{B}x{W}-drafts{D}-tokens{P}`) lets
//! the host read round `t`'s `proposal_confidence` at the midpoint and launch
//! the confidence-optimal verify graph `P_t` for that exact round.
//!
//! The selector uses an exact causal (filtration-measurable) Dinkelbach
//! stopping rule over the ascending verify rung ladder `P_0 < P_1 < ... < P_K`:
//!
//! ```text
//! At rung P_u, inspect ONLY:
//!   - the already-admitted prefix state at P_u (exact GPU allocator replay), and
//!   - each lane's immediate causal frontier confidence c[i][L_i - 1],
//!     which depends only on history and already-admitted drafts 0..L_i-2.
//! Deeper un-admitted steps (d >= L_i) inside a multi-token rung gap use the
//! strictly historical conditional transition `E[c_d | bin(c_{d-1})]` (blended
//! toward the unconditional depth prior `mean_c[d]` while cold) learned from
//! completed prior rounds.
//! Upgrade P_u -> P_{u+1} iff max_{v > u} (DeltaE_causal(P_u -> P_v) - lambda * (T(P_v) - T(P_u))) > 0.
//! ```
//!
//! Because `{P_t >= P_{u+1}}` depends solely on the causal filtration at `P_u`
//! and never peeks at any un-admitted draft token `x_{i, d}` or deeper
//! confidence `c[i][d + 1]`, speculative rejection sampling remains
//! mathematically unbiased at every temperature `T >= 0` while preserving >99%
//! of the non-causal Dinkelbach throughput gain.

use std::collections::BTreeMap;

use super::{NamedSpecGraph, MAX_SPECULATIVE_DRAFTS};

mod drift;
mod hetero_chain;
#[cfg(test)]
mod regression_tests;
#[cfg(test)]
mod sa_two_stage_tests;
mod winner_tree;
use drift::BatchDriftTracker;
use hetero_chain::HeteroSplitChainEntry;

/// Steady samples collected per `(batch, packed)` verify rung before trusting
/// its measured mean over cost-calibration exploration.
pub(crate) const SPLIT_COST_PROBE_SAMPLES: usize = 2;

/// Minimum calibrated marginal survival per added packed token considered
/// useful when cold-selecting a heterogeneous split verifier before wave
/// timings are measured.
const HETERO_COLD_USEFUL_SURVIVAL_THRESHOLD: f64 = 0.25;

/// Inline lane budget for zero-allocation hot-path frontier simulation
/// (covers C512, C1024, and C2048 waves up to 512 active lanes per rank).
const INLINE_LANES: usize = 512;
/// Inline lane cap for `simulate_allocator_into` (`[f64; 64 * 15]` = 7.5 KiB
/// per buffer on stack) while winner-tree paths stay zero-allocation up to
/// `INLINE_LANES` (512).
const INLINE_SIM_LANES: usize = 64;
/// Inline draft depth budget covering both standard `D = 7` DSpark packages
/// and SA-extended `D = 5 + E = 10 -> 15` (`W = 16`) packages without spilling
/// hot-path winner trees to heap allocation.
const INLINE_DEPTHS: usize = 15;
/// Power-of-two padded stride for inline depth lookup tables so `& INLINE_DEPTH_MASK`
/// eliminates inner-loop bounds checks across all 15 draft depths.
const INLINE_DEPTHS_PADDED: usize = 16;
const INLINE_DEPTH_MASK: usize = INLINE_DEPTHS_PADDED - 1;
const _: () =
    assert!(INLINE_DEPTHS < INLINE_DEPTHS_PADDED && INLINE_DEPTHS_PADDED.is_power_of_two());

/// First draft depth belonging to deterministic Prompt+Self SA tail extensions
/// for `(candidates, lanes)`: returns `drafts` when any candidate declares
/// `width > drafts + 1` AND at least one lane carries SA tail candidates beyond
/// `drafts`, else `usize::MAX` (so zero-SA waves stay bit-identical to pure
/// GPU `PreparedCausalPrefixAllocation` raw-probability ordering).
#[inline]
fn candidates_sa_tail_start(candidates: &[&NamedSpecGraph], lanes: &[SplitLaneInput<'_>]) -> usize {
    let prop_depth = candidates.first().map_or(0, |c| c.graph.drafts);
    if prop_depth > 0
        && candidates
            .iter()
            .any(|c| c.graph.width > prop_depth.saturating_add(1))
        && lanes.iter().any(|l| {
            l.ceiling
                .saturating_sub(1)
                .min(l.confidence.len().min(MAX_SPECULATIVE_DRAFTS))
                > prop_depth
        })
    {
        prop_depth
    } else {
        usize::MAX
    }
}

/// Population calibration decay (equivalent window ~256 updates).
const POP_CAL_DECAY: f64 = 255.0 / 256.0;
/// Per-slot calibration decay (equivalent window ~32 updates).
const SLOT_CAL_DECAY: f64 = 31.0 / 32.0;
/// Dinkelbach rate EWMA decay (equivalent window ~64 rounds).
const RATE_DECAY: f64 = 63.0 / 64.0;
/// Timing EWMA cap (steady-state smoothing window).
const TIME_WINDOW_CAP: f64 = 64.0;
/// Calibration factor bounds preventing extreme distortion on noisy samples.
///
/// The upper bound must allow correcting deep-draft (`d = 3..6`) independent
/// confidence products on deterministic agent tool-call/code tokens, where raw
/// `prod(conf_i)` can under-predict realized survival by 2–4×; every calibrated
/// probability is clamped to `[0.0, 1.0]` and monotonically bounded by `prev_cal`.
const CAL_FACTOR_MIN: f64 = 0.10;
const CAL_FACTOR_MAX: f64 = 4.00;
/// Prior weight anchoring a cold slot's depth estimate to the population ratio.
const SLOT_PRIOR_WEIGHT: f64 = 3.0;
/// Cold-start prior for mean marginal draft confidence at depth `d` when
/// forecasting across a multi-token rung gap without peeking ahead.
const CONF_PRIOR_INIT: f64 = 0.65;
const CONF_PRIOR_INIT_BIN: u8 = 2;
const CONF_PRIOR_MIN: f64 = 0.05;
const CONF_PRIOR_MAX: f64 = 0.99;
/// Number of tail-concentrated bins (`[0.25, 0.50, 0.68, 0.80, 0.88, 0.94, 0.98]`)
/// for the strictly `\mathcal{F}_{t-1}`-measurable first-order conditional
/// confidence transition table `E[c_d | bin(c_{d-1})]`. Power-of-two so `& (COND_CONF_BINS - 1)`
/// eliminates inner-loop bounds checks while resolving deterministic structured/code
/// tails (`0.94..1.00`) separately from moderate-confidence prose (`0.68..0.88`)
/// across wide multi-step packed-verify rung gaps.
const COND_CONF_BINS: usize = 8;
/// Bin midpoints for linearly interpolating sparse or empty conditional
/// transition cells inside `smooth_cond_row` during per-round table refresh.
const COND_BIN_CENTERS: [f64; COND_CONF_BINS] = [0.125, 0.375, 0.59, 0.74, 0.84, 0.91, 0.96, 0.99];
/// Prior weight anchoring a cold `(depth, prev_bin)` conditional transition
/// cell toward the unconditional depth mean `conf_prior[depth]`.
const COND_PRIOR_WEIGHT: f64 = 4.0;
/// Steady scheduled exploitation rounds per captured batch between strictly
/// causal stalest-rung timing/survival refreshes.
const SPLIT_REFRESH_INTERVAL_STEPS: u64 = 64;
/// Maximum exponential refresh backoff shift (`1 << 3 = 8x`, up to `512`
/// steady rounds for heavily dominated rungs).
const SPLIT_MAX_REFRESH_BACKOFF_SHIFT: u8 = 3;
/// A rung whose steady realized throughput (`tokens / us`) stays below this
/// fraction of the batch's best calibrated rung rate backs off its periodic
/// refresh cadence exponentially once confirmed by a periodic refresh.
const SPLIT_DOMINATED_RUNG_RATE_RATIO: f64 = 0.85;

#[inline(always)]
fn conf_bin(conf: f64) -> usize {
    usize::from(conf >= 0.25)
        + usize::from(conf >= 0.50)
        + usize::from(conf >= 0.68)
        + usize::from(conf >= 0.80)
        + usize::from(conf >= 0.88)
        + usize::from(conf >= 0.94)
        + usize::from(conf >= 0.98)
}

/// Shrink each populated conditional bin toward the unconditional depth `prior`
/// and linearly interpolate empty or low-weight bins between their nearest
/// populated neighbors so multi-step rollouts never cliff-drop to `prior` when
/// crossing an unvisited interior bin.
fn smooth_cond_row(bins: &[DecayedMean; COND_CONF_BINS], prior: f64) -> [f64; COND_CONF_BINS] {
    let mut shrunk = [None; COND_CONF_BINS];
    for (b, cell) in bins.iter().enumerate() {
        if cell.weight > 1e-6 {
            shrunk[b] = Some(
                ((cell.sum + COND_PRIOR_WEIGHT * prior) / (cell.weight + COND_PRIOR_WEIGHT))
                    .clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX),
            );
        }
    }
    let mut vals = [prior; COND_CONF_BINS];
    for b in 0..COND_CONF_BINS {
        let left = (0..b).rev().find(|&j| shrunk[j].is_some());
        let right = ((b + 1)..COND_CONF_BINS).find(|&j| shrunk[j].is_some());
        let neighbor = match (left, right) {
            (Some(lo), Some(hi)) => {
                let y0 = shrunk[lo].expect("checked is_some");
                let y1 = shrunk[hi].expect("checked is_some");
                let t = (COND_BIN_CENTERS[b] - COND_BIN_CENTERS[lo])
                    / (COND_BIN_CENTERS[hi] - COND_BIN_CENTERS[lo]);
                y0 + t * (y1 - y0)
            }
            (Some(lo), None) => shrunk[lo].expect("checked is_some"),
            (None, Some(hi)) => shrunk[hi].expect("checked is_some"),
            (None, None) => prior,
        };
        let c = match shrunk[b] {
            Some(own) => {
                let w = bins[b].weight;
                let blend = w / (w + 1.0);
                blend * own + (1.0 - blend) * neighbor
            }
            None => neighbor,
        };
        vals[b] = c.clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX);
    }
    vals
}

/// Why [`SplitDepthController::choose_verify_graph`] selected a verify rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitVerifyReason {
    /// DP-EP elected this exact signed verifier before phase 1.
    WorldElected,
    /// Only one legal verify graph exists for this batch and row budget.
    SingleCandidate,
    /// Measuring an uncalibrated verify rung's real round time on the cards.
    CostCalibration,
    /// Every candidate at or above the lanes' combined prefix ceiling yields
    /// the same expected tokens; pick the narrowest covering rung.
    CeilingCap,
    /// Maximized Dinkelbach renewal objective `E_t(P) - lambda * T_total(B, P)`.
    Dinkelbach,
}

impl SplitVerifyReason {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::WorldElected => "world-elected",
            Self::SingleCandidate => "single",
            Self::CostCalibration => "cost-calibration",
            Self::CeilingCap => "ceiling-cap",
            Self::Dinkelbach => "dinkelbach",
        }
    }
}

/// Selected phase-2 verify graph and the midpoint estimate that chose it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SplitVerifyChoice {
    /// Index into the caller's `candidates` slice.
    pub(crate) index: usize,
    /// `packed` token capacity `P` of the selected `packed-verify` graph.
    pub(crate) packed: usize,
    /// Expected emitted tokens across all submitted lanes under `P`.
    pub(crate) expected_emitted: f64,
    /// Estimated total round duration (`draft + mid + verify`) in microseconds.
    pub(crate) estimated_us: f64,
    pub(crate) reason: SplitVerifyReason,
}

/// One submitted lane's midpoint input after phase 1 (`packed-proposal`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitLaneInput<'a> {
    /// Physical request slot (used for slot-local calibration and exact GPU
    /// allocator tie-breaking).
    pub(crate) slot: usize,
    /// Request generation owning `slot`.
    pub(crate) generation: i64,
    /// Per-lane prefix ceiling including the pending token (`1..=W`).
    pub(crate) ceiling: usize,
    /// Round `t`'s marginal `proposal_confidence[0..D]` from phase 1.
    pub(crate) confidence: &'a [f32],
}

/// Combined per-lane prefix ceiling clamped to each lane's observable draft
/// horizon (`1..=confidence.len().min(MAX_SPECULATIVE_DRAFTS) + 1`). This is
/// the most tokens the allocator can actually admit; host ceilings beyond the
/// confidence slice must not inflate the rung ceiling-cap or calibration gates.
#[inline]
fn clamped_total_ceiling(lanes: &[SplitLaneInput<'_>]) -> usize {
    lanes.iter().fold(0usize, |acc, lane| {
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        acc.saturating_add(lane.ceiling.clamp(1, max_avail + 1))
    })
}

/// One committed lane's outcome after phase 2 (`packed-verify`), used to
/// update online confidence calibration strictly on verified depths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitLaneOutcome<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: i64,
    pub(crate) offered: usize,
    pub(crate) accepted: usize,
    pub(crate) confidence: &'a [f32],
    pub(crate) survival: Option<&'a [f32]>,
}

#[derive(Clone, Copy, Debug)]
struct DecayedRatio {
    actual: f64,
    predicted: f64,
    weight: f64,
}

impl Default for DecayedRatio {
    fn default() -> Self {
        Self {
            actual: 1.0,
            predicted: 1.0,
            weight: 0.0,
        }
    }
}

impl DecayedRatio {
    const ZERO: Self = Self {
        actual: 0.0,
        predicted: 0.0,
        weight: 0.0,
    };

    fn observe(&mut self, actual: f64, predicted: f64, decay: f64) {
        self.actual = self.actual * decay + actual;
        self.predicted = self.predicted * decay + predicted;
        self.weight = self.weight * decay + 1.0;
    }

    fn factor(self) -> f64 {
        if self.predicted > 1e-6 {
            (self.actual / self.predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
        } else {
            1.0
        }
    }
}

#[derive(Clone, Debug)]
struct SlotCalibration {
    generation: i64,
    /// `SplitDepthController::pop_epoch` at which `factors_inline`/`factors_tail`
    /// were computed (`0` forces refresh).
    synced_epoch: u64,
    /// Inline per-depth ratio accumulators for depths `0..INLINE_DEPTHS`
    /// (zero heap allocation on standard `D = 7..=15` packages).
    depths_inline: [DecayedRatio; INLINE_DEPTHS],
    /// Number of active depths tracked for this slot (`<= MAX_SPECULATIVE_DRAFTS`).
    depth_len: usize,
    /// Spill accumulators for depths `INLINE_DEPTHS..depth_len`.
    depths_tail: Vec<DecayedRatio>,
    /// Precomputed blended calibration factors for depths `0..INLINE_DEPTHS`
    /// (padded to `INLINE_DEPTHS_PADDED = 16` for mask-indexed lookup),
    /// synchronized lazily with `SplitDepthController::population`.
    factors_inline: [f64; INLINE_DEPTHS_PADDED],
    /// Precomputed blended calibration factors for depths `INLINE_DEPTHS..depth_len`.
    factors_tail: Vec<f64>,
}

impl SlotCalibration {
    fn new(generation: i64, depth_len: usize, pop_inline: [f64; INLINE_DEPTHS_PADDED]) -> Self {
        let tail_len = depth_len.saturating_sub(INLINE_DEPTHS);
        Self {
            generation,
            synced_epoch: 0,
            depths_inline: [DecayedRatio::ZERO; INLINE_DEPTHS],
            depth_len,
            depths_tail: if tail_len > 0 {
                vec![DecayedRatio::ZERO; tail_len]
            } else {
                Vec::new()
            },
            factors_inline: pop_inline,
            factors_tail: Vec::new(),
        }
    }

    fn reset(
        &mut self,
        generation: i64,
        depth_len: usize,
        pop_inline: [f64; INLINE_DEPTHS_PADDED],
    ) {
        let tail_len = depth_len.saturating_sub(INLINE_DEPTHS);
        self.generation = generation;
        self.synced_epoch = 0;
        self.depths_inline = [DecayedRatio::ZERO; INLINE_DEPTHS];
        self.depth_len = depth_len;
        self.depths_tail.clear();
        if tail_len > 0 {
            self.depths_tail.resize(tail_len, DecayedRatio::ZERO);
        }
        self.factors_inline = pop_inline;
        self.factors_tail.clear();
    }

    #[inline]
    fn ensure_depth_len(&mut self, len: usize) {
        if len > self.depth_len {
            if len > INLINE_DEPTHS {
                self.depths_tail
                    .resize(len - INLINE_DEPTHS, DecayedRatio::ZERO);
            }
            self.depth_len = len;
        }
    }

    #[inline]
    fn depth_at(&self, d: usize) -> Option<DecayedRatio> {
        if d >= self.depth_len {
            return None;
        }
        if d < INLINE_DEPTHS {
            Some(self.depths_inline[d])
        } else {
            self.depths_tail.get(d - INLINE_DEPTHS).copied()
        }
    }

    #[inline]
    fn depth_mut(&mut self, d: usize) -> &mut DecayedRatio {
        debug_assert!(d < self.depth_len);
        if d < INLINE_DEPTHS {
            &mut self.depths_inline[d]
        } else {
            &mut self.depths_tail[d - INLINE_DEPTHS]
        }
    }

    fn compute_blended_inline(
        &self,
        pop_inline: &[f64; INLINE_DEPTHS_PADDED],
    ) -> [f64; INLINE_DEPTHS_PADDED] {
        let mut out = *pop_inline;
        let inline_n = self.depth_len.min(INLINE_DEPTHS);
        for d in 0..inline_n {
            let est = self.depths_inline[d];
            if est.weight > 0.0 {
                let pop_factor = pop_inline[d];
                let blended_actual = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
                let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
                if blended_predicted > 1e-6 {
                    out[d] =
                        (blended_actual / blended_predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX);
                }
            }
        }
        out
    }

    fn refresh_factors(
        &mut self,
        pop_epoch: u64,
        pop_inline: &[f64; INLINE_DEPTHS_PADDED],
        pop_tail: &[f64],
    ) {
        self.factors_inline = self.compute_blended_inline(pop_inline);
        if self.depth_len > INLINE_DEPTHS {
            let tail_len = self.depth_len - INLINE_DEPTHS;
            self.factors_tail.resize(tail_len, 1.0);
            for (idx, est) in self.depths_tail.iter().take(tail_len).enumerate() {
                let pop_factor = pop_tail.get(idx).copied().unwrap_or(1.0);
                self.factors_tail[idx] = if est.weight > 0.0 {
                    let blended_actual = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
                    let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
                    if blended_predicted > 1e-6 {
                        (blended_actual / blended_predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
                    } else {
                        pop_factor
                    }
                } else {
                    pop_factor
                };
            }
        } else {
            self.factors_tail.clear();
        }
        self.synced_epoch = pop_epoch;
    }
}

/// Flat contiguous per-batch timing table exposing a `.get(&batch)` interface
/// compatible with `hetero_chain` while avoiding `BTreeMap` node chasing.
#[derive(Clone, Debug, Default)]
struct FlatBatchTimes {
    entries: Vec<(usize, RunningTime)>,
    last: usize,
}

impl FlatBatchTimes {
    #[inline]
    pub(super) fn get(&self, batch: &usize) -> Option<&RunningTime> {
        let b = *batch;
        if let Some(&(k, ref v)) = self.entries.get(self.last) {
            if k == b {
                return Some(v);
            }
        }
        self.entries
            .binary_search_by_key(&b, |&(k, _)| k)
            .ok()
            .map(|idx| &self.entries[idx].1)
    }

    #[inline]
    fn get_or_insert_mut(&mut self, batch: usize) -> &mut RunningTime {
        if let Some(&(k, _)) = self.entries.get(self.last) {
            if k == batch {
                return &mut self.entries[self.last].1;
            }
        }
        let idx = match self.entries.binary_search_by_key(&batch, |&(k, _)| k) {
            Ok(idx) => idx,
            Err(idx) => {
                self.entries.insert(idx, (batch, RunningTime::default()));
                idx
            }
        };
        self.last = idx;
        &mut self.entries[idx].1
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RungStats {
    packed: usize,
    verify_us: RunningTime,
    /// Drift-normalized verify latency (`verify_us / batch.drift.scale`) so
    /// unvisited rungs co-scale with live KV-context growth/shrinkage while
    /// `verify_us` retains raw measured microseconds.
    norm_verify_us: RunningTime,
    last_step: u64,
    rate: Option<RateEstimate>,
    backoff: u8,
}

#[derive(Clone, Debug, Default)]
struct BatchStats {
    batch: usize,
    mid_us: RunningTime,
    host_us: Option<RunningTime>,
    rate: Option<RateEstimate>,
    avg_lanes: RunningTime,
    batch_steps: u64,
    steps_since_refresh: u64,
    pending_refresh: Option<usize>,
    drift: BatchDriftTracker,
    /// Per-`packed` rung telemetry kept sorted ascending by `packed`.
    rungs: Vec<RungStats>,
}

impl BatchStats {
    #[inline]
    fn rung(&self, packed: usize) -> Option<&RungStats> {
        for r in &self.rungs {
            if r.packed == packed {
                return Some(r);
            }
            if r.packed > packed {
                return None;
            }
        }
        None
    }

    #[inline]
    fn rung_or_insert_mut(&mut self, packed: usize) -> &mut RungStats {
        for idx in 0..self.rungs.len() {
            let p = self.rungs[idx].packed;
            if p == packed {
                return &mut self.rungs[idx];
            }
            if p > packed {
                self.rungs.insert(
                    idx,
                    RungStats {
                        packed,
                        ..RungStats::default()
                    },
                );
                return &mut self.rungs[idx];
            }
        }
        self.rungs.push(RungStats {
            packed,
            ..RungStats::default()
        });
        self.rungs.last_mut().expect("just pushed")
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RunningTime {
    mean_us: f64,
    weight: f64,
    samples: usize,
}

impl RunningTime {
    fn observe(&mut self, micros: u64) {
        let sample = micros.max(1) as f64;
        self.samples = self.samples.saturating_add(1);
        self.weight = (self.weight + 1.0).min(TIME_WINDOW_CAP);
        self.mean_us += (sample - self.mean_us) / self.weight;
    }
}

#[derive(Clone, Copy, Debug)]
struct RateEstimate {
    tokens: f64,
    micros: f64,
}

impl RateEstimate {
    fn observe(&mut self, emitted: usize, total_us: u64) {
        self.tokens = self.tokens * RATE_DECAY + emitted as f64;
        self.micros = self.micros * RATE_DECAY + total_us.max(1) as f64;
    }

    fn rate(self) -> f64 {
        if self.micros > 1.0 {
            (self.tokens / self.micros).max(1e-6)
        } else {
            0.0005
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DecayedMean {
    sum: f64,
    weight: f64,
}

impl Default for DecayedMean {
    fn default() -> Self {
        Self {
            sum: CONF_PRIOR_INIT,
            weight: 1.0,
        }
    }
}

impl DecayedMean {
    const EMPTY: Self = Self {
        sum: 0.0,
        weight: 0.0,
    };

    fn observe(&mut self, value: f64, decay: f64) {
        self.sum = self.sum * decay + value;
        self.weight = self.weight * decay + 1.0;
    }

    fn mean(self) -> f64 {
        if self.weight > 1e-6 {
            (self.sum / self.weight).clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX)
        } else {
            CONF_PRIOR_INIT
        }
    }
}

/// Online per-round confidence depth selector for two-phase split speculation.
#[derive(Clone, Debug)]
pub(crate) struct SplitDepthController {
    /// Global per-depth cumulative survival / cumulative confidence ratio.
    population: Vec<DecayedRatio>,
    /// Historical per-depth mean raw confidence (used for causal multi-token
    /// rung-gap forecasting so un-admitted confidences are never inspected).
    conf_prior: Vec<DecayedMean>,
    /// Historical per-depth conditional mean raw confidence `E[c_d | bin(c_{d-1})]`
    /// learned strictly from completed prior rounds (`\mathcal{F}_{t-1}`), so
    /// causal multi-token rung-gap lookahead conditions on each lane's already-
    /// admitted causal frontier confidence without inspecting un-admitted drafts.
    cond_conf: Vec<[DecayedMean; COND_CONF_BINS]>,
    /// Precomputed population calibration factors for depths `0..INLINE_DEPTHS`
    /// (padded to `INLINE_DEPTHS_PADDED = 8` for mask-indexed lookup).
    cached_pop_factors: [f64; INLINE_DEPTHS_PADDED],
    /// Precomputed population calibration factors for depths `INLINE_DEPTHS..`.
    cached_pop_factors_tail: Vec<f64>,
    /// Precomputed conditional continuation confidence table `E[c_d | bin]`
    /// for depths `0..INLINE_DEPTHS` (padded to `INLINE_DEPTHS_PADDED = 8`).
    cached_cond_table: [[f64; COND_CONF_BINS]; INLINE_DEPTHS_PADDED],
    /// Precomputed conditional continuation confidence table for depths `INLINE_DEPTHS..`.
    cached_cond_table_tail: Vec<[f64; COND_CONF_BINS]>,
    /// Precomputed `conf_bin(cached_cond_table[d][bin])` for depths `0..INLINE_DEPTHS`
    /// (padded to `INLINE_DEPTHS_PADDED = 8`).
    cached_cond_bins: [[u8; COND_CONF_BINS]; INLINE_DEPTHS_PADDED],
    /// Precomputed `conf_bin(cached_cond_table_tail[d - INLINE_DEPTHS][bin])`.
    cached_cond_bins_tail: Vec<[u8; COND_CONF_BINS]>,
    /// Per-physical-slot calibration keyed by request generation.
    slots: Vec<Option<SlotCalibration>>,
    /// Monotonic epoch bumped whenever `population` updates so idle slots stay
    /// lazily calibrated without O(peak_ever_slots) sweeps.
    pop_epoch: u64,
    /// Measured phase-1 (`packed-proposal`) latency per captured batch `B`.
    draft_us: FlatBatchTimes,
    /// Consolidated per-batch and per-rung telemetry sorted ascending by `batch`.
    batches: Vec<BatchStats>,
    /// Cached index into `batches` for O(1) steady-state lookup.
    last_batch: usize,
    /// Per-`(batch, verify_budget, prefill_floor_bucket_10ms)` local stability
    /// state enabling zero-midpoint stream chaining on steady `HeteroSplit` waves.
    hetero_chain: BTreeMap<(usize, usize, u64), HeteroSplitChainEntry>,
    /// Per-rank live Prompt+Self SA tail extension runtime (Class A no-op on
    /// packages without SA extension buffers).
    pub(crate) sa_tail: crate::mtp_serve::sa_tail::SaTailRuntime,
    /// Reusable per-wave Wide grammar-forced extension buffer (stays zero
    /// capacity on non-structured waves).
    pub(crate) wide_forced_draft_scratch: Vec<crate::serve::mtp::packed_mask::ForcedDraftExtension>,
}

impl Default for SplitDepthController {
    fn default() -> Self {
        Self {
            population: Vec::new(),
            conf_prior: Vec::new(),
            cond_conf: Vec::new(),
            cached_pop_factors: [1.0; INLINE_DEPTHS_PADDED],
            cached_pop_factors_tail: Vec::new(),
            cached_cond_table: [[CONF_PRIOR_INIT; COND_CONF_BINS]; INLINE_DEPTHS_PADDED],
            cached_cond_table_tail: Vec::new(),
            cached_cond_bins: [[CONF_PRIOR_INIT_BIN; COND_CONF_BINS]; INLINE_DEPTHS_PADDED],
            cached_cond_bins_tail: Vec::new(),
            slots: Vec::new(),
            pop_epoch: 1,
            draft_us: FlatBatchTimes::default(),
            batches: Vec::new(),
            last_batch: 0,
            hetero_chain: BTreeMap::new(),
            sa_tail: crate::mtp_serve::sa_tail::SaTailRuntime::default(),
            wide_forced_draft_scratch: Vec::new(),
        }
    }
}

/// Bit-order conversion identical to Triton `_allocate` (`causal_prefix.py:47-48`):
/// maps IEEE-754 `f64` bit patterns into total-ordered signed integers so
/// positive/negative zero and tie-breaking match the GPU allocator exactly.
#[inline]
fn ordered_f64_bits(value: f64) -> i64 {
    let bits = value.to_bits() as i64;
    if bits < 0 {
        bits ^ 0x7fff_ffff_ffff_ffff
    } else {
        bits
    }
}

/// Unsigned total-order bijection equal to `(ordered_f64_bits(value) as u64) ^ (1 << 63)`.
///
/// Branchless and invertible via [`f64_from_ordered_key`] across all IEEE-754 bit
/// patterns (including `-0.0 < +0.0`), allowing a 16-byte `u128` heap entry to
/// compare `(prob DESC, depth ASC, slot ASC, lane ASC)` in a single `u128 > u128`.
#[cfg(test)]
#[inline(always)]
fn ordered_f64_key(value: f64) -> u64 {
    let u = value.to_bits();
    let mask = ((u as i64) >> 63) as u64 | (1u64 << 63);
    u ^ mask
}

#[cfg(test)]
#[inline(always)]
fn f64_from_ordered_key(key: u64) -> f64 {
    let mask = ((!key as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(key ^ mask)
}

impl SplitDepthController {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn ensure_population(&mut self, depth: usize) {
        let len = depth.min(MAX_SPECULATIVE_DRAFTS);
        if self.population.len() < len {
            self.population.resize(len, DecayedRatio::default());
        }
        if self.conf_prior.len() < len {
            self.conf_prior.resize(len, DecayedMean::default());
        }
        if self.cond_conf.len() < len {
            self.cond_conf
                .resize(len, [DecayedMean::EMPTY; COND_CONF_BINS]);
        }
    }

    fn mean_confidence(&self, depth: usize) -> f64 {
        self.conf_prior
            .get(depth)
            .copied()
            .unwrap_or_default()
            .mean()
    }

    fn compute_cond_row(&self, depth: usize) -> ([f64; COND_CONF_BINS], [u8; COND_CONF_BINS]) {
        let prior = self.mean_confidence(depth);
        match self.cond_conf.get(depth) {
            Some(bins) => {
                let vals = smooth_cond_row(bins, prior);
                let mut bin_ids = [0u8; COND_CONF_BINS];
                for (slot, &c) in bin_ids.iter_mut().zip(&vals) {
                    *slot = conf_bin(c) as u8;
                }
                (vals, bin_ids)
            }
            None => (
                [prior; COND_CONF_BINS],
                [conf_bin(prior) as u8; COND_CONF_BINS],
            ),
        }
    }

    #[inline]
    fn batch_stats(&self, batch: usize) -> Option<&BatchStats> {
        if let Some(b) = self.batches.get(self.last_batch) {
            if b.batch == batch {
                return Some(b);
            }
        }
        self.batches
            .binary_search_by_key(&batch, |b| b.batch)
            .ok()
            .map(|idx| &self.batches[idx])
    }

    #[inline]
    fn batch_stats_mut(&mut self, batch: usize) -> Option<&mut BatchStats> {
        if let Some(b) = self.batches.get(self.last_batch) {
            if b.batch == batch {
                return Some(&mut self.batches[self.last_batch]);
            }
        }
        let idx = self
            .batches
            .binary_search_by_key(&batch, |b| b.batch)
            .ok()?;
        self.last_batch = idx;
        Some(&mut self.batches[idx])
    }

    #[inline]
    fn batch_stats_or_insert_mut(&mut self, batch: usize) -> &mut BatchStats {
        if let Some(b) = self.batches.get(self.last_batch) {
            if b.batch == batch {
                return &mut self.batches[self.last_batch];
            }
        }
        let idx = match self.batches.binary_search_by_key(&batch, |b| b.batch) {
            Ok(idx) => idx,
            Err(idx) => {
                self.batches.insert(
                    idx,
                    BatchStats {
                        batch,
                        ..BatchStats::default()
                    },
                );
                idx
            }
        };
        self.last_batch = idx;
        &mut self.batches[idx]
    }

    /// Refresh precomputed population and conditional-confidence tables only
    /// across the updated depth prefix `0..updated_depths` (skipping
    /// `smooth_cond_row` for `d == 0`, whose conditional bins are never
    /// populated, avoiding redundant refreshes of deeper unchanged depths on
    /// narrow rounds, and never sweeping idle `slots`).
    fn refresh_cached_tables_upto(&mut self, updated_depths: usize) {
        let max_len = self.population.len().max(self.conf_prior.len());
        let dirty_len = updated_depths.min(max_len);
        let inline_n = dirty_len.min(INLINE_DEPTHS);
        for d in 0..inline_n {
            self.cached_pop_factors[d] =
                self.population.get(d).copied().unwrap_or_default().factor();
            if d == 0 {
                let prior = self.mean_confidence(0);
                self.cached_cond_table[0] = [prior; COND_CONF_BINS];
                self.cached_cond_bins[0] = [conf_bin(prior) as u8; COND_CONF_BINS];
            } else {
                let (vals, bins) = self.compute_cond_row(d);
                self.cached_cond_table[d] = vals;
                self.cached_cond_bins[d] = bins;
            }
        }
        if max_len > INLINE_DEPTHS {
            let tail_len = max_len - INLINE_DEPTHS;
            let prev_tail_len = self.cached_pop_factors_tail.len();
            if prev_tail_len < tail_len {
                self.cached_pop_factors_tail.resize(tail_len, 1.0);
                self.cached_cond_table_tail
                    .resize(tail_len, [CONF_PRIOR_INIT; COND_CONF_BINS]);
                self.cached_cond_bins_tail
                    .resize(tail_len, [CONF_PRIOR_INIT_BIN; COND_CONF_BINS]);
            }
            let dirty_tail = if prev_tail_len < tail_len {
                tail_len
            } else {
                dirty_len.saturating_sub(INLINE_DEPTHS)
            };
            for idx in 0..dirty_tail {
                let d = INLINE_DEPTHS + idx;
                self.cached_pop_factors_tail[idx] =
                    self.population.get(d).copied().unwrap_or_default().factor();
                let (vals, bins) = self.compute_cond_row(d);
                self.cached_cond_table_tail[idx] = vals;
                self.cached_cond_bins_tail[idx] = bins;
            }
        } else {
            self.cached_pop_factors_tail.clear();
            self.cached_cond_table_tail.clear();
            self.cached_cond_bins_tail.clear();
        }
    }

    #[inline]
    pub(super) fn slots_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(super) fn cached_pop_factors_ref(&self) -> &[f64; INLINE_DEPTHS_PADDED] {
        &self.cached_pop_factors
    }

    #[inline]
    pub(super) fn cached_cond_table_ref(&self) -> &[[f64; COND_CONF_BINS]; INLINE_DEPTHS_PADDED] {
        &self.cached_cond_table
    }

    #[inline]
    pub(super) fn cached_cond_bins_ref(&self) -> &[[u8; COND_CONF_BINS]; INLINE_DEPTHS_PADDED] {
        &self.cached_cond_bins
    }

    #[inline]
    pub(super) fn lane_factors_if_synced(
        &self,
        slot: usize,
        generation: i64,
    ) -> Option<&[f64; INLINE_DEPTHS_PADDED]> {
        self.slot_calibration(slot, generation)
            .filter(|entry| entry.synced_epoch == self.pop_epoch)
            .map(|entry| &entry.factors_inline)
    }

    #[inline]
    pub(super) fn compute_stale_slot_factors(
        &self,
        slot: usize,
        generation: i64,
    ) -> Option<[f64; INLINE_DEPTHS_PADDED]> {
        self.slot_calibration(slot, generation)
            .map(|entry| entry.compute_blended_inline(&self.cached_pop_factors))
    }

    #[inline]
    fn pop_factor_at(&self, depth: usize) -> f64 {
        if depth < INLINE_DEPTHS {
            self.cached_pop_factors[depth]
        } else {
            self.cached_pop_factors_tail
                .get(depth - INLINE_DEPTHS)
                .copied()
                .unwrap_or(1.0)
        }
    }

    #[inline]
    fn slot_calibration(&self, slot: usize, generation: i64) -> Option<&SlotCalibration> {
        if self.slots.is_empty() {
            return None;
        }
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == generation)
    }

    /// Blended calibration factor for `(slot, generation, depth)` matching
    /// `SplitDepthController`'s internal survival curve bit-for-bit.
    #[inline]
    pub(crate) fn lane_calibration_factor(
        &self,
        slot: usize,
        generation: i64,
        depth: usize,
    ) -> f64 {
        self.factor_for_slot(self.slot_calibration(slot, generation), depth)
    }

    /// Fill `out[0..out.len()]` with `self.lane_calibration_factor(slot, generation, d)`
    /// via a single `slot_calibration` lookup per lane.
    #[inline]
    pub(crate) fn fill_lane_calibration_factors(
        &self,
        slot: usize,
        generation: i64,
        out: &mut [f64],
    ) {
        let slot_cal = self.slot_calibration(slot, generation);
        let inline_n = out.len().min(INLINE_DEPTHS);
        match slot_cal {
            None => {
                out[..inline_n].copy_from_slice(&self.cached_pop_factors[..inline_n]);
                for (d, dst) in out.iter_mut().enumerate().skip(inline_n) {
                    *dst = self.pop_factor_at(d);
                }
            }
            Some(entry) if entry.synced_epoch == self.pop_epoch => {
                out[..inline_n].copy_from_slice(&entry.factors_inline[..inline_n]);
                for (d, dst) in out.iter_mut().enumerate().skip(inline_n) {
                    *dst = entry
                        .factors_tail
                        .get(d - INLINE_DEPTHS)
                        .copied()
                        .unwrap_or_else(|| self.pop_factor_at(d));
                }
            }
            Some(_) => {
                for (d, dst) in out.iter_mut().enumerate() {
                    *dst = self.factor_for_slot(slot_cal, d);
                }
            }
        }
    }

    #[inline]
    fn factor_for_slot(&self, slot_cal: Option<&SlotCalibration>, depth: usize) -> f64 {
        if let Some(entry) = slot_cal {
            if entry.synced_epoch == self.pop_epoch {
                if depth < INLINE_DEPTHS {
                    return entry.factors_inline[depth];
                }
                if let Some(&factor) = entry.factors_tail.get(depth - INLINE_DEPTHS) {
                    return factor;
                }
            } else if let Some(est) = entry.depth_at(depth) {
                if est.weight > 0.0 {
                    let pop_factor = self.pop_factor_at(depth);
                    let blended_actual = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
                    let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
                    if blended_predicted > 1e-6 {
                        return (blended_actual / blended_predicted)
                            .clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX);
                    }
                    return pop_factor;
                }
            }
        }
        self.pop_factor_at(depth)
    }

    #[inline]
    fn conditional_confidence_by_bin(&self, depth: usize, bin: usize) -> (f64, u8) {
        if depth < INLINE_DEPTHS {
            (
                self.cached_cond_table[depth][bin],
                self.cached_cond_bins[depth][bin],
            )
        } else if let Some(row) = self.cached_cond_table_tail.get(depth - INLINE_DEPTHS) {
            (
                row[bin],
                self.cached_cond_bins_tail[depth - INLINE_DEPTHS][bin],
            )
        } else {
            (CONF_PRIOR_INIT, CONF_PRIOR_INIT_BIN)
        }
    }

    /// Strictly `\mathcal{F}_{t-1}`-measurable conditional expected confidence
    /// `E[c_depth | bin(prev_step_conf)]` blended smoothly with the unconditional
    /// depth prior `mean_confidence(depth)` while the bin warms up.
    #[cfg(test)]
    #[inline]
    fn conditional_confidence(&self, depth: usize, prev_step_conf: f64) -> f64 {
        self.conditional_confidence_by_bin(depth, conf_bin(prev_step_conf))
            .0
    }

    #[cfg(test)]
    #[inline]
    fn calibration_factor(&self, slot: usize, generation: i64, depth: usize) -> f64 {
        self.factor_for_slot(self.slot_calibration(slot, generation), depth)
    }

    /// Estimated total round time (`draft + mid + verify(B, P) + host`) in microseconds.
    #[must_use]
    pub(crate) fn estimated_total_us(&self, batch: usize, packed: usize) -> f64 {
        let draft = self
            .draft_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(1_200.0, |t| t.mean_us);
        let bstats = self.batch_stats(batch);
        let mid = bstats
            .filter(|b| b.mid_us.samples > 0)
            .map_or(60.0, |b| b.mid_us.mean_us);
        let verify = Self::estimated_verify_us_from_stats(bstats, packed);
        let host = bstats
            .and_then(|b| b.host_us)
            .filter(|t| t.samples > 0)
            .map_or(0.0, |t| t.mean_us);
        (draft + mid + verify + host).max(1.0)
    }

    fn estimated_verify_us_from_stats(bstats: Option<&BatchStats>, packed: usize) -> f64 {
        if let Some(est) = bstats.and_then(|s| s.estimated_verify_us_monotonic(packed)) {
            return est;
        }
        // Cold-boot fallback before any verify timing exists: strictly monotone
        // in `packed` with a realistic DSV4.1 slope.
        4_000.0 + 400.0 * packed as f64
    }

    fn lambda_for(&self, batch: usize, lane_count: usize) -> f64 {
        if let Some(bstats) = self.batch_stats(batch) {
            if let Some(rate) = bstats.rate {
                let base = rate.rate();
                if lane_count > 0 && bstats.avg_lanes.samples > 0 {
                    let scale =
                        (lane_count as f64 / bstats.avg_lanes.mean_us.max(1.0)).clamp(0.25, 4.0);
                    return (base * scale).max(1e-6);
                }
                return base;
            }
        }
        // Conservative cold-start throughput prior (tok/us) scaled by active
        // lanes until the first steady round updates `rate`.
        let approx_tok = (lane_count as f64) * 3.5;
        let approx_us = 4_500.0 + 1_200.0 * (lane_count as f64);
        approx_tok / approx_us
    }

    fn best_rung_rate_in_batch(bstats: &BatchStats, candidates: &[&NamedSpecGraph]) -> f64 {
        candidates
            .iter()
            .filter_map(|c| bstats.rung(c.graph.packed)?.rate)
            .filter(|r| r.micros > 1.0)
            .map(|r| r.rate())
            .fold(0.0f64, f64::max)
    }

    fn effective_backoff_shift_in_rung(rung: Option<&RungStats>, best_rate: f64) -> u8 {
        let Some(r) = rung else {
            return 0;
        };
        if r.backoff == 0 || best_rate <= 0.0 {
            return 0;
        }
        if r.rate
            .filter(|rt| rt.micros > 1.0)
            .is_some_and(|rt| rt.rate() < SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate)
        {
            r.backoff.min(SPLIT_MAX_REFRESH_BACKOFF_SHIFT)
        } else {
            0
        }
    }

    /// Stateful wrapper around [`Self::choose_verify_graph`] for live narrow
    /// and TP4 split execution that periodically refreshes the stalest eligible
    /// rung BEFORE inspecting round `t`'s draft confidences (strictly
    /// `\mathcal{F}_{t-1}`-measurable, matching `DpEpSplitWorldController`).
    #[must_use]
    pub(crate) fn choose_verify_graph_scheduled(
        &mut self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
    ) -> SplitVerifyChoice {
        let lane_count = lanes.len();
        if candidates.len() > 1 && lane_count > 0 {
            let sa_tail_start = candidates_sa_tail_start(candidates, lanes);
            let total_ceiling = if sa_tail_start != usize::MAX {
                lanes
                    .iter()
                    .fold(0usize, |acc, l| acc.saturating_add(l.ceiling.max(1)))
            } else {
                clamped_total_ceiling(lanes)
            };
            let all_measured = self.batch_stats(batch).is_some_and(|bstats| {
                candidates.iter().enumerate().all(|(index, cand)| {
                    let prev_covers =
                        index > 0 && candidates[index - 1].graph.packed >= total_ceiling;
                    prev_covers
                        || bstats
                            .rung(cand.graph.packed)
                            .is_some_and(|r| r.verify_us.samples >= SPLIT_COST_PROBE_SAMPLES)
                })
            });
            if all_measured && total_ceiling > candidates[0].graph.packed {
                let stalest_due = {
                    let bstats = self.batch_stats_or_insert_mut(batch);
                    bstats.steps_since_refresh = bstats.steps_since_refresh.saturating_add(1);
                    if bstats.steps_since_refresh >= SPLIT_REFRESH_INTERVAL_STEPS {
                        bstats.steps_since_refresh = 0;
                        let now_step = bstats.batch_steps.saturating_add(1);
                        let best_rate = Self::best_rung_rate_in_batch(bstats, candidates);
                        let mut stalest: Option<(usize, u64, usize)> = None;
                        for (index, cand) in candidates.iter().enumerate() {
                            let prev_covers_ceiling =
                                index > 0 && candidates[index - 1].graph.packed >= total_ceiling;
                            if prev_covers_ceiling {
                                break;
                            }
                            let p = cand.graph.packed;
                            let rung = bstats.rung(p);
                            let last = rung.map_or(0, |r| r.last_step);
                            let age = now_step.saturating_sub(last);
                            let interval = SPLIT_REFRESH_INTERVAL_STEPS
                                << Self::effective_backoff_shift_in_rung(rung, best_rate);
                            if age >= interval
                                && stalest.is_none_or(|(_, bl, bp)| {
                                    (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                                })
                            {
                                stalest = Some((index, last, p));
                            }
                        }
                        if let Some((_, _, packed)) = stalest {
                            bstats.pending_refresh = Some(packed);
                        }
                        stalest
                    } else {
                        None
                    }
                };
                if let Some((index, _, packed)) = stalest_due {
                    let sa_tail_start = candidates_sa_tail_start(candidates, lanes);
                    return SplitVerifyChoice {
                        index,
                        packed,
                        expected_emitted: self.expected_emitted_single_budget_with_sa_tail(
                            lanes,
                            packed,
                            sa_tail_start,
                        ),
                        estimated_us: self.estimated_total_us(batch, packed),
                        reason: SplitVerifyReason::CostCalibration,
                    };
                }
            }
        }
        self.choose_verify_graph(batch, lanes, candidates)
    }

    /// Measured total round duration (`draft + mid + verify + host`) in
    /// microseconds when `(batch, packed)` has at least one steady sample, or
    /// `None` if unmeasured.
    #[must_use]
    pub(crate) fn measured_total_us(&self, batch: usize, packed: usize) -> Option<f64> {
        let bstats = self.batch_stats(batch)?;
        let verify_us = bstats.monotonic_measured_verify_us(packed)?;
        let draft = self.draft_us.get(&batch).map_or(0.0, |t| t.mean_us);
        let mid = bstats.mid_us.mean_us;
        let host = bstats.host_us.map_or(0.0, |t| t.mean_us);
        Some((draft + mid + verify_us + host).max(1.0))
    }

    /// Strictly causal (`\mathcal{F}_{P_u}`-measurable), online-calibrated
    /// verifier selection for a `HeteroSplit` wave, maximizing expected
    /// committed tokens per wave makespan `max(verify_wave_us(v), prefill_wave_us)`
    /// over eligible `candidates` (sorted ascending by `graph.packed`, capped at
    /// `MAX_DP_EP_SPLIT_RUNGS`).
    ///
    /// Every stopping or probing decision at rung `P_u` inspects solely
    /// `expected_at[u]` and `delta_e(u -> v)` from
    /// [`Self::causal_rung_matrix_with_floor`], preserving exact speculative
    /// rejection-sampling filtration measurability at every temperature `T >= 0`
    /// while harvesting free drafts hidden behind long sibling prefills and
    /// capping oversized verifiers behind short sibling prefills.
    #[must_use]
    pub(crate) fn choose_hetero_verify_graph_causal(
        &self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        prefill_wave_us: Option<f64>,
        verify_wave_us_for: impl Fn(&NamedSpecGraph) -> Option<f64>,
    ) -> SplitVerifyChoice {
        use super::dp_ep_split_depth::{pair_index, MAX_DP_EP_SPLIT_RUNGS};

        debug_assert!(!candidates.is_empty());
        let rung_count = candidates.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let lane_count = lanes.len();
        let sa_tail_start = candidates_sa_tail_start(&candidates[..rung_count], lanes);
        if rung_count == 1 || lane_count == 0 {
            let p = candidates[0].graph.packed;
            let expected =
                self.expected_emitted_single_budget_with_sa_tail(lanes, p, sa_tail_start);
            let est = verify_wave_us_for(candidates[0])
                .filter(|&us| us.is_finite() && us > 0.0)
                .unwrap_or_else(|| self.estimated_total_us(batch, p));
            return SplitVerifyChoice {
                index: 0,
                packed: p,
                expected_emitted: expected,
                estimated_us: est,
                reason: SplitVerifyReason::SingleCandidate,
            };
        }

        let total_ceiling = if sa_tail_start != usize::MAX {
            lanes
                .iter()
                .fold(0usize, |acc, l| acc.saturating_add(l.ceiling.max(1)))
        } else {
            clamped_total_ceiling(lanes)
        };
        if total_ceiling <= candidates[0].graph.packed {
            let p = candidates[0].graph.packed;
            let expected =
                self.expected_emitted_single_budget_with_sa_tail(lanes, p, sa_tail_start);
            let est = verify_wave_us_for(candidates[0])
                .filter(|&us| us.is_finite() && us > 0.0)
                .unwrap_or_else(|| self.estimated_total_us(batch, p));
            return SplitVerifyChoice {
                index: 0,
                packed: p,
                expected_emitted: expected,
                estimated_us: est,
                reason: SplitVerifyReason::CeilingCap,
            };
        }

        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        for (idx, cand) in candidates.iter().take(rung_count).enumerate() {
            packeds[idx] = cand.graph.packed;
        }
        // Exclude strictly ceiling-dominated wider rungs (any rung past the first
        // `packeds[i] >= total_ceiling`) so neither matrix construction nor
        // `cal_indices` can be polluted by an earlier measured wider cliff (e.g.
        // SA-16 `512` on a pure-DSpark wave whose `total_ceiling == 192`).
        let eff_rungs = (0..rung_count)
            .find(|&i| packeds[i] >= total_ceiling)
            .map_or(rung_count, |i| i + 1);
        let (expected_at, delta_e) = self.causal_rung_matrix_with_sa_tail(
            lanes,
            &packeds[..eff_rungs],
            Some(0),
            sa_tail_start,
        );

        let sa_dspark_cap =
            hetero_chain::hetero_candidates_dspark_cap(batch, &candidates[..rung_count]);
        let is_sa_extended_rung = |idx: usize| sa_dspark_cap.is_some_and(|cap| packeds[idx] > cap);

        let cold_causal_step = |start_u: usize, limit_rungs: usize| -> usize {
            let mut u = start_u;
            while u + 1 < limit_rungs && packeds[u] < total_ceiling {
                let p_u = packeds[u].min(total_ceiling);
                let p_next = if is_sa_extended_rung(u + 1) {
                    packeds[u + 1]
                } else {
                    packeds[u + 1].min(total_ceiling)
                };
                let added = p_next.saturating_sub(p_u);
                if added == 0 {
                    break;
                }
                let marginal = delta_e[pair_index(u, u + 1)] / (added as f64);
                if marginal >= HETERO_COLD_USEFUL_SURVIVAL_THRESHOLD {
                    u += 1;
                } else {
                    break;
                }
            }
            u
        };

        let make_choice = |idx: usize, reason: SplitVerifyReason, est_override: Option<f64>| {
            let p = packeds[idx];
            let est = est_override
                .or_else(|| {
                    verify_wave_us_for(candidates[idx]).filter(|&us| us.is_finite() && us > 0.0)
                })
                .unwrap_or_else(|| self.estimated_total_us(batch, p));
            SplitVerifyChoice {
                index: idx,
                packed: p,
                expected_emitted: expected_at[idx],
                estimated_us: est,
                reason,
            }
        };

        let Some(prefill_us) = prefill_wave_us.filter(|&us| us.is_finite() && us > 0.0) else {
            let u = cold_causal_step(0, eff_rungs);
            return make_choice(u, SplitVerifyReason::CostCalibration, None);
        };

        let mut measured_us = [None::<f64>; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_indices = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_len = 0usize;
        for idx in 0..eff_rungs {
            if let Some(us) =
                verify_wave_us_for(candidates[idx]).filter(|&us| us.is_finite() && us > 0.0)
            {
                measured_us[idx] = Some(us);
                cal_indices[cal_len] = idx;
                cal_len += 1;
            }
        }
        if cal_len == 0 {
            let u = cold_causal_step(0, eff_rungs);
            return make_choice(u, SplitVerifyReason::CostCalibration, None);
        }

        // If the narrowest measured rung is not index 0 and either stretches past
        // `prefill_us` or carries SA-extended EP coupling, probe a narrower
        // unmeasured base rung when cold marginal survival stops below it instead
        // of remaining trapped on the wide measured rung forever.
        let first_cal = cal_indices[0];
        if first_cal > 0
            && (measured_us[first_cal].unwrap() > prefill_us || is_sa_extended_rung(first_cal))
        {
            let probe = cold_causal_step(0, first_cal + 1);
            if probe < first_cal {
                return make_choice(probe, SplitVerifyReason::CostCalibration, None);
            }
        }

        let mut chosen_pos = 0usize;
        while chosen_pos < cal_len {
            let u = cal_indices[chosen_pos];
            if chosen_pos + 1 >= cal_len || packeds[u] >= total_ceiling {
                break;
            }
            let verify_u = measured_us[u].unwrap();
            let m_u = verify_u.max(prefill_us);
            let e_u = expected_at[u];
            let mut upgrade = false;
            for &v in &cal_indices[(chosen_pos + 1)..cal_len] {
                let verify_v = measured_us[v].unwrap();
                let m_v = hetero_chain::hetero_effective_makespan_us(
                    packeds[u],
                    verify_u,
                    packeds[v],
                    verify_v,
                    prefill_us,
                    m_u,
                    is_sa_extended_rung(v),
                );
                let gain = delta_e[pair_index(u, v)];
                let improves = if m_v <= m_u {
                    gain > f64::EPSILON
                } else {
                    gain * m_u > e_u * (m_v - m_u)
                };
                if improves {
                    upgrade = true;
                    break;
                }
            }
            if upgrade {
                // Calibrate the immediate unmeasured rung `u + 1` rather than
                // leapfrogging a measurement gap straight to a wider cliff rung.
                let next_cal = cal_indices[chosen_pos + 1];
                if next_cal > u + 1 && delta_e[pair_index(u, u + 1)] > f64::EPSILON {
                    return make_choice(u + 1, SplitVerifyReason::CostCalibration, None);
                }
                chosen_pos += 1;
            } else {
                break;
            }
        }

        let u = cal_indices[chosen_pos];
        let verify_u = measured_us[u].unwrap();
        if packeds[u] < total_ceiling {
            if verify_u < prefill_us {
                let e_u = expected_at[u];
                for probe in (u + 1)..eff_rungs {
                    if measured_us[probe].is_some() || packeds[probe - 1] >= total_ceiling {
                        continue;
                    }
                    let gain = delta_e[pair_index(u, probe)];
                    let should_probe = if is_sa_extended_rung(probe) {
                        hetero_chain::hetero_unmeasured_sa_probe_improves(
                            packeds[u],
                            verify_u,
                            packeds[probe],
                            prefill_us,
                            e_u,
                            gain,
                        )
                    } else {
                        gain > f64::EPSILON
                    };
                    if should_probe {
                        return make_choice(probe, SplitVerifyReason::CostCalibration, None);
                    }
                }
            } else if u + 1 < eff_rungs && measured_us[u + 1].is_none() {
                let p_u = packeds[u].min(total_ceiling);
                let p_next = if is_sa_extended_rung(u + 1) {
                    packeds[u + 1]
                } else {
                    packeds[u + 1].min(total_ceiling)
                };
                let added = p_next.saturating_sub(p_u);
                if added > 0
                    && delta_e[pair_index(u, u + 1)] / (added as f64)
                        >= HETERO_COLD_USEFUL_SURVIVAL_THRESHOLD
                {
                    return make_choice(u + 1, SplitVerifyReason::CostCalibration, None);
                }
            }
        }
        let reason = if total_ceiling <= packeds[u] && u + 1 < rung_count {
            SplitVerifyReason::CeilingCap
        } else {
            SplitVerifyReason::Dinkelbach
        };
        make_choice(u, reason, Some(verify_u.max(prefill_us)))
    }

    /// Makespan-aware fallback for `HeteroSplit` when `proposal_confidence` is
    /// unavailable (`!have_confidence` and `candidates.len() > 1`): picks the
    /// widest measured verifier hidden behind `prefill_wave_us`, or the
    /// narrowest measured verifier when all stretch past a short prefill,
    /// falling back to the widest candidate under `verify_budget` when
    /// unmeasured.
    #[must_use]
    pub(crate) fn choose_hetero_verify_graph_no_confidence(
        &self,
        batch: usize,
        candidates: &[&NamedSpecGraph],
        prefill_wave_us: Option<f64>,
        verify_wave_us_for: impl Fn(&NamedSpecGraph) -> Option<f64>,
    ) -> SplitVerifyChoice {
        debug_assert!(!candidates.is_empty());
        // Without confidence/SA evidence, cap fallback selection at the widest
        // base DSpark rung (`<= batch * (prop_depth + 1)`), or at the narrowest
        // legal rung (`1`) if every candidate already exceeds `cap`, so
        // SA-extended cliff rungs are never launched blindly. Non-SA packages
        // keep all candidates.
        let effective_len = hetero_chain::hetero_candidates_dspark_cap(batch, candidates).map_or(
            candidates.len(),
            |cap| {
                candidates
                    .iter()
                    .rposition(|c| c.graph.packed <= cap)
                    .map_or(1, |last_base| last_base + 1)
            },
        );
        let eval_cands = &candidates[..effective_len];
        let mut chosen_idx = eval_cands.len().saturating_sub(1);
        if let Some(pf) = prefill_wave_us.filter(|&us| us.is_finite() && us > 0.0) {
            let mut widest_hidden: Option<usize> = None;
            let mut narrowest_measured: Option<usize> = None;
            for (idx, cand) in eval_cands.iter().enumerate() {
                if let Some(us) = verify_wave_us_for(cand).filter(|&u| u.is_finite() && u > 0.0) {
                    if narrowest_measured.is_none() {
                        narrowest_measured = Some(idx);
                    }
                    if us <= pf {
                        widest_hidden = Some(idx);
                    }
                }
            }
            if let Some(idx) = widest_hidden.or(narrowest_measured) {
                chosen_idx = idx;
            }
        }
        let chosen = candidates[chosen_idx];
        let est = verify_wave_us_for(chosen)
            .filter(|&us| us.is_finite() && us > 0.0)
            .unwrap_or_else(|| self.estimated_total_us(batch, chosen.graph.packed));
        SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen.graph.packed,
            expected_emitted: 0.0,
            estimated_us: est,
            reason: if candidates.len() <= 1 {
                SplitVerifyReason::SingleCandidate
            } else {
                SplitVerifyReason::WorldElected
            },
        }
    }

    #[inline]
    /// Choose the phase-2 `packed-verify` graph from round `t`'s own
    /// `proposal_confidence`.
    ///
    /// `candidates` must be non-empty, sorted ascending by `graph.packed`, and
    /// every entry must satisfy `graph.packed >= lanes.len()`.
    #[must_use]
    pub(crate) fn choose_verify_graph(
        &self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
    ) -> SplitVerifyChoice {
        debug_assert!(!candidates.is_empty());
        let lane_count = lanes.len();
        let sa_tail_start = candidates_sa_tail_start(candidates, lanes);
        if candidates.len() == 1 || lane_count == 0 {
            let packed = candidates[0].graph.packed;
            let expected =
                self.expected_emitted_single_budget_with_sa_tail(lanes, packed, sa_tail_start);
            return SplitVerifyChoice {
                index: 0,
                packed,
                expected_emitted: expected,
                estimated_us: self.estimated_total_us(batch, packed),
                reason: SplitVerifyReason::SingleCandidate,
            };
        }

        let total_ceiling = if sa_tail_start != usize::MAX {
            lanes
                .iter()
                .fold(0usize, |acc, l| acc.saturating_add(l.ceiling.max(1)))
        } else {
            clamped_total_ceiling(lanes)
        };

        // Cost calibration: probe any unmeasured rung that can actually absorb
        // tokens under this wave's combined ceiling (or the narrowest rung that
        // covers the whole ceiling), widest unmeasured rung first (matching
        // `DpEpSplitWorldController`) so `lambda` and deep-draft population
        // survival (`d = 0..6`) calibrate immediately instead of anchoring on
        // the narrowest rung. Depends only on sample counts and host ceilings.
        let bstats = self.batch_stats(batch);
        for (index, cand) in candidates.iter().enumerate().rev() {
            let p = cand.graph.packed;
            let samples = bstats
                .and_then(|b| b.rung(p))
                .map_or(0, |r| r.verify_us.samples);
            if samples >= SPLIT_COST_PROBE_SAMPLES {
                continue;
            }
            let prev_covers_ceiling =
                index > 0 && candidates[index - 1].graph.packed >= total_ceiling;
            if !prev_covers_ceiling {
                return SplitVerifyChoice {
                    index,
                    packed: p,
                    expected_emitted: self.expected_emitted_single_budget_with_sa_tail(
                        lanes,
                        p,
                        sa_tail_start,
                    ),
                    estimated_us: self.estimated_total_us(batch, p),
                    reason: SplitVerifyReason::CostCalibration,
                };
            }
        }

        // If every lane has ceiling == 1 (only pending tokens left), immediately
        // pick the narrowest candidate covering `lane_count`.
        if total_ceiling <= candidates[0].graph.packed {
            let p = candidates[0].graph.packed;
            return SplitVerifyChoice {
                index: 0,
                packed: p,
                expected_emitted: self.expected_emitted_single_budget_with_sa_tail(
                    lanes,
                    p,
                    sa_tail_start,
                ),
                estimated_us: self.estimated_total_us(batch, p),
                reason: SplitVerifyReason::CeilingCap,
            };
        }

        // Exact causal Dinkelbach stopping rule across ascending verify rungs.
        // At rung `u`, we advance the true GPU-allocator frontier only up to
        // `P_u` and inspect only each lane's immediate causal frontier
        // confidence `confidence[lengths[i] - 1]` (never any deeper un-admitted
        // confidence `d >= lengths[i]`).
        let lambda = self.lambda_for(batch, lane_count);
        let (chosen_index, expected_emitted, chosen_us) = self
            .choose_causal_stopping_rung_with_cost(batch, lanes, candidates, total_ceiling, lambda);

        let chosen_p = candidates[chosen_index].graph.packed;
        let reason = if total_ceiling <= chosen_p && chosen_index + 1 < candidates.len() {
            SplitVerifyReason::CeilingCap
        } else {
            SplitVerifyReason::Dinkelbach
        };

        SplitVerifyChoice {
            index: chosen_index,
            packed: chosen_p,
            expected_emitted,
            estimated_us: chosen_us,
            reason,
        }
    }

    #[cfg(test)]
    fn choose_causal_stopping_rung(
        &self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        total_ceiling: usize,
        lambda: f64,
    ) -> (usize, f64) {
        let (chosen_u, expected_real, _) = self.choose_causal_stopping_rung_with_cost(
            batch,
            lanes,
            candidates,
            total_ceiling,
            lambda,
        );
        (chosen_u, expected_real)
    }

    fn choose_causal_stopping_rung_with_cost(
        &self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        total_ceiling: usize,
        lambda: f64,
    ) -> (usize, f64, f64) {
        let draft = self
            .draft_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(1_200.0, |t| t.mean_us);
        let bstats = self.batch_stats(batch);
        let mid = bstats
            .filter(|b| b.mid_us.samples > 0)
            .map_or(60.0, |b| b.mid_us.mean_us);
        let host = bstats
            .and_then(|b| b.host_us)
            .filter(|t| t.samples > 0)
            .map_or(0.0, |t| t.mean_us);
        let draft_mid = draft + mid;
        let mut cand_us_stack = [0.0f64; 16];
        let mut cand_us_heap: Vec<f64> = Vec::new();
        let cand_us: &mut [f64] = if candidates.len() <= cand_us_stack.len() {
            &mut cand_us_stack[..candidates.len()]
        } else {
            cand_us_heap.resize(candidates.len(), 0.0);
            &mut cand_us_heap
        };
        for (dst, cand) in cand_us.iter_mut().zip(candidates) {
            let verify = Self::estimated_verify_us_from_stats(bstats, cand.graph.packed);
            *dst = ((draft_mid + verify) + host).max(1.0);
        }

        let sa_tail_start = candidates_sa_tail_start(candidates, lanes);
        let (chosen_u, expected_real) = if lanes.len() == 1 {
            self.walk_rungs_single_lane(
                &lanes[0],
                candidates,
                cand_us,
                total_ceiling,
                lambda,
                sa_tail_start,
            )
        } else {
            winner_tree::walk_rungs_fast(
                self,
                lanes,
                candidates,
                cand_us,
                total_ceiling,
                lambda,
                sa_tail_start,
            )
            .unwrap_or_else(|| {
                self.walk_rungs_general(
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                )
            })
        };
        (chosen_u, expected_real, cand_us[chosen_u])
    }

    // At one lane there is no competing frontier: advance straight in registers
    // with zero heap setup, zero stack arrays, and zero divisions.
    #[inline(never)]
    fn walk_rungs_single_lane(
        &self,
        lane: &SplitLaneInput<'_>,
        candidates: &[&NamedSpecGraph],
        cand_us: &[f64],
        total_ceiling: usize,
        lambda: f64,
        sa_tail_start: usize,
    ) -> (usize, f64) {
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let max_drafts = ceiling - 1;
        let slot_cal = self.slot_calibration(lane.slot, lane.generation);

        let mut has_real = max_drafts > 0;
        let mut real_prob = 0.0f64;
        let mut real_bin = 0u8;
        let mut real_d = 0usize;
        if has_real {
            let c0 = sanitized_conf(lane.confidence[0]);
            real_prob = c0;
            real_bin = conf_bin(c0) as u8;
        }

        let mut p_real = 1usize;
        let mut expected_real = 1.0f64;
        let mut prev_cal = 1.0f64;
        let mut chosen_u = 0usize;
        let max_p_tail = candidates
            .last()
            .map_or(1, |c| c.graph.packed)
            .min(total_ceiling);

        for u in 0..candidates.len() {
            let p_u = candidates[u].graph.packed;
            while p_real < p_u && has_real {
                let cal = if real_d < sa_tail_start {
                    let factor = self.factor_for_slot(slot_cal, real_d);
                    fast_min_cal(prev_cal, real_prob * factor)
                } else {
                    fast_min_cal(prev_cal, prev_cal * sanitized_conf(lane.confidence[real_d]))
                };
                prev_cal = cal;
                expected_real += cal;
                p_real += 1;

                let next_d = real_d + 1;
                if next_d < max_drafts {
                    let step_conf = sanitized_conf(lane.confidence[next_d]);
                    real_prob *= step_conf;
                    real_bin = conf_bin(step_conf) as u8;
                    real_d = next_d;
                } else {
                    has_real = false;
                }
            }
            chosen_u = u;

            if u + 1 >= candidates.len() || p_u >= total_ceiling {
                break;
            }

            let t_u = cand_us[u];
            let mut v_cal = prev_cal;
            let mut l_prob = real_prob;
            let mut l_bin = real_bin;
            let mut l_d = real_d;
            let mut has_look = has_real;
            let mut p_cur = p_u;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            let mut upgrade = false;

            while p_cur < max_p_tail && has_look {
                let cal = if l_d < sa_tail_start {
                    let factor = self.factor_for_slot(slot_cal, l_d);
                    fast_min_cal(v_cal, l_prob * factor)
                } else {
                    fast_min_cal(v_cal, v_cal * sanitized_conf(lane.confidence[l_d]))
                };
                v_cal = cal;
                delta_e += cal;
                p_cur += 1;

                let next_d = l_d + 1;
                if next_d < max_drafts {
                    let step_conf = if next_d >= sa_tail_start {
                        sanitized_conf(lane.confidence[next_d])
                    } else {
                        let (c, next_bin) =
                            self.conditional_confidence_by_bin(next_d, usize::from(l_bin));
                        l_bin = next_bin;
                        c
                    };
                    l_prob *= step_conf;
                    l_d = next_d;
                } else {
                    has_look = false;
                }

                while next_idx < candidates.len()
                    && (p_cur == candidates[next_idx].graph.packed || p_cur == max_p_tail)
                {
                    let t_v = cand_us[next_idx];
                    if delta_e - lambda * (t_v - t_u) > 0.0 {
                        upgrade = true;
                        break;
                    }
                    if candidates[next_idx].graph.packed <= p_cur {
                        next_idx += 1;
                    } else {
                        break;
                    }
                }
                if upgrade {
                    break;
                }
            }
            if !upgrade {
                break;
            }
        }

        (chosen_u, expected_real)
    }

    #[inline(always)]
    fn advance_frontier_entry(
        &self,
        slot_cal: Option<&SlotCalibration>,
        winner: FrontierEntry,
        next_len: usize,
        step_conf: f64,
        sa_tail_start: usize,
        has_sa: bool,
    ) -> FrontierEntry {
        let next_d = next_len - 1;
        let next_prob = winner.prob * step_conf;
        let next_cal = if next_d < sa_tail_start {
            fast_min_cal(
                winner.cal,
                next_prob * self.factor_for_slot(slot_cal, next_d),
            )
        } else {
            fast_min_cal(winner.cal, winner.cal * step_conf)
        };
        let key_val = if has_sa {
            if next_cal > 0.0 {
                next_cal
            } else {
                0.0
            }
        } else {
            next_prob
        };
        FrontierEntry {
            bits: ordered_f64_bits(key_val),
            len: next_len,
            slot: winner.slot,
            lane: winner.lane,
            prob: next_prob,
            cal: next_cal,
        }
    }

    #[inline(never)]
    fn walk_rungs_general(
        &self,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        cand_us: &[f64],
        total_ceiling: usize,
        lambda: f64,
        sa_tail_start: usize,
    ) -> (usize, f64) {
        let lane_count = lanes.len();
        let has_sa = sa_tail_start < usize::MAX;
        let mut ceilings = vec![1usize; lane_count];
        let mut real_bins = vec![0u8; lane_count];
        let mut look_bins = vec![0u8; lane_count];
        let mut slot_cals: Vec<Option<&SlotCalibration>> = vec![None; lane_count];
        let mut real_heap = vec![FrontierEntry::ZERO; lane_count];
        let mut look_heap = vec![FrontierEntry::ZERO; lane_count];

        let has_slots = !self.slots.is_empty();
        let mut real_len = 0usize;
        for (i, lane) in lanes.iter().enumerate() {
            let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            let ceiling = lane.ceiling.clamp(1, max_avail + 1);
            ceilings[i] = ceiling;
            if has_slots {
                slot_cals[i] = self.slot_calibration(lane.slot, lane.generation);
            }
            if 1 < ceiling {
                let c0 = sanitized_conf(lane.confidence[0]);
                real_bins[i] = conf_bin(c0) as u8;
                let cal0 = if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * self.factor_for_slot(slot_cals[i], 0))
                } else {
                    c0
                };
                let key0 = if has_sa {
                    if cal0 > 0.0 {
                        cal0
                    } else {
                        0.0
                    }
                } else {
                    c0
                };
                real_heap[real_len] = FrontierEntry {
                    bits: ordered_f64_bits(key0),
                    len: 1,
                    slot: lane.slot,
                    lane: i,
                    prob: c0,
                    cal: cal0,
                };
                real_len += 1;
            }
        }
        heap_build(&mut real_heap, real_len);

        let mut p_real = lane_count;
        let mut expected_real = lane_count as f64;
        let mut chosen_u = 0usize;
        let max_p_tail = candidates
            .last()
            .map_or(lane_count, |c| c.graph.packed)
            .min(total_ceiling);

        for u in 0..candidates.len() {
            let p_u = candidates[u].graph.packed;
            while p_real < p_u && real_len > 0 {
                let winner = real_heap[0];
                let i = winner.lane;
                expected_real += winner.cal;
                p_real += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    let step_conf = sanitized_conf(lanes[i].confidence[next_len - 1]);
                    real_bins[i] = conf_bin(step_conf) as u8;
                    real_heap[0] = self.advance_frontier_entry(
                        slot_cals[i],
                        winner,
                        next_len,
                        step_conf,
                        sa_tail_start,
                        has_sa,
                    );
                    heap_sift_down(&mut real_heap, real_len, 0);
                } else {
                    real_len -= 1;
                    if real_len > 0 {
                        real_heap[0] = real_heap[real_len];
                        heap_sift_down(&mut real_heap, real_len, 0);
                    }
                }
            }
            chosen_u = u;

            if u + 1 >= candidates.len() || p_u >= total_ceiling {
                break;
            }

            let t_u = cand_us[u];
            look_bins.copy_from_slice(&real_bins);
            let mut look_len = real_len;
            look_heap[..look_len].copy_from_slice(&real_heap[..look_len]);

            let mut p_cur = p_u;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            let mut upgrade = false;

            while p_cur < max_p_tail && look_len > 0 {
                let winner = look_heap[0];
                let i = winner.lane;
                delta_e += winner.cal;
                p_cur += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    let next_d = next_len - 1;
                    let step_conf = if next_d >= sa_tail_start {
                        sanitized_conf(lanes[i].confidence[next_d])
                    } else {
                        let (c, next_bin) =
                            self.conditional_confidence_by_bin(next_d, usize::from(look_bins[i]));
                        look_bins[i] = next_bin;
                        c
                    };
                    look_heap[0] = self.advance_frontier_entry(
                        slot_cals[i],
                        winner,
                        next_len,
                        step_conf,
                        sa_tail_start,
                        has_sa,
                    );
                    heap_sift_down(&mut look_heap, look_len, 0);
                } else {
                    look_len -= 1;
                    if look_len > 0 {
                        look_heap[0] = look_heap[look_len];
                        heap_sift_down(&mut look_heap, look_len, 0);
                    }
                }

                while next_idx < candidates.len()
                    && (p_cur == candidates[next_idx].graph.packed || p_cur == max_p_tail)
                {
                    let t_v = cand_us[next_idx];
                    if delta_e - lambda * (t_v - t_u) > 0.0 {
                        upgrade = true;
                        break;
                    }
                    if candidates[next_idx].graph.packed <= p_cur {
                        next_idx += 1;
                    } else {
                        break;
                    }
                }
                if upgrade {
                    break;
                }
            }
            if !upgrade {
                break;
            }
        }

        (chosen_u, expected_real)
    }

    /// Compute this rank's exact causal expected-token vector `expected_at[u]`
    /// and strictly-causal upper-triangular marginal token-gain matrix
    /// `delta_e[pair_index(u, v)]` (`u < v`) across ascending verifier capacities
    /// `packeds` for lockstep DP-EP midpoint election.
    ///
    /// At every rung `u`, `delta_e(u -> v)` inspects ONLY this rank's already-
    /// admitted prefix state at `packeds[u]` and each lane's immediate causal
    /// frontier confidence `confidence[L_i - 1]`, using strictly historical
    /// conditional transitions `E[c_d | bin(c_{d-1})]` (blended toward
    /// `mean_confidence(d)` while cold) for all deeper un-admitted steps. Below the rank's
    /// floor (one pending row per lane plus one draft row per lane legally
    /// allowed to draft), the world election skips non-final rungs. We skip
    /// their lookahead but still advance the exact prefix for `expected_at[u]`.
    #[must_use]
    pub(crate) fn causal_rung_matrix(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
    ) -> (
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
    ) {
        self.causal_rung_matrix_with_floor(lanes, packeds, None)
    }

    pub(crate) fn causal_rung_matrix_with_floor(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_override: Option<usize>,
    ) -> (
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
    ) {
        self.causal_rung_matrix_with_sa_tail(lanes, packeds, min_lookahead_override, usize::MAX)
    }

    pub(crate) fn causal_rung_matrix_with_sa_tail(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_override: Option<usize>,
        sa_tail_start: usize,
    ) -> (
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
    ) {
        if lanes.is_empty() || packeds.is_empty() {
            return (
                [0.0; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
                [0.0; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
            );
        }
        if lanes.len() == 1 {
            return self.causal_rung_matrix_single_lane(
                &lanes[0],
                packeds,
                min_lookahead_override,
                sa_tail_start,
            );
        }
        winner_tree::causal_rung_matrix_fast(
            self,
            lanes,
            packeds,
            min_lookahead_override,
            sa_tail_start,
        )
        .unwrap_or_else(|| {
            self.causal_rung_matrix_general(lanes, packeds, min_lookahead_override, sa_tail_start)
        })
    }

    #[inline(never)]
    fn causal_rung_matrix_single_lane(
        &self,
        lane: &SplitLaneInput<'_>,
        packeds: &[usize],
        min_lookahead_override: Option<usize>,
        sa_tail_start: usize,
    ) -> (
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
    ) {
        use super::dp_ep_split_depth::{pair_index, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS};
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);

        let local_floor =
            min_lookahead_override.unwrap_or_else(|| 1 + usize::from(lane.ceiling > 1));
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let max_drafts = ceiling - 1;
        let slot_cal = self.slot_calibration(lane.slot, lane.generation);

        let mut has_real = max_drafts > 0;
        let mut real_prob = 0.0f64;
        let mut real_bin = 0u8;
        let mut real_d = 0usize;
        if has_real {
            let c0 = sanitized_conf(lane.confidence[0]);
            real_prob = c0;
            real_bin = conf_bin(c0) as u8;
        }

        let mut p_real = 1usize;
        let mut expected_real = 1.0f64;
        let mut prev_cal = 1.0f64;
        let max_p_tail = packeds[rung_count - 1].min(ceiling);

        for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
            while p_real < p_u && has_real {
                let cal = if real_d < sa_tail_start {
                    let factor = self.factor_for_slot(slot_cal, real_d);
                    fast_min_cal(prev_cal, real_prob * factor)
                } else {
                    fast_min_cal(prev_cal, prev_cal * sanitized_conf(lane.confidence[real_d]))
                };
                prev_cal = cal;
                expected_real += cal;
                p_real += 1;

                let next_d = real_d + 1;
                if next_d < max_drafts {
                    let step_conf = sanitized_conf(lane.confidence[next_d]);
                    real_prob *= step_conf;
                    real_bin = conf_bin(step_conf) as u8;
                    real_d = next_d;
                } else {
                    has_real = false;
                }
            }
            expected_at[u] = expected_real;

            if u + 1 >= rung_count || p_real >= max_p_tail || !has_real || p_u < local_floor {
                continue;
            }

            let mut v_cal = prev_cal;
            let mut l_prob = real_prob;
            let mut l_bin = real_bin;
            let mut l_d = real_d;
            let mut has_look = true;
            let mut p_cur = p_real;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            while next_idx < rung_count && packeds[next_idx] <= p_cur {
                delta_e_mat[pair_index(u, next_idx)] = 0.0;
                next_idx += 1;
            }

            while p_cur < max_p_tail && next_idx < rung_count && has_look {
                let cal = if l_d < sa_tail_start {
                    let factor = self.factor_for_slot(slot_cal, l_d);
                    fast_min_cal(v_cal, l_prob * factor)
                } else {
                    fast_min_cal(v_cal, v_cal * sanitized_conf(lane.confidence[l_d]))
                };
                v_cal = cal;
                delta_e += cal;
                p_cur += 1;

                let next_d = l_d + 1;
                if next_d < max_drafts {
                    let step_conf = if next_d >= sa_tail_start {
                        sanitized_conf(lane.confidence[next_d])
                    } else {
                        let (c, next_bin) =
                            self.conditional_confidence_by_bin(next_d, usize::from(l_bin));
                        l_bin = next_bin;
                        c
                    };
                    l_prob *= step_conf;
                    l_d = next_d;
                } else {
                    has_look = false;
                }

                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
            }
            while next_idx < rung_count {
                delta_e_mat[pair_index(u, next_idx)] = delta_e;
                next_idx += 1;
            }
        }

        (expected_at, delta_e_mat)
    }

    #[inline(never)]
    fn causal_rung_matrix_general(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_override: Option<usize>,
        sa_tail_start: usize,
    ) -> (
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        [f64; super::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
    ) {
        use super::dp_ep_split_depth::{pair_index, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS};
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let lane_count = lanes.len();
        let has_sa = sa_tail_start < usize::MAX;

        let mut ceilings = vec![1usize; lane_count];
        let mut real_bins = vec![0u8; lane_count];
        let mut look_bins = vec![0u8; lane_count];
        let mut slot_cals: Vec<Option<&SlotCalibration>> = vec![None; lane_count];
        let mut real_heap = vec![FrontierEntry::ZERO; lane_count];
        let mut look_heap = vec![FrontierEntry::ZERO; lane_count];

        let has_slots = !self.slots.is_empty();
        let mut real_len = 0usize;
        let mut total_ceiling = 0usize;
        let mut local_floor = lane_count;
        for (i, lane) in lanes.iter().enumerate() {
            local_floor += usize::from(lane.ceiling > 1);
            let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            let ceiling = lane.ceiling.clamp(1, max_avail + 1);
            ceilings[i] = ceiling;
            total_ceiling = total_ceiling.saturating_add(ceiling);
            if has_slots {
                slot_cals[i] = self.slot_calibration(lane.slot, lane.generation);
            }
            if 1 < ceiling {
                let c0 = sanitized_conf(lane.confidence[0]);
                real_bins[i] = conf_bin(c0) as u8;
                let cal0 = if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * self.factor_for_slot(slot_cals[i], 0))
                } else {
                    c0
                };
                let key0 = if has_sa {
                    if cal0 > 0.0 {
                        cal0
                    } else {
                        0.0
                    }
                } else {
                    c0
                };
                real_heap[real_len] = FrontierEntry {
                    bits: ordered_f64_bits(key0),
                    len: 1,
                    slot: lane.slot,
                    lane: i,
                    prob: c0,
                    cal: cal0,
                };
                real_len += 1;
            }
        }
        let local_floor = min_lookahead_override.unwrap_or(local_floor);
        heap_build(&mut real_heap, real_len);

        let mut p_real = lane_count;
        let mut expected_real = lane_count as f64;
        let max_p_tail = packeds[rung_count - 1].min(total_ceiling);

        for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
            while p_real < p_u && real_len > 0 {
                let winner = real_heap[0];
                let i = winner.lane;
                expected_real += winner.cal;
                p_real += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    let step_conf = sanitized_conf(lanes[i].confidence[next_len - 1]);
                    real_bins[i] = conf_bin(step_conf) as u8;
                    real_heap[0] = self.advance_frontier_entry(
                        slot_cals[i],
                        winner,
                        next_len,
                        step_conf,
                        sa_tail_start,
                        has_sa,
                    );
                    heap_sift_down(&mut real_heap, real_len, 0);
                } else {
                    real_len -= 1;
                    if real_len > 0 {
                        real_heap[0] = real_heap[real_len];
                        heap_sift_down(&mut real_heap, real_len, 0);
                    }
                }
            }
            expected_at[u] = expected_real;

            if u + 1 >= rung_count || p_real >= max_p_tail || real_len == 0 || p_u < local_floor {
                continue;
            }

            look_bins.copy_from_slice(&real_bins);
            let mut look_len = real_len;
            look_heap[..look_len].copy_from_slice(&real_heap[..look_len]);

            let mut p_cur = p_real;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            while next_idx < rung_count && packeds[next_idx] <= p_cur {
                delta_e_mat[pair_index(u, next_idx)] = 0.0;
                next_idx += 1;
            }

            while p_cur < max_p_tail && next_idx < rung_count && look_len > 0 {
                let winner = look_heap[0];
                let i = winner.lane;
                delta_e += winner.cal;
                p_cur += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    let next_d = next_len - 1;
                    let step_conf = if next_d >= sa_tail_start {
                        sanitized_conf(lanes[i].confidence[next_d])
                    } else {
                        let (c, next_bin) =
                            self.conditional_confidence_by_bin(next_d, usize::from(look_bins[i]));
                        look_bins[i] = next_bin;
                        c
                    };
                    look_heap[0] = self.advance_frontier_entry(
                        slot_cals[i],
                        winner,
                        next_len,
                        step_conf,
                        sa_tail_start,
                        has_sa,
                    );
                    heap_sift_down(&mut look_heap, look_len, 0);
                } else {
                    look_len -= 1;
                    if look_len > 0 {
                        look_heap[0] = look_heap[look_len];
                        heap_sift_down(&mut look_heap, look_len, 0);
                    }
                }

                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
            }
            while next_idx < rung_count {
                delta_e_mat[pair_index(u, next_idx)] = delta_e;
                next_idx += 1;
            }
        }

        (expected_at, delta_e_mat)
    }

    #[cfg(test)]
    fn expected_emitted_single_budget(&self, lanes: &[SplitLaneInput<'_>], packed: usize) -> f64 {
        self.expected_emitted_single_budget_with_sa_tail(lanes, packed, usize::MAX)
    }

    fn expected_emitted_single_budget_with_sa_tail(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packed: usize,
        sa_tail_start: usize,
    ) -> f64 {
        if lanes.is_empty() {
            return 0.0;
        }
        if let [lane] = lanes {
            let max_depth = lane
                .confidence
                .len()
                .min(lane.ceiling.saturating_sub(1))
                .min(MAX_SPECULATIVE_DRAFTS);
            let steps = packed.saturating_sub(1).min(max_depth);
            let slot_cal = self.slot_calibration(lane.slot, lane.generation);
            let mut expected = 1.0f64;
            let mut raw = 1.0f64;
            let mut prev_cal = 1.0f64;
            for d in 0..steps {
                let sc = sanitized_conf(lane.confidence[d]);
                let cal = if d < sa_tail_start {
                    raw *= sc;
                    let factor = self.factor_for_slot(slot_cal, d);
                    fast_min_cal(prev_cal, raw * factor)
                } else {
                    fast_min_cal(prev_cal, prev_cal * sc)
                };
                prev_cal = cal;
                expected += cal;
            }
            return expected;
        }
        if let Some(fast) = winner_tree::expected_emitted_fast(self, lanes, packed, sa_tail_start) {
            return fast;
        }
        let dummy = [packed];
        let mut out = [0.0f64; 1];
        self.simulate_allocator_into_with_sa_tail(lanes, &dummy, packed, &mut out, sa_tail_start);
        out[0]
    }

    /// Exact causal prefix frontier simulation matching
    /// `PreparedCausalPrefixAllocation` (`causal_prefix.py:42-56`).
    ///
    /// Uses inline stack storage for the common `L <= 64, D <= 7` serving path
    /// and spills cleanly to heap only for wider horizons or larger waves.
    #[cfg(test)]
    fn simulate_allocator_into(
        &self,
        lanes: &[SplitLaneInput<'_>],
        budgets: &[usize],
        max_p: usize,
        out: &mut [f64],
    ) {
        self.simulate_allocator_into_with_sa_tail(lanes, budgets, max_p, out, usize::MAX);
    }

    fn simulate_allocator_into_with_sa_tail(
        &self,
        lanes: &[SplitLaneInput<'_>],
        budgets: &[usize],
        max_p: usize,
        out: &mut [f64],
        sa_tail_start: usize,
    ) {
        let lane_count = lanes.len();
        if lane_count == 0 {
            out.fill(0.0);
            return;
        }
        let max_depth = lanes
            .iter()
            .map(|l| l.confidence.len().min(l.ceiling.saturating_sub(1)))
            .max()
            .unwrap_or(0)
            .min(MAX_SPECULATIVE_DRAFTS);

        if lane_count <= INLINE_SIM_LANES && max_depth <= INLINE_DEPTHS {
            let mut cum_raw = [0.0f64; INLINE_SIM_LANES * INLINE_DEPTHS];
            let mut cum_cal = [0.0f64; INLINE_SIM_LANES * INLINE_DEPTHS];
            let mut ceilings = [1usize; INLINE_SIM_LANES];
            let mut slots = [0usize; INLINE_SIM_LANES];
            self.fill_curves(
                lanes,
                max_depth,
                sa_tail_start,
                &mut cum_raw,
                &mut cum_cal,
                &mut ceilings,
                &mut slots,
            );
            run_frontier_loop(
                lane_count,
                max_depth,
                &cum_raw,
                &cum_cal,
                &ceilings[..lane_count],
                &slots[..lane_count],
                budgets,
                max_p,
                sa_tail_start,
                out,
            );
        } else {
            let stride = max_depth.max(1);
            let mut cum_raw = vec![0.0f64; lane_count * stride];
            let mut cum_cal = vec![0.0f64; lane_count * stride];
            let mut ceilings = vec![1usize; lane_count];
            let mut slots = vec![0usize; lane_count];
            self.fill_curves(
                lanes,
                stride,
                sa_tail_start,
                &mut cum_raw,
                &mut cum_cal,
                &mut ceilings,
                &mut slots,
            );
            run_frontier_loop(
                lane_count,
                stride,
                &cum_raw,
                &cum_cal,
                &ceilings,
                &slots,
                budgets,
                max_p,
                sa_tail_start,
                out,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_curves(
        &self,
        lanes: &[SplitLaneInput<'_>],
        stride: usize,
        sa_tail_start: usize,
        cum_raw: &mut [f64],
        cum_cal: &mut [f64],
        ceilings: &mut [usize],
        slots: &mut [usize],
    ) {
        let has_slots = !self.slots.is_empty();
        for (i, lane) in lanes.iter().enumerate() {
            let avail = lane.confidence.len().min(stride);
            let ceiling = lane.ceiling.clamp(1, avail + 1);
            ceilings[i] = ceiling;
            slots[i] = lane.slot;
            let slot_cal = if has_slots {
                self.slot_calibration(lane.slot, lane.generation)
            } else {
                None
            };
            let mut raw = 1.0f64;
            let mut prev_cal = 1.0f64;
            let base = i * stride;
            for d in 0..ceiling.saturating_sub(1) {
                let sc = sanitized_conf(lane.confidence[d]);
                raw *= sc;
                let cal = if d < sa_tail_start {
                    let factor = self.factor_for_slot(slot_cal, d);
                    fast_min_cal(prev_cal, raw * factor)
                } else {
                    fast_min_cal(prev_cal, prev_cal * sc)
                };
                prev_cal = cal;
                cum_raw[base + d] = raw;
                cum_cal[base + d] = cal;
            }
        }
    }

    /// Fold one completed split round's timings, realized emission, and
    /// censored per-depth verification outcomes into the controller.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_round(
        &mut self,
        batch: usize,
        packed: usize,
        draft_us: u64,
        mid_us: u64,
        verify_us: u64,
        steady: bool,
        emitted: usize,
        outcomes: &[SplitLaneOutcome<'_>],
    ) {
        self.observe_round_with_host(
            batch, packed, draft_us, mid_us, verify_us, 0, steady, emitted, outcomes,
        );
    }

    /// [`Self::observe_round`] including any exposed host overhead outside
    /// `draft_us + mid_us + verify_us` so `lambda(B)` matches the true
    /// round-to-round wall rate on serial waves as well as pipelined waves.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_round_with_host(
        &mut self,
        batch: usize,
        packed: usize,
        draft_us: u64,
        mid_us: u64,
        verify_us: u64,
        extra_host_us: u64,
        steady: bool,
        emitted: usize,
        outcomes: &[SplitLaneOutcome<'_>],
    ) {
        let total_us = draft_us
            .saturating_add(mid_us)
            .saturating_add(verify_us)
            .saturating_add(extra_host_us)
            .max(1);
        let was_refresh = self
            .batch_stats_mut(batch)
            .and_then(|b| {
                if b.pending_refresh == Some(packed) {
                    // Clear `pending_refresh` even on non-steady rounds (e.g. lazy graph
                    // capture) so a later ordinary steady round at the same packed width
                    // is never misclassified as a refresh probe.
                    b.pending_refresh = None;
                    Some(())
                } else {
                    None
                }
            })
            .is_some();
        if steady {
            self.draft_us.get_or_insert_mut(batch).observe(draft_us);
            let bstats = self.batch_stats_or_insert_mut(batch);
            bstats.mid_us.observe(mid_us);
            if extra_host_us > 0 || bstats.host_us.is_some() {
                bstats
                    .host_us
                    .get_or_insert_with(RunningTime::default)
                    .observe(extra_host_us);
            }
            bstats
                .rate
                .get_or_insert(RateEstimate {
                    tokens: emitted as f64 * 4.0,
                    micros: total_us as f64 * 4.0,
                })
                .observe(emitted, total_us);
            if !outcomes.is_empty() {
                bstats.avg_lanes.observe(outcomes.len() as u64);
            }
            bstats.batch_steps = bstats.batch_steps.saturating_add(1);
            let now_step = bstats.batch_steps;
            let prev_drift = bstats.drift.effective_scale();
            let measured_rate = {
                bstats.record_steady_verify(packed, verify_us, was_refresh);
                let drift_now = bstats.drift.effective_scale();
                if (drift_now - prev_drift).abs() > 1e-12 {
                    let ratio = drift_now / prev_drift;
                    for rung in &mut bstats.rungs {
                        if let Some(rt) = rung.rate.as_mut() {
                            rt.micros *= ratio;
                        }
                    }
                }
                let r = bstats.rung_or_insert_mut(packed);
                r.last_step = now_step;
                let rung_rate = r.rate.get_or_insert(RateEstimate {
                    tokens: 0.0,
                    micros: 0.0,
                });
                if was_refresh {
                    // Evaluate dominance on the fresh refresh measurement so a slow
                    // prior regime's accumulated micros cannot drown out recovery.
                    rung_rate.tokens = emitted as f64;
                    rung_rate.micros = total_us as f64;
                } else {
                    rung_rate.observe(emitted, total_us);
                }
                rung_rate.rate()
            };
            if was_refresh {
                let best_rate = bstats
                    .rungs
                    .iter()
                    .filter_map(|r| r.rate)
                    .filter(|rt| rt.micros > 1.0)
                    .map(|rt| rt.rate())
                    .fold(0.0f64, f64::max);
                let r = bstats.rung_or_insert_mut(packed);
                if best_rate > 0.0 && measured_rate < SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate {
                    r.backoff = r
                        .backoff
                        .saturating_add(1)
                        .min(SPLIT_MAX_REFRESH_BACKOFF_SHIFT);
                } else {
                    r.backoff = 0;
                }
            }
        }

        // Update historical `conf_prior[d]` across all drafted depths of this
        // completed round (strictly in `\mathcal{F}_{t-1}` for future rounds,
        // eliminating selection bias on deeper rung-gap forecasts), while
        // keeping cumulative survival calibration strictly on verified depths
        // (`0..offered`) with non-negative survival validation.
        let mut max_conf_d = 0usize;
        let mut max_d = 0usize;
        for o in outcomes {
            let cl = o.confidence.len();
            if cl > max_conf_d {
                max_conf_d = cl;
            }
            let vd = o.offered.min(cl);
            if vd > max_d {
                max_d = vd;
            }
        }
        max_conf_d = max_conf_d.min(MAX_SPECULATIVE_DRAFTS);
        max_d = max_d.min(MAX_SPECULATIVE_DRAFTS);
        if max_conf_d == 0 {
            return;
        }
        let cap_d = max_conf_d.max(max_d);
        self.ensure_population(cap_d);

        let mut pop_actual = [0.0f64; INLINE_DEPTHS];
        let mut pop_pred = [0.0f64; INLINE_DEPTHS];
        let mut pop_count = [0usize; INLINE_DEPTHS];
        let mut pop_conf = [0.0f64; INLINE_DEPTHS];
        let mut pop_conf_count = [0usize; INLINE_DEPTHS];
        let mut pop_cond = [[0.0f64; COND_CONF_BINS]; INLINE_DEPTHS];
        let mut pop_cond_count = [[0usize; COND_CONF_BINS]; INLINE_DEPTHS];
        let mut pop_actual_heap: Vec<f64> = Vec::new();
        let mut pop_pred_heap: Vec<f64> = Vec::new();
        let mut pop_count_heap: Vec<usize> = Vec::new();
        let mut pop_conf_heap: Vec<f64> = Vec::new();
        let mut pop_conf_count_heap: Vec<usize> = Vec::new();
        let mut pop_cond_heap: Vec<[f64; COND_CONF_BINS]> = Vec::new();
        let mut pop_cond_count_heap: Vec<[usize; COND_CONF_BINS]> = Vec::new();
        let use_heap = cap_d > INLINE_DEPTHS;
        if use_heap {
            pop_actual_heap.resize(cap_d, 0.0);
            pop_pred_heap.resize(cap_d, 0.0);
            pop_count_heap.resize(cap_d, 0);
            pop_conf_heap.resize(cap_d, 0.0);
            pop_conf_count_heap.resize(cap_d, 0);
            pop_cond_heap.resize(cap_d, [0.0; COND_CONF_BINS]);
            pop_cond_count_heap.resize(cap_d, [0; COND_CONF_BINS]);
        }

        // Single fused pass over each outcome's `confidence[0..conf_len]` so
        // `sanitized_conf` is evaluated once per `(lane, depth)` instead of twice.
        for outcome in outcomes {
            let conf_len = outcome.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            if conf_len == 0 {
                continue;
            }
            let verified = outcome.offered.min(conf_len);
            let slot_entry = if verified > 0 {
                if self.slots.len() <= outcome.slot {
                    self.slots.resize_with(outcome.slot + 1, || None);
                }
                let entry = match &mut self.slots[outcome.slot] {
                    Some(entry) if entry.generation == outcome.generation => {
                        entry.ensure_depth_len(verified);
                        entry
                    }
                    Some(entry) => {
                        entry.reset(outcome.generation, verified, self.cached_pop_factors);
                        entry
                    }
                    slot_opt @ None => {
                        *slot_opt = Some(SlotCalibration::new(
                            outcome.generation,
                            verified,
                            self.cached_pop_factors,
                        ));
                        slot_opt.as_mut().expect("just initialized")
                    }
                };
                entry.synced_epoch = 0;
                Some(entry)
            } else {
                None
            };

            let mut prev_clamped = 0.0f64;
            let mut raw = 1.0f64;
            let mut slot_entry = slot_entry;
            for d in 0..conf_len {
                let clamped = sanitized_conf(outcome.confidence[d]);
                if use_heap {
                    pop_conf_heap[d] += clamped;
                    pop_conf_count_heap[d] += 1;
                    if d > 0 {
                        let b = conf_bin(prev_clamped);
                        pop_cond_heap[d][b] += clamped;
                        pop_cond_count_heap[d][b] += 1;
                    }
                } else {
                    pop_conf[d] += clamped;
                    pop_conf_count[d] += 1;
                    if d > 0 {
                        let b = conf_bin(prev_clamped);
                        pop_cond[d][b] += clamped;
                        pop_cond_count[d][b] += 1;
                    }
                }
                prev_clamped = clamped;

                if d < verified {
                    raw *= clamped;
                    // Guard against `-1.0` sentinel padding so censored or
                    // unpopulated survival entries never get clamped to `0.0`.
                    let actual = match outcome.survival.and_then(|s| s.get(d).copied()) {
                        Some(s) if s.is_finite() && (0.0..=1.0).contains(&s) => f64::from(s),
                        _ => {
                            if outcome.accepted > d {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    };
                    if let Some(entry) = slot_entry.as_deref_mut() {
                        entry.depth_mut(d).observe(actual, raw, SLOT_CAL_DECAY);
                    }
                    if use_heap {
                        pop_actual_heap[d] += actual;
                        pop_pred_heap[d] += raw;
                        pop_count_heap[d] += 1;
                    } else {
                        pop_actual[d] += actual;
                        pop_pred[d] += raw;
                        pop_count[d] += 1;
                    }
                }
            }
        }

        let mut pop_updated = false;
        for d in 0..cap_d {
            let (actual_sum, pred_sum, count, conf_sum, conf_count) = if use_heap {
                (
                    pop_actual_heap[d],
                    pop_pred_heap[d],
                    pop_count_heap[d],
                    pop_conf_heap[d],
                    pop_conf_count_heap[d],
                )
            } else {
                (
                    pop_actual[d],
                    pop_pred[d],
                    pop_count[d],
                    pop_conf[d],
                    pop_conf_count[d],
                )
            };
            if count > 0 {
                let n = count as f64;
                self.population[d].observe(actual_sum / n, pred_sum / n, POP_CAL_DECAY);
                pop_updated = true;
            }
            if conf_count > 0 {
                self.conf_prior[d].observe(conf_sum / conf_count as f64, POP_CAL_DECAY);
            }
            if d > 0 {
                let (cond_sums, cond_counts) = if use_heap {
                    (pop_cond_heap[d], pop_cond_count_heap[d])
                } else {
                    (pop_cond[d], pop_cond_count[d])
                };
                for b in 0..COND_CONF_BINS {
                    if cond_counts[b] > 0 {
                        self.cond_conf[d][b]
                            .observe(cond_sums[b] / cond_counts[b] as f64, POP_CAL_DECAY);
                    }
                }
            }
        }
        if pop_updated {
            self.pop_epoch = self.pop_epoch.wrapping_add(1).max(1);
        }
        self.refresh_cached_tables_upto(cap_d);
        // Refresh only slots observed in this wave (O(active_lanes) vs O(peak_ever_slots)).
        // Any idle slot returning on a future wave blends lazily on demand using `pop_epoch`.
        if pop_updated {
            for outcome in outcomes {
                if outcome.offered == 0 || outcome.confidence.is_empty() {
                    continue;
                }
                if let Some(slot_cal) = self.slots.get_mut(outcome.slot).and_then(Option::as_mut) {
                    if slot_cal.generation == outcome.generation
                        && slot_cal.synced_epoch != self.pop_epoch
                    {
                        slot_cal.refresh_factors(
                            self.pop_epoch,
                            &self.cached_pop_factors,
                            &self.cached_pop_factors_tail,
                        );
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn sanitized_conf(raw: f32) -> f64 {
    let c = f64::from(raw);
    if (0.0..=1.0).contains(&c) {
        c
    } else if c > 1.0 && c.is_finite() {
        1.0
    } else {
        0.0
    }
}

/// Exact monotone calibration step `prev_cal.min((prob * factor).clamp(0.0, 1.0))`
/// when `prev_cal` is in `[0.0, 1.0]` and `raw_cal = prob * factor >= 0.0` (both
/// finite), compiling to a single `minsd` instead of NaN-checking `minNum` + `clamp`.
#[inline(always)]
pub(crate) fn fast_min_cal(prev_cal: f64, raw_cal: f64) -> f64 {
    if raw_cal < prev_cal {
        raw_cal
    } else {
        prev_cal
    }
}

/// One active lane on the causal-prefix frontier max-heap (general fallback
/// for waves exceeding `INLINE_LANES` (512), `slot > u32::MAX`, or `depth > INLINE_DEPTHS`).
///
/// Ordered strictly by `(bits DESC, len ASC, slot ASC, lane ASC)`:
/// - On pure-DSpark waves (`sa_tail_start == usize::MAX`), `bits` encodes raw
///   `prob`, matching GPU `PreparedCausalPrefixAllocation` bit-for-bit.
/// - On SA-enabled waves (`sa_tail_start < usize::MAX`), `bits` encodes
///   monotone calibrated survival `cal(d)` across both DSpark (`d < sa_tail_start`)
///   and SA tail (`d >= sa_tail_start`, anchored to `cal(sa_tail_start - 1)`),
///   matching unified host waterfill (`sa_tail.rs`) bit-for-bit.
#[derive(Clone, Copy)]
struct FrontierEntry {
    bits: i64,
    len: usize,
    slot: usize,
    lane: usize,
    prob: f64,
    cal: f64,
}

impl FrontierEntry {
    const ZERO: Self = Self {
        bits: i64::MIN,
        len: 0,
        slot: 0,
        lane: 0,
        prob: 0.0,
        cal: 0.0,
    };

    #[inline]
    fn beats(self, other: Self) -> bool {
        self.bits > other.bits
            || (self.bits == other.bits
                && (self.len < other.len
                    || (self.len == other.len
                        && (self.slot < other.slot
                            || (self.slot == other.slot && self.lane < other.lane)))))
    }
}

#[inline]
fn heap_sift_down(heap: &mut [FrontierEntry], len: usize, mut pos: usize) {
    let item = heap[pos];
    loop {
        let left = (pos << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best_child = if right < len && heap[right].beats(heap[left]) {
            right
        } else {
            left
        };
        if heap[best_child].beats(item) {
            heap[pos] = heap[best_child];
            pos = best_child;
        } else {
            break;
        }
    }
    heap[pos] = item;
}

#[inline]
fn heap_build(heap: &mut [FrontierEntry], len: usize) {
    for pos in (0..len / 2).rev() {
        heap_sift_down(heap, len, pos);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_frontier_loop(
    lane_count: usize,
    stride: usize,
    cum_raw: &[f64],
    cum_cal: &[f64],
    ceilings: &[usize],
    slots: &[usize],
    budgets: &[usize],
    max_p: usize,
    sa_tail_start: usize,
    out: &mut [f64],
) {
    let mut expected = lane_count as f64;
    let mut filled_mask = 0u64;
    let mut filled_heap: Vec<bool> = if budgets.len() > 64 {
        vec![false; budgets.len()]
    } else {
        Vec::new()
    };
    for (idx, &budget) in budgets.iter().enumerate() {
        if budget <= lane_count {
            out[idx] = expected;
            if budgets.len() <= 64 {
                filled_mask |= 1u64 << idx;
            } else {
                filled_heap[idx] = true;
            }
        }
    }
    let total_extra: usize = ceilings.iter().map(|&c| c.saturating_sub(1)).sum();
    let max_steps = max_p.saturating_sub(lane_count).min(total_extra);
    if max_steps > 0 {
        let mut heap_stack = [FrontierEntry::ZERO; INLINE_LANES];
        let mut heap_vec: Vec<FrontierEntry> = Vec::new();
        let heap: &mut [FrontierEntry] = if lane_count <= INLINE_LANES {
            &mut heap_stack[..lane_count]
        } else {
            heap_vec.resize(lane_count, FrontierEntry::ZERO);
            &mut heap_vec
        };
        let has_sa = sa_tail_start < usize::MAX;
        let mut heap_len = 0usize;
        for i in 0..lane_count {
            if 1 < ceilings[i] {
                let raw = cum_raw[i * stride];
                let cal = cum_cal[i * stride];
                let key = if has_sa {
                    if cal > 0.0 {
                        cal
                    } else {
                        0.0
                    }
                } else {
                    raw
                };
                heap[heap_len] = FrontierEntry {
                    bits: ordered_f64_bits(key),
                    len: 1,
                    slot: slots[i],
                    lane: i,
                    prob: raw,
                    cal,
                };
                heap_len += 1;
            }
        }
        heap_build(heap, heap_len);

        for step in 0..max_steps {
            if heap_len == 0 {
                break;
            }
            let winner = heap[0];
            let i = winner.lane;
            expected += winner.cal;
            let next_len = winner.len + 1;
            if next_len < ceilings[i] {
                let idx = i * stride + (next_len - 1);
                let raw = cum_raw[idx];
                let cal = cum_cal[idx];
                let key = if has_sa {
                    if cal > 0.0 {
                        cal
                    } else {
                        0.0
                    }
                } else {
                    raw
                };
                heap[0] = FrontierEntry {
                    bits: ordered_f64_bits(key),
                    len: next_len,
                    slot: winner.slot,
                    lane: i,
                    prob: raw,
                    cal,
                };
                heap_sift_down(heap, heap_len, 0);
            } else {
                heap_len -= 1;
                if heap_len > 0 {
                    heap[0] = heap[heap_len];
                    heap_sift_down(heap, heap_len, 0);
                }
            }
            let p_now = lane_count + step + 1;
            if budgets.len() <= 64 {
                for (idx, &budget) in budgets.iter().enumerate() {
                    let bit = 1u64 << idx;
                    if (filled_mask & bit) == 0 && budget == p_now {
                        out[idx] = expected;
                        filled_mask |= bit;
                    }
                }
            } else {
                for (idx, &budget) in budgets.iter().enumerate() {
                    if !filled_heap[idx] && budget == p_now {
                        out[idx] = expected;
                        filled_heap[idx] = true;
                    }
                }
            }
        }
    }
    if budgets.len() <= 64 {
        for (idx, dst) in out.iter_mut().enumerate().take(budgets.len()) {
            if (filled_mask & (1u64 << idx)) == 0 {
                *dst = expected;
            }
        }
    } else {
        for (idx, &is_filled) in filled_heap.iter().enumerate() {
            if !is_filled {
                out[idx] = expected;
            }
        }
    }
}

#[cfg(test)]
mod tests;
