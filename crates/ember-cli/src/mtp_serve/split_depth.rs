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
    /// across populated depths `0..max_len` (skipping `smooth_cond_row` for
    /// `d == 0`, whose conditional bins are never populated, and never sweeping
    /// idle `slots`).
    fn refresh_cached_tables(&mut self) {
        let max_len = self.population.len().max(self.conf_prior.len());
        let inline_n = max_len.min(INLINE_DEPTHS);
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
            self.cached_pop_factors_tail.resize(tail_len, 1.0);
            self.cached_cond_table_tail
                .resize(tail_len, [CONF_PRIOR_INIT; COND_CONF_BINS]);
            self.cached_cond_bins_tail
                .resize(tail_len, [CONF_PRIOR_INIT_BIN; COND_CONF_BINS]);
            for idx in 0..tail_len {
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
            let total_ceiling: usize = lanes.iter().map(|l| l.ceiling.max(1)).sum();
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

        let total_ceiling: usize = lanes.iter().fold(0usize, |acc, l| {
            let max_avail = l.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            acc.saturating_add(l.ceiling.clamp(1, max_avail + 1))
        });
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
        let (expected_at, delta_e) = self.causal_rung_matrix_with_sa_tail(
            lanes,
            &packeds[..rung_count],
            Some(0),
            sa_tail_start,
        );

        let sa_dspark_cap =
            hetero_chain::hetero_candidates_dspark_cap(batch, &candidates[..rung_count]);
        let is_sa_extended_rung = |idx: usize| sa_dspark_cap.is_some_and(|cap| packeds[idx] > cap);

        let cold_causal_step = |start_u: usize| -> usize {
            let mut u = start_u;
            while u + 1 < rung_count && packeds[u] < total_ceiling {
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
            let u = cold_causal_step(0);
            return make_choice(u, SplitVerifyReason::CostCalibration, None);
        };

        let mut measured_us = [None::<f64>; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_indices = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_len = 0usize;
        for idx in 0..rung_count {
            if let Some(us) =
                verify_wave_us_for(candidates[idx]).filter(|&us| us.is_finite() && us > 0.0)
            {
                measured_us[idx] = Some(us);
                cal_indices[cal_len] = idx;
                cal_len += 1;
            }
        }
        if cal_len == 0 {
            let u = cold_causal_step(0);
            return make_choice(u, SplitVerifyReason::CostCalibration, None);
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
                for probe in (u + 1)..rung_count {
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
            } else if chosen_pos + 1 == cal_len
                && u + 1 < rung_count
                && measured_us[u + 1].is_none()
            {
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
        // base DSpark rung (`<= batch * (prop_depth + 1)`) so SA-extended cliff
        // rungs are never launched blindly. Non-SA packages keep all candidates.
        let effective_len = hetero_chain::hetero_candidates_dspark_cap(batch, candidates)
            .and_then(|cap| candidates.iter().rposition(|c| c.graph.packed <= cap))
            .map_or(candidates.len(), |last_base| last_base + 1);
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

        let total_ceiling: usize = lanes.iter().map(|l| l.ceiling.max(1)).sum();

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
            let measured_rate = {
                bstats.record_steady_verify(packed, verify_us, was_refresh);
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
                    slot_opt => {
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
        self.refresh_cached_tables();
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
mod tests {
    use super::*;
    use ember_core::mtp::SpecGraph;

    fn verify_graph(batch: usize, packed: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: SpecGraph {
                batch,
                drafts: 7,
                width: 8,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
        }
    }

    fn seeded_c1_controller() -> (SplitDepthController, Vec<NamedSpecGraph>) {
        // Real p3-1088 C1 slope: ~510 us/draft, draft ~1200 us, mid ~50 us.
        let mut ctrl = SplitDepthController::new();
        let rungs = [2usize, 3, 4, 5, 6, 7, 8];
        let verify_times = [4_450u64, 4_960, 5_470, 5_980, 6_490, 7_000, 7_510];
        let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| verify_graph(1, p)).collect();
        for (&p, &v_us) in rungs.iter().zip(&verify_times) {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                ctrl.observe_round(1, p, 1_200, 50, v_us, true, 4, &[]);
            }
        }
        (ctrl, graphs)
    }

    #[test]
    fn masked_rung_matrix_forecasts_from_local_floor_without_peeking_past_frontier() {
        use super::super::dp_ep_split_depth::pair_index;

        let ctrl = SplitDepthController::new();
        let matrix = |tail| {
            let confidence = [0.75, 0.5, tail];
            let lanes = [
                SplitLaneInput {
                    slot: 0,
                    generation: 1,
                    ceiling: 4,
                    confidence: &confidence,
                },
                SplitLaneInput {
                    slot: 1,
                    generation: 1,
                    ceiling: 1,
                    confidence: &[1.0; 3],
                },
            ];
            ctrl.causal_rung_matrix(&lanes, &[2, 3, 5])
        };

        // At P=3 the only draftable lane has admitted d=0; d=1 is its
        // frontier. Changing d=2 affects the real prefix at P=5, not the
        // two-step forecast from P=3.
        let (low_expected, low_delta) = matrix(0.0);
        let (high_expected, high_delta) = matrix(1.0);
        assert_eq!(low_delta[pair_index(0, 1)], 0.0);
        assert!(low_expected[1] > low_expected[0]);
        assert_eq!(low_expected[1], high_expected[1]);
        assert!(low_delta[pair_index(1, 2)] > 0.0);
        assert_eq!(low_delta[pair_index(1, 2)], high_delta[pair_index(1, 2)]);
        assert!(low_expected[2] < high_expected[2]);
    }

    #[test]
    fn rung_matrix_keeps_double_lane_floor_when_all_lanes_may_draft() {
        use super::super::dp_ep_split_depth::pair_index;

        let ctrl = SplitDepthController::new();
        let lane = SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 4,
            confidence: &[1.0; 3],
        };
        // A missing confidence slice limits allocator replay, not the host
        // floor: P=3 must remain pruned in either case.
        for confidence in [&[1.0; 3][..], &[][..]] {
            let lanes = [
                lane,
                SplitLaneInput {
                    slot: 1,
                    confidence,
                    ..lane
                },
            ];
            let (expected, delta) = ctrl.causal_rung_matrix(&lanes, &[3, 4, 5]);
            assert!(expected[0] > 2.0);
            assert_eq!(delta[pair_index(0, 1)], 0.0);
            assert!(delta[pair_index(1, 2)] > 0.0);
        }
    }

    #[test]
    fn cost_calibration_probes_each_unmeasured_rung_before_dinkelbach() {
        let mut ctrl = SplitDepthController::new();
        let graphs: Vec<NamedSpecGraph> = [2, 3, 4, 6, 8]
            .into_iter()
            .map(|p| verify_graph(1, p))
            .collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let conf = [0.9f32; 7];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];

        let mut seen = Vec::new();
        for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
            let choice = ctrl.choose_verify_graph(1, &lane, &refs);
            assert_eq!(choice.reason, SplitVerifyReason::CostCalibration);
            seen.push(choice.packed);
            ctrl.observe_round(
                1,
                choice.packed,
                1_200,
                50,
                3_500 + 500 * choice.packed as u64,
                true,
                4,
                &[],
            );
        }
        assert_eq!(seen, vec![8, 8, 6, 6, 4, 4, 3, 3, 2, 2]);
        let post = ctrl.choose_verify_graph(1, &lane, &refs);
        assert_eq!(post.reason, SplitVerifyReason::Dinkelbach);
    }

    #[test]
    fn c1_selects_narrow_on_low_confidence_and_wide_on_high_confidence() {
        let (ctrl, graphs) = seeded_c1_controller();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

        let low = [0.15f32, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10];
        let low_choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &low,
            }],
            &refs,
        );
        assert_eq!(low_choice.packed, 2);
        assert_eq!(low_choice.reason, SplitVerifyReason::Dinkelbach);

        let mid = [0.95f32, 0.90, 0.80, 0.10, 0.10, 0.10, 0.10];
        let mid_choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &mid,
            }],
            &refs,
        );
        assert_eq!(mid_choice.packed, 4);

        let high = [0.98f32, 0.97, 0.96, 0.95, 0.95, 0.94, 0.93];
        let high_choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &high,
            }],
            &refs,
        );
        assert_eq!(high_choice.packed, 8);
    }

    #[test]
    fn ceiling_cap_never_picks_wider_rung_past_lane_limit() {
        let (ctrl, graphs) = seeded_c1_controller();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let high = [0.99f32; 7];
        let choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 3,
                confidence: &high,
            }],
            &refs,
        );
        assert_eq!(choice.packed, 3);
        assert_eq!(choice.reason, SplitVerifyReason::CeilingCap);
    }

    #[test]
    fn allocator_tie_break_matches_gpu_causal_prefix_shortest_then_lowest_slot() {
        let ctrl = SplitDepthController::new();
        // Two lanes with identical confidence 0.5 at every depth; lane 0 has
        // higher slot (5) than lane 1 (slot 2). At P = 3 (1 extra draft), GPU
        // `_allocate` ties on survival=0.5, ties on length=1, and picks lower
        // slot (slot 2). If slot 2 has a different calibration factor we can
        // verify it received the draft token.
        let mut cal_ctrl = SplitDepthController::new();
        let conf = [0.5f32; 7];
        // Give slot 2 high realized survival (1.0) and slot 5 low realized survival (0.0).
        for _ in 0..40 {
            cal_ctrl.observe_round(
                4,
                8,
                1_000,
                50,
                5_000,
                true,
                2,
                &[
                    SplitLaneOutcome {
                        slot: 2,
                        generation: 1,
                        offered: 1,
                        accepted: 1,
                        confidence: &conf,
                        survival: Some(&[1.0]),
                    },
                    SplitLaneOutcome {
                        slot: 5,
                        generation: 1,
                        offered: 1,
                        accepted: 0,
                        confidence: &conf,
                        survival: Some(&[0.0]),
                    },
                ],
            );
        }
        let lanes = [
            SplitLaneInput {
                slot: 5,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            },
            SplitLaneInput {
                slot: 2,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            },
        ];
        // At P = 3, slot 2 wins the tie break, so expected_emitted > 2.5 (slot 2
        // calibrated factor > 1.0) rather than < 2.2 (slot 5 factor < 0.4).
        let e3 = cal_ctrl.expected_emitted_single_budget(&lanes, 3);
        let e3_uncal = ctrl.expected_emitted_single_budget(&lanes, 3);
        assert!((e3_uncal - 2.5).abs() < 1e-9);
        assert!(
            e3 > 2.6,
            "expected slot 2 (lowest slot tie-break) to win draft at P=3, got e3={e3}"
        );
    }

    #[test]
    fn online_calibration_corrects_overconfident_d6_d7_tail() {
        let (mut ctrl, graphs) = seeded_c1_controller();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        // Simulate p3-1088 tail overconfidence: raw confidence predicts 0.90^d,
        // actual survival matches D1..D5 then drops to 0.0 at D6..D7.
        let conf = [0.90f32; 7];
        let actual_surv = [0.90f32, 0.81, 0.729, 0.656, 0.590, 0.05, 0.02];
        for _ in 0..80 {
            ctrl.observe_round(
                1,
                8,
                1_200,
                50,
                7_510,
                true,
                5,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted: 5,
                    confidence: &conf,
                    survival: Some(&actual_surv),
                }],
            );
        }
        let choice = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            }],
            &refs,
        );
        // After calibration learns D6/D7 yield almost nothing, it stops at P=6
        // (5 drafts) rather than wasting 1 ms on D6..D7.
        assert_eq!(choice.packed, 6);
    }

    #[test]
    fn bimodal_c1_split_dinkelbach_beats_fixed_p8_and_static_rungs() {
        // Synthetic bimodal workload (50% low-conf thinking, 50% high-conf
        // tool_call) on real p3-1088 C1 timings + 50 us midpoint overhead.
        let (mut ctrl, graphs) = seeded_c1_controller();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_c = [0.25f32, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25];
        let high_c = [0.96f32, 0.96, 0.96, 0.96, 0.96, 0.96, 0.96];
        let verify_times = [4_450u64, 4_960, 5_470, 5_980, 6_490, 7_000, 7_510];

        let mut split_tok = 0.0f64;
        let mut split_us = 0.0f64;
        let mut p8_tok = 0.0f64;
        let mut p8_us = 0.0f64;

        for round in 0..200 {
            let conf = if round % 2 == 0 { &low_c } else { &high_c };
            let mut true_surv = [0.0f32; 7];
            let mut prod = 1.0f32;
            for d in 0..7 {
                prod *= conf[d];
                true_surv[d] = prod;
            }
            let choice = ctrl.choose_verify_graph(
                1,
                &[SplitLaneInput {
                    slot: 0,
                    generation: 1,
                    ceiling: 8,
                    confidence: conf,
                }],
                &refs,
            );
            let k = choice.packed - 1;
            let e_split = 1.0 + true_surv[..k].iter().map(|&s| f64::from(s)).sum::<f64>();
            let v_us = verify_times[choice.index];
            split_tok += e_split;
            split_us += (1_200 + 50 + v_us) as f64;
            ctrl.observe_round(
                1,
                choice.packed,
                1_200,
                50,
                v_us,
                true,
                e_split.round() as usize,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: k,
                    accepted: (e_split - 1.0).round() as usize,
                    confidence: conf,
                    survival: Some(&true_surv[..k]),
                }],
            );

            let e_p8 = 1.0 + true_surv.iter().map(|&s| f64::from(s)).sum::<f64>();
            p8_tok += e_p8;
            p8_us += (1_200 + verify_times[6]) as f64;
        }

        let split_rate = split_tok / (split_us / 1_000.0);
        let p8_rate = p8_tok / (p8_us / 1_000.0);
        assert!(
            split_rate > p8_rate * 1.08,
            "expected split Dinkelbach ({split_rate:.4}) to beat fixed P8 ({p8_rate:.4}) by >8%"
        );
    }

    #[test]
    fn causal_stopping_invariant_to_unadmitted_future_confidence() {
        // Test on sparse Export-5 rungs {2, 3, 4, 6, 8}: if the causal rule
        // stops at P=4 (lengths=[4], frontier confidence index=3), mutating
        // confidence[4..7] from 0.0 to 1.0 MUST NOT alter the chosen rung.
        let mut ctrl = SplitDepthController::new();
        let rungs = [2usize, 3, 4, 6, 8];
        let verify_times = [4_450u64, 4_960, 5_470, 6_490, 7_510];
        let graphs: Vec<NamedSpecGraph> = rungs.iter().map(|&p| verify_graph(1, p)).collect();
        for (&p, &v_us) in rungs.iter().zip(&verify_times) {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                ctrl.observe_round(1, p, 1_200, 50, v_us, true, 4, &[]);
            }
        }
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

        // Strong d=0,1,2 -> reaches P=4 (length=4). At P=4, frontier is d=3.
        // Choose c[3]=0.20 (low enough to stop at P=4 under historical prior).
        let base_zero_tail = [0.95f32, 0.90, 0.85, 0.20, 0.0, 0.0, 0.0];
        let base_one_tail = [0.95f32, 0.90, 0.85, 0.20, 1.0, 1.0, 1.0];
        let c_zero = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &base_zero_tail,
            }],
            &refs,
        );
        let c_one = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &base_one_tail,
            }],
            &refs,
        );
        assert_eq!(c_zero.packed, 4);
        assert_eq!(c_one.packed, c_zero.packed);
        assert_eq!(c_one.expected_emitted, c_zero.expected_emitted);

        // Also test at the upgrade boundary (high c[3]=0.95 triggers P=4 -> P=6
        // using only c[0..=3]; once at P=6, frontier is d=5; low c[5]=0.10 stops
        // at P=6 regardless of c[6]=0.0 vs 1.0!).
        let p6_zero_tail = [0.95f32, 0.92, 0.90, 0.95, 0.90, 0.10, 0.0];
        let p6_one_tail = [0.95f32, 0.92, 0.90, 0.95, 0.90, 0.10, 1.0];
        let p6_zero = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &p6_zero_tail,
            }],
            &refs,
        );
        let p6_one = ctrl.choose_verify_graph(
            1,
            &[SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &p6_one_tail,
            }],
            &refs,
        );
        assert_eq!(p6_zero.packed, 6);
        assert_eq!(p6_one.packed, p6_zero.packed);
        assert_eq!(p6_one.expected_emitted, p6_zero.expected_emitted);
    }

    #[test]
    fn negative_survival_padding_is_ignored_and_conf_prior_updates_across_all_drafts() {
        let mut ctrl = SplitDepthController::new();
        let conf = [0.88f32, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52];
        // Depth 0 and 1 carry empty-slot sentinel `-1.0`; only depth 2 is in [0, 1].
        let padded_survival = [-1.0f32, -1.0, 0.72];
        let before_prior_d5 = ctrl.mean_confidence(5);
        for _ in 0..20 {
            ctrl.observe_round(
                1,
                2,
                525,
                4,
                4_731,
                true,
                2,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 1,
                    accepted: 1,
                    confidence: &conf,
                    survival: Some(&padded_survival),
                }],
            );
        }
        // Depth 0's `-1.0` sentinel must never be clamped to 0.0 and drag down
        // depth-0 calibration. Falling back to binary accepted=1 keeps the
        // calibration factor high (>= 0.90), never dragged toward 0.0.
        let factor0 = ctrl.calibration_factor(0, 1, 0);
        assert!(
            factor0 > 0.90,
            "negative -1.0 survival sentinel must not pull calibration toward 0.0: got {factor0}"
        );
        // Even though only `offered = 1` draft was verified (P=2), `conf_prior`
        // must update across all 7 drafted depths (including d=5) to stay free
        // of narrow-rung selection bias.
        assert!(
            (ctrl.mean_confidence(5) - before_prior_d5).abs() > 1e-3,
            "conf_prior[5] must update from all phase-1 drafts, not only verified prefix"
        );
    }

    #[test]
    fn observe_round_with_host_accounts_for_exposed_host_gap_in_lambda_and_cost() {
        let mut pipelined = SplitDepthController::new();
        let mut serial = SplitDepthController::new();
        for _ in 0..30 {
            pipelined.observe_round_with_host(1, 6, 525, 4, 6_304, 0, true, 4, &[]);
            serial.observe_round_with_host(1, 6, 525, 4, 6_304, 800, true, 4, &[]);
        }
        let est_pipe = pipelined.estimated_total_us(1, 6);
        let est_serial = serial.estimated_total_us(1, 6);
        assert!(
            est_serial > est_pipe + 700.0,
            "serial estimated_total_us ({est_serial:.1}) must include host_us gap over pipelined ({est_pipe:.1})"
        );
        let lam_pipe = pipelined.lambda_for(1, 1);
        let lam_serial = serial.lambda_for(1, 1);
        assert!(
            lam_serial < lam_pipe,
            "exposed host overhead must lower lambda ({lam_serial:.5} < {lam_pipe:.5})"
        );
    }

    /// Reference O(K * P * N) linear causal-stopping implementation for exact
    /// bit-for-bit verification of the O(K * P * log N) binary max-heap.
    fn linear_choose_causal_stopping_rung(
        ctrl: &SplitDepthController,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        total_ceiling: usize,
        lambda: f64,
    ) -> (usize, f64) {
        let n = lanes.len();
        let ceilings: Vec<usize> = lanes
            .iter()
            .map(|l| {
                l.ceiling
                    .clamp(1, l.confidence.len().min(MAX_SPECULATIVE_DRAFTS) + 1)
            })
            .collect();
        let mut lengths = vec![1usize; n];
        let mut surv_raw = vec![1.0f64; n];
        let mut prev_cal = vec![1.0f64; n];
        let mut p_real = n;
        let mut expected_real = n as f64;
        let mut chosen_u = 0usize;

        for u in 0..candidates.len() {
            let p_u = candidates[u].graph.packed;
            while p_real < p_u {
                let mut best: Option<(usize, f64)> = None;
                let mut best_bits = i64::MIN;
                let mut best_len = usize::MAX;
                let mut best_slot = usize::MAX;
                for i in 0..n {
                    let cur_len = lengths[i];
                    if cur_len >= ceilings[i] {
                        continue;
                    }
                    let d = cur_len - 1;
                    let prob = surv_raw[i] * sanitized_conf(lanes[i].confidence[d]);
                    let bits = ordered_f64_bits(prob);
                    let slot = lanes[i].slot;
                    let better = best.is_none()
                        || bits > best_bits
                        || (bits == best_bits
                            && (cur_len < best_len || (cur_len == best_len && slot < best_slot)));
                    if better {
                        best = Some((i, prob));
                        best_bits = bits;
                        best_len = cur_len;
                        best_slot = slot;
                    }
                }
                let Some((winner, prob)) = best else {
                    break;
                };
                let d = lengths[winner] - 1;
                surv_raw[winner] = prob;
                lengths[winner] += 1;
                let factor =
                    ctrl.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
                let cal = prev_cal[winner].min((prob * factor).clamp(0.0, 1.0));
                prev_cal[winner] = cal;
                expected_real += cal;
                p_real += 1;
            }
            chosen_u = u;
            if u + 1 >= candidates.len() || p_u >= total_ceiling {
                break;
            }
            let t_u = ctrl.estimated_total_us(batch, p_u);
            let mut v_lens = lengths.clone();
            let mut v_surv = surv_raw.clone();
            let mut v_cal = prev_cal.clone();
            let mut v_prev_step = vec![0.0f64; n];
            let max_p_tail = candidates
                .last()
                .map_or(p_u, |c| c.graph.packed)
                .min(total_ceiling);
            let mut p_cur = p_u;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            let mut upgrade = false;
            while p_cur < max_p_tail {
                let mut best: Option<(usize, f64, f64)> = None;
                let mut best_bits = i64::MIN;
                let mut best_len = usize::MAX;
                let mut best_slot = usize::MAX;
                for i in 0..n {
                    let cur_len = v_lens[i];
                    if cur_len >= ceilings[i] {
                        continue;
                    }
                    let d = cur_len - 1;
                    let c = if cur_len == lengths[i] {
                        sanitized_conf(lanes[i].confidence[d])
                    } else {
                        ctrl.conditional_confidence(d, v_prev_step[i])
                    };
                    let prob = v_surv[i] * c;
                    let bits = ordered_f64_bits(prob);
                    let slot = lanes[i].slot;
                    let better = best.is_none()
                        || bits > best_bits
                        || (bits == best_bits
                            && (cur_len < best_len || (cur_len == best_len && slot < best_slot)));
                    if better {
                        best = Some((i, prob, c));
                        best_bits = bits;
                        best_len = cur_len;
                        best_slot = slot;
                    }
                }
                let Some((winner, prob, step_c)) = best else {
                    break;
                };
                let d = v_lens[winner] - 1;
                v_surv[winner] = prob;
                v_prev_step[winner] = step_c;
                v_lens[winner] += 1;
                let factor =
                    ctrl.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
                let cal = v_cal[winner].min((prob * factor).clamp(0.0, 1.0));
                v_cal[winner] = cal;
                delta_e += cal;
                p_cur += 1;
                while next_idx < candidates.len()
                    && (p_cur == candidates[next_idx].graph.packed || p_cur == max_p_tail)
                {
                    let t_v = ctrl.estimated_total_us(batch, candidates[next_idx].graph.packed);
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

    #[test]
    fn frontier_heap_matches_linear_reference_bit_for_bit_across_c1_to_c512() {
        let mut ctrl = SplitDepthController::new();
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for batch in [1usize, 4, 16, 64, 128, 256, 512] {
            for rung in 1..=6usize {
                let p = (batch * (rung + 1)).min(batch * 8);
                ctrl.observe_round(
                    batch,
                    p,
                    2_000,
                    100,
                    (10_000 + p * 20) as u64,
                    true,
                    p / 2,
                    &[],
                );
            }
        }

        for &n in &[1usize, 2, 4, 8, 16, 64, 128, 256, 512] {
            let rungs: Vec<NamedSpecGraph> = [2usize, 3, 4, 5, 6, 8]
                .into_iter()
                .map(|mult| verify_graph(n, n * mult))
                .collect();
            let cand_refs: Vec<&NamedSpecGraph> = rungs.iter().collect();

            let confs: Vec<[f32; 7]> = (0..n)
                .map(|i| {
                    if i % 19 == 0 {
                        [0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.1]
                    } else if i % 23 == 0 {
                        [f32::NAN, -0.5, 1.5, 0.0, 0.8, 0.6, 0.4]
                    } else {
                        std::array::from_fn(|d| {
                            let r = (next_u64() % 1000) as f32 / 1000.0;
                            (r * (0.95f32).powi(d as i32)).clamp(0.0, 1.0)
                        })
                    }
                })
                .collect();
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: if i % 29 == 0 { i / 2 } else { n - 1 - i },
                    generation: 100 + i as i64,
                    ceiling: match i % 11 {
                        0 => 1,
                        1 => 3,
                        _ => 8,
                    },
                    confidence: &confs[i],
                })
                .collect();
            let total_ceiling: usize = lanes.iter().map(|l| l.ceiling).sum();

            for &lambda in &[0.000_01f64, 0.000_2, 0.002, 0.02] {
                let (got_u, got_e) =
                    ctrl.choose_causal_stopping_rung(n, &lanes, &cand_refs, total_ceiling, lambda);
                let (ref_u, ref_e) = linear_choose_causal_stopping_rung(
                    &ctrl,
                    n,
                    &lanes,
                    &cand_refs,
                    total_ceiling,
                    lambda,
                );
                assert_eq!(got_u, ref_u, "n={n} lambda={lambda} rung mismatch");
                assert_eq!(
                    got_e.to_bits(),
                    ref_e.to_bits(),
                    "n={n} lambda={lambda} expected_real bit mismatch: got={got_e} ref={ref_e}"
                );
            }

            let budgets: Vec<usize> = (0..70)
                .map(|k| n + (k * n / 12).min(total_ceiling.saturating_sub(n)))
                .collect();
            let max_p = *budgets.iter().max().unwrap();
            let mut got_out = vec![0.0f64; budgets.len()];
            ctrl.simulate_allocator_into(&lanes, &budgets, max_p, &mut got_out);
            for (idx, &budget) in budgets.iter().enumerate() {
                let single = ctrl.expected_emitted_single_budget(&lanes, budget);
                assert_eq!(
                    got_out[idx].to_bits(),
                    single.to_bits(),
                    "n={n} budget={budget} multi-budget vs single-budget mismatch"
                );
            }
        }
    }

    #[test]
    fn conditional_confidence_is_filtration_invariant_and_tracks_correlated_regimes() {
        let mut ctrl = SplitDepthController::new();
        let high = [0.95f32; 7];
        let low = [0.18f32; 7];
        // Train strictly on completed prior rounds containing a 50/50 mixture of
        // correlated high-confidence (tool/code) and low-confidence (prose) regimes.
        for round in 0..64 {
            let (conf, accepted) = if round % 2 == 0 {
                (&high[..], 7usize)
            } else {
                (&low[..], 1usize)
            };
            ctrl.observe_round(
                1,
                8,
                1_200,
                60,
                10_000,
                true,
                accepted + 1,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted,
                    confidence: conf,
                    survival: None,
                }],
            );
        }
        // Conditional transition separates high vs low streaks cleanly while
        // the unconditional mean stays near the 0.56 midpoint.
        assert!(
            ctrl.conditional_confidence(1, 0.95) > 0.85,
            "high bin must track high continuation: {}",
            ctrl.conditional_confidence(1, 0.95)
        );
        assert!(
            ctrl.conditional_confidence(1, 0.18) < 0.30,
            "low bin must track low continuation: {}",
            ctrl.conditional_confidence(1, 0.18)
        );

        // Strict `\mathcal{F}_{P_u}` filtration invariance at P_0 = 2 (admits
        // depth 0, inspects immediate frontier depth 1, NEVER peeks at depth 2..6):
        // mutating `confidence[2..]` must yield BIT-IDENTICAL `expected_at[0]`
        // and `delta_e(P2 -> P4, P2 -> P8)`!
        let packeds = [2usize, 4, 8];
        let conf_a = [0.95f32, 0.94, 0.99, 0.99, 0.99, 0.99, 0.99];
        let conf_b = [0.95f32, 0.94, 0.01, 0.01, 0.01, 0.01, 0.01];
        let lane_a = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_a,
        }];
        let lane_b = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_b,
        }];
        let (exp_a, mat_a) = ctrl.causal_rung_matrix(&lane_a, &packeds);
        let (exp_b, mat_b) = ctrl.causal_rung_matrix(&lane_b, &packeds);
        assert_eq!(exp_a[0].to_bits(), exp_b[0].to_bits());
        assert_eq!(
            mat_a[super::super::dp_ep_split_depth::pair_index(0, 1)].to_bits(),
            mat_b[super::super::dp_ep_split_depth::pair_index(0, 1)].to_bits(),
            "delta_e(P2 -> P4) must not depend on un-admitted confidence[2..]"
        );
        assert_eq!(
            mat_a[super::super::dp_ep_split_depth::pair_index(0, 2)].to_bits(),
            mat_b[super::super::dp_ep_split_depth::pair_index(0, 2)].to_bits(),
            "delta_e(P2 -> P8) must not depend on un-admitted confidence[2..]"
        );

        // Conditional lookahead distinguishes a high frontier (`c1 = 0.94`) from a
        // low frontier (`c1 = 0.18`) across the `P2 -> P8` gap.
        let conf_low_frontier = [0.95f32, 0.18, 0.99, 0.99, 0.99, 0.99, 0.99];
        let lane_low = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_low_frontier,
        }];
        let (_, mat_low) = ctrl.causal_rung_matrix(&lane_low, &packeds);
        let de_high = mat_a[super::super::dp_ep_split_depth::pair_index(0, 2)];
        let de_low = mat_low[super::super::dp_ep_split_depth::pair_index(0, 2)];
        assert!(
            de_high > 3.5 && de_low < 1.0,
            "conditional causal forecast must separate high ({de_high:.3}) vs low ({de_low:.3}) streaks"
        );
    }

    #[test]
    fn ordered_f64_key_conf_bin_and_sanitized_conf_match_reference_bit_for_bit() {
        let f64_cases = [
            f64::NEG_INFINITY,
            -1e100,
            -1.0,
            -0.5,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            0.25_f64.next_down(),
            0.25,
            0.50_f64.next_down(),
            0.50,
            0.68_f64.next_down(),
            0.68,
            0.80_f64.next_down(),
            0.80,
            0.88_f64.next_down(),
            0.88,
            0.94_f64.next_down(),
            0.94,
            0.98_f64.next_down(),
            0.98,
            1.0,
            1.5,
            f64::MAX,
            f64::INFINITY,
        ];
        for (i, &x) in f64_cases.iter().enumerate() {
            let key = ordered_f64_key(x);
            assert_eq!(
                key,
                (ordered_f64_bits(x) as u64) ^ (1u64 << 63),
                "ordered_f64_key mismatch for {x:?}"
            );
            assert_eq!(
                f64_from_ordered_key(key).to_bits(),
                x.to_bits(),
                "round-trip bit mismatch for {x:?}"
            );
            if i > 0 {
                assert!(
                    ordered_f64_key(f64_cases[i - 1]) < key,
                    "order violation between {:?} and {x:?}",
                    f64_cases[i - 1]
                );
            }
            let ref_bin = if x < 0.25 {
                0
            } else if x < 0.50 {
                1
            } else if x < 0.68 {
                2
            } else if x < 0.80 {
                3
            } else if x < 0.88 {
                4
            } else if x < 0.94 {
                5
            } else if x < 0.98 {
                6
            } else {
                7
            };
            assert_eq!(conf_bin(x), ref_bin, "conf_bin mismatch for {x:?}");
        }
        assert_eq!(conf_bin(f64::NAN), 0);
        assert_eq!(conf_bin(CONF_PRIOR_INIT), usize::from(CONF_PRIOR_INIT_BIN));

        let f32_cases = [
            f32::NEG_INFINITY,
            -1.5,
            -0.0,
            0.0,
            0.25,
            0.75,
            1.0,
            1.5,
            f32::INFINITY,
            f32::NAN,
        ];
        for raw in f32_cases {
            let c = f64::from(raw);
            let expected = if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            };
            assert_eq!(
                sanitized_conf(raw).to_bits(),
                expected.to_bits(),
                "sanitized_conf mismatch for {raw:?}"
            );
        }
    }

    #[test]
    fn warm_cached_tables_and_winner_tree_tiers_match_general_reference_bit_for_bit() {
        let mut ctrl = SplitDepthController::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Warm population, conditional confidence, and per-slot calibrations
        // across multiple rounds, generations, and depths (including depth > 7
        // and sparse high slot indices).
        for round in 0..24usize {
            let mut confs: Vec<[f32; 9]> = Vec::new();
            let mut survs: Vec<[f32; 9]> = Vec::new();
            for s in 0..20usize {
                let base = if (round + s) % 2 == 0 {
                    0.88f32
                } else {
                    0.24f32
                };
                confs.push(std::array::from_fn(|d| {
                    let jitter = ((next_u64() % 100) as f32 - 50.0) * 0.002;
                    (base * (0.94f32).powi(d as i32) + jitter).clamp(0.05, 0.99)
                }));
                survs.push(std::array::from_fn(|d| {
                    if d == 8 && s % 3 == 0 {
                        -1.0
                    } else {
                        ((next_u64() % 1000) as f32 / 1000.0).clamp(0.0, 1.0)
                    }
                }));
            }
            let outcomes: Vec<SplitLaneOutcome<'_>> = (0..20usize)
                .map(|s| {
                    let slot = if s == 19 { 200 } else { s };
                    let generation = if s % 4 == 0 && round >= 12 { 2 } else { 1 };
                    let offered = if s % 5 == 0 { 9 } else { 7 };
                    SplitLaneOutcome {
                        slot,
                        generation,
                        offered,
                        accepted: offered / 2,
                        confidence: &confs[s][..offered],
                        survival: Some(&survs[s][..offered]),
                    }
                })
                .collect();
            for &(batch, packed, v_us) in &[
                (1usize, 2usize, 4_500u64),
                (1, 4, 5_500),
                (1, 8, 7_500),
                (16, 47, 21_000),
                (16, 78, 28_000),
                (16, 128, 39_000),
            ] {
                ctrl.observe_round_with_host(
                    batch,
                    packed,
                    1_200,
                    60,
                    v_us,
                    150,
                    true,
                    packed / 2,
                    &outcomes,
                );
            }
        }

        // Verify cached calibration_factor and conditional_confidence match direct
        // uncached formulas bit-for-bit across all slots, generations, and depths.
        for slot in [0usize, 3, 4, 18, 19, 200, 999] {
            for generation in [1i64, 2, 99] {
                for d in 0..11usize {
                    let pop_factor = ctrl.population.get(d).copied().unwrap_or_default().factor();
                    let expected_factor = match ctrl
                        .slots
                        .get(slot)
                        .and_then(Option::as_ref)
                        .filter(|e| e.generation == generation)
                        .and_then(|e| e.depth_at(d))
                        .filter(|e| e.weight > 0.0)
                    {
                        Some(est) => {
                            let ba = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
                            let bp = est.predicted + SLOT_PRIOR_WEIGHT;
                            if bp > 1e-6 {
                                (ba / bp).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
                            } else {
                                pop_factor
                            }
                        }
                        None => pop_factor,
                    };
                    assert_eq!(
                        ctrl.calibration_factor(slot, generation, d).to_bits(),
                        expected_factor.to_bits(),
                        "slot={slot} gen={generation} d={d} factor mismatch"
                    );
                }
            }
        }
        for d in 0..11usize {
            let prior = ctrl.mean_confidence(d);
            for prev in [0.10, 0.35, 0.60, 0.74, 0.84, 0.91, 0.96, 0.99] {
                let expected = match ctrl.cond_conf.get(d) {
                    Some(bins) => smooth_cond_row(bins, prior)[conf_bin(prev)],
                    None => prior,
                };
                assert_eq!(
                    ctrl.conditional_confidence(d, prev).to_bits(),
                    expected.to_bits(),
                    "d={d} prev={prev} conditional_confidence mismatch"
                );
            }
        }

        // Verify every winner-tree / single-lane / fallback tier (`1, 2, 8, 9,
        // 16, 17, 32, 33, 64, 65, 96, 128, 129, 192, 256, 257, 384, 512, 513`)
        // matches `causal_rung_matrix_general` and `linear_choose_causal_stopping_rung`
        // bit-for-bit on warm slot state.
        for &n in &[
            1usize, 2, 8, 9, 16, 17, 32, 33, 64, 65, 96, 128, 129, 192, 256, 257, 384, 512, 513,
        ] {
            let confs: Vec<[f32; 7]> = (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        [0.85, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10]
                    } else if i % 13 == 0 {
                        [-0.0, f32::NAN, 1.5, -0.2, 0.6, 0.4, 0.2]
                    } else {
                        std::array::from_fn(|d| {
                            let r = (next_u64() % 1000) as f32 / 1000.0;
                            (r * (0.93f32).powi(d as i32)).clamp(0.0, 1.0)
                        })
                    }
                })
                .collect();
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: if i == n - 1 && n == 9 { 200 } else { i % 24 },
                    generation: if i % 4 == 0 { 2 } else { 1 },
                    ceiling: match i % 9 {
                        0 => 1,
                        1 => 4,
                        _ => 8,
                    },
                    confidence: &confs[i],
                })
                .collect();
            let packeds: Vec<usize> = [1usize, 2, 3, 5, 8]
                .into_iter()
                .map(|m| (n * m).max(n + 1))
                .collect();

            let (got_exp, got_mat) = ctrl.causal_rung_matrix(&lanes, &packeds);
            let (ref_exp, ref_mat) =
                ctrl.causal_rung_matrix_general(&lanes, &packeds, None, usize::MAX);
            for u in 0..packeds.len() {
                assert_eq!(
                    got_exp[u].to_bits(),
                    ref_exp[u].to_bits(),
                    "n={n} u={u} expected_at mismatch"
                );
            }
            for idx in 0..got_mat.len() {
                assert_eq!(
                    got_mat[idx].to_bits(),
                    ref_mat[idx].to_bits(),
                    "n={n} pair={idx} delta_e mismatch"
                );
            }

            let rungs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(n, p)).collect();
            let cand_refs: Vec<&NamedSpecGraph> = rungs.iter().collect();
            let total_ceiling: usize = lanes.iter().map(|l| l.ceiling.max(1)).sum();
            for &lambda in &[0.000_05f64, 0.000_5, 0.005] {
                let (got_u, got_e) =
                    ctrl.choose_causal_stopping_rung(n, &lanes, &cand_refs, total_ceiling, lambda);
                let (ref_u, ref_e) = linear_choose_causal_stopping_rung(
                    &ctrl,
                    n,
                    &lanes,
                    &cand_refs,
                    total_ceiling,
                    lambda,
                );
                assert_eq!(got_u, ref_u, "warm n={n} lambda={lambda} rung mismatch");
                assert_eq!(
                    got_e.to_bits(),
                    ref_e.to_bits(),
                    "warm n={n} lambda={lambda} expected_real mismatch"
                );
            }
        }

        // Fallback cases for `slot > u32::MAX` and `depth > INLINE_DEPTHS` must
        // transparently spill to `*_general` with bit-identical results.
        let deep_conf = [0.91f32, 0.87, 0.82, 0.76, 0.70, 0.65, 0.60, 0.55, 0.50];
        let fallback_lanes = [
            SplitLaneInput {
                slot: usize::MAX - 3,
                generation: 1,
                ceiling: 10,
                confidence: &deep_conf,
            },
            SplitLaneInput {
                slot: 4,
                generation: 2,
                ceiling: 10,
                confidence: &deep_conf,
            },
        ];
        let fallback_packeds = [3usize, 6, 12, 20];
        let (got_exp, got_mat) = ctrl.causal_rung_matrix(&fallback_lanes, &fallback_packeds);
        let (ref_exp, ref_mat) =
            ctrl.causal_rung_matrix_general(&fallback_lanes, &fallback_packeds, None, usize::MAX);
        for u in 0..fallback_packeds.len() {
            assert_eq!(got_exp[u].to_bits(), ref_exp[u].to_bits());
        }
        for idx in 0..got_mat.len() {
            assert_eq!(got_mat[idx].to_bits(), ref_mat[idx].to_bits());
        }
    }

    #[test]
    fn slot_calibration_does_not_double_count_unit_prior() {
        let mut ctrl = SplitDepthController::new();
        let conf = [0.50f32; 7];
        let surv = [0.50f32, 0.50, 0.50, 0.25, 0.25, 0.20, 0.20];
        // Warm population at d = 4 (`raw = 0.5^5 = 0.03125`, `actual = 0.25` -> clamped 4.0).
        for round in 0..80 {
            ctrl.observe_round(
                1,
                8,
                1_200,
                50,
                4_500,
                true,
                5,
                &[SplitLaneOutcome {
                    slot: 1 + (round % 4),
                    generation: 1,
                    offered: 7,
                    accepted: 5,
                    confidence: &conf,
                    survival: Some(&surv),
                }],
            );
        }
        let pop_before = ctrl.calibration_factor(99, 1, 4);
        assert!(
            pop_before > 3.5,
            "expected warmed pop_factor > 3.5, got {pop_before}"
        );
        // One matching observation on a brand-new slot must stay anchored near `pop_before`
        // rather than getting dragged toward 1.0 by a hidden `(1.0, 1.0)` slot prior.
        ctrl.observe_round(
            1,
            8,
            1_200,
            50,
            4_500,
            true,
            5,
            &[SplitLaneOutcome {
                slot: 42,
                generation: 7,
                offered: 7,
                accepted: 5,
                confidence: &conf,
                survival: Some(&surv),
            }],
        );
        let slot_after = ctrl.calibration_factor(42, 7, 4);
        assert!(
            slot_after >= pop_before - 0.05,
            "fresh slot with matching observation dropped from {pop_before} to {slot_after}"
        );
    }

    #[test]
    fn scheduled_selector_refreshes_stale_rung_and_backs_off_dominated_rung() {
        let mut ctrl = SplitDepthController::new();
        let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let high_conf = [0.95f32; 7];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        }];
        for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            assert_eq!(c.reason, SplitVerifyReason::CostCalibration);
            let emitted = if c.packed == 8 { 6 } else { 2 };
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
        }
        let mut saw_refresh_at = None;
        for step in 1..=SPLIT_REFRESH_INTERVAL_STEPS {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            if c.reason == SplitVerifyReason::CostCalibration {
                assert_eq!(c.packed, 2);
                saw_refresh_at = Some(step);
            }
            let emitted = if c.packed == 8 { 6 } else { 2 };
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
        }
        assert_eq!(saw_refresh_at, Some(SPLIT_REFRESH_INTERVAL_STEPS));
        // Dominated `packed = 2` (2 tok vs 6 tok at identical latency) backs off to 128 steps.
        for _ in 0..SPLIT_REFRESH_INTERVAL_STEPS {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            assert_ne!(c.reason, SplitVerifyReason::CostCalibration);
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, 6, &[]);
        }
        let mut second_refresh = false;
        for _ in 0..SPLIT_REFRESH_INTERVAL_STEPS {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            if c.reason == SplitVerifyReason::CostCalibration && c.packed == 2 {
                second_refresh = true;
            }
            let emitted = if c.packed == 8 { 6 } else { 2 };
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
        }
        assert!(
            second_refresh,
            "expected dominated rung refresh after 2x interval"
        );
    }

    #[test]
    fn lambda_for_scales_proportionally_for_partial_batch_cohorts() {
        let mut ctrl = SplitDepthController::new();
        let conf = [0.8f32; 7];
        let outcomes: Vec<SplitLaneOutcome<'_>> = (0..16)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 1,
                offered: 4,
                accepted: 3,
                confidence: &conf,
                survival: None,
            })
            .collect();
        for _ in 0..16 {
            ctrl.observe_round(16, 128, 2_000, 100, 18_000, true, 64, &outcomes);
        }
        let full = ctrl.lambda_for(16, 16);
        let half = ctrl.lambda_for(16, 8);
        assert!(
            ((half / full) - 0.5).abs() < 1e-6,
            "expected half-cohort lambda ratio 0.5, got {}",
            half / full
        );
    }

    #[test]
    fn non_steady_refresh_clears_pending_refresh_without_poisoning_next_steady_round() {
        let mut ctrl = SplitDepthController::new();
        let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let high_conf = [0.95f32; 7];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        }];
        for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            let emitted = if c.packed == 8 { 6 } else { 2 };
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, emitted, &[]);
        }
        for step in 1..SPLIT_REFRESH_INTERVAL_STEPS {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            assert_ne!(c.reason, SplitVerifyReason::CostCalibration, "step {step}");
            ctrl.observe_round(1, c.packed, 1_200, 50, 4_000, true, 6, &[]);
        }
        let refresh = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
        assert_eq!(refresh.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(refresh.packed, 2);
        // Non-steady completion (e.g. lazy capture) clears `pending_refresh` without backing off.
        ctrl.observe_round(1, 2, 1_200, 50, 40_000, false, 1, &[]);
        assert_eq!(ctrl.batch_stats(1).and_then(|b| b.pending_refresh), None);
        assert_eq!(
            ctrl.batch_stats(1)
                .and_then(|b| b.rung(2))
                .map_or(0, |r| r.backoff),
            0
        );
        // A later ordinary steady round at `packed = 2` must not be treated as that refresh probe.
        ctrl.observe_round(1, 2, 1_200, 50, 4_000, true, 1, &[]);
        assert_eq!(
            ctrl.batch_stats(1)
                .and_then(|b| b.rung(2))
                .map_or(0, |r| r.backoff),
            0
        );
    }

    #[test]
    fn steady_refresh_decays_stale_verify_weight_and_resets_rung_rate() {
        let mut ctrl = SplitDepthController::new();
        let graphs = [verify_graph(1, 2), verify_graph(1, 8)];
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let high_conf = [0.95f32; 7];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        }];
        for _ in 0..(graphs.len() * SPLIT_COST_PROBE_SAMPLES) {
            let c = ctrl.choose_verify_graph_scheduled(1, &lane, &refs);
            let verify_us = if c.packed == 8 { 20_000 } else { 40_000 };
            let emitted = if c.packed == 8 { 6 } else { 2 };
            ctrl.observe_round(1, c.packed, 1_000, 50, verify_us, true, emitted, &[]);
        }
        for _ in 0..32 {
            ctrl.observe_round(1, 2, 1_000, 50, 40_000, true, 2, &[]);
        }
        {
            let b = ctrl.batch_stats_or_insert_mut(1);
            b.rung_or_insert_mut(2).backoff = 2;
            b.pending_refresh = Some(2);
        }
        // After regime recovery, `packed = 2` completes much faster (4 ms vs 40 ms).
        ctrl.observe_round(1, 2, 1_000, 50, 4_000, true, 2, &[]);
        let mean_verify = ctrl
            .batch_stats(1)
            .unwrap()
            .rung(2)
            .unwrap()
            .verify_us
            .mean_us;
        assert!(
            mean_verify < 12_000.0,
            "refresh must weight fresh verify latency 80/20, got {mean_verify}"
        );
        assert_eq!(
            ctrl.batch_stats(1)
                .and_then(|b| b.rung(2))
                .map_or(0, |r| r.backoff),
            0
        );
    }

    #[test]
    fn high_tail_confidence_bins_separate_deterministic_from_prose_in_top_quartile() {
        let mut ctrl = SplitDepthController::new();
        let code = [0.985f32; 7];
        let prose = [0.78f32; 7];
        for round in 0..64 {
            let (conf, accepted) = if round % 2 == 0 {
                (&code[..], 7usize)
            } else {
                (&prose[..], 3usize)
            };
            ctrl.observe_round(
                1,
                8,
                1_200,
                50,
                10_000,
                true,
                accepted + 1,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted,
                    confidence: conf,
                    survival: None,
                }],
            );
        }
        let c_code = ctrl.conditional_confidence(1, 0.985);
        let c_prose = ctrl.conditional_confidence(1, 0.78);
        assert!(
            c_code > 0.94 && c_prose < 0.82 && (c_code - c_prose) > 0.14,
            "8-bin tail must separate 0.985 ({c_code:.3}) from 0.78 ({c_prose:.3})"
        );
    }

    #[test]
    fn choose_hetero_verify_graph_causal_makespan_probing_filtration_and_below_local_floor() {
        let ctrl = SplitDepthController::new();
        let graphs: Vec<NamedSpecGraph> = [64, 109, 182, 395, 512]
            .into_iter()
            .map(|p| verify_graph(64, p))
            .collect();
        let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();

        let confs = vec![[0.92f32, 0.85, 0.55, 0.35, 0.28, 0.10, 0.05]; 64];
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &confs[slot],
            })
            .collect();

        // 1. Long prefill (185 ms) harvests free drafts up to `P=512` (180 ms <= 185 ms).
        //    Short prefill (62 ms) caps at `P=182` (90 ms) instead of stretching to `P=395` (145 ms).
        let full_times = |g: &NamedSpecGraph| match g.graph.packed {
            64 => Some(55_000.0),
            109 => Some(70_000.0),
            182 => Some(90_000.0),
            395 => Some(145_000.0),
            512 => Some(180_000.0),
            _ => None,
        };
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(185_000.0), full_times)
                .packed,
            512
        );
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(62_000.0), full_times)
                .packed,
            182
        );

        // 2. Unmeasured rung `P=395` behind a long prefill (160 ms) is probed once
        //    because `verify_u (90 ms) < prefill (160 ms)` and `delta_e(182 -> 395) > 0`.
        let missing_395 = |g: &NamedSpecGraph| match g.graph.packed {
            109 => Some(70_000.0),
            182 => Some(90_000.0),
            _ => None,
        };
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(
                64,
                &lanes,
                &cands,
                Some(160_000.0),
                missing_395
            )
            .packed,
            395
        );

        // 3. Strict `\mathcal{F}_{P_u}` filtration invariance: at `P=182`, mutating
        //    unadmitted depths `d=3..7` (`0.999` vs `0.001`) must produce bit-identical choices.
        let mut hi_confs = confs.clone();
        let mut lo_confs = confs.clone();
        for row in &mut hi_confs {
            row[3] = 0.999;
            row[4] = 0.999;
            row[5] = 0.999;
            row[6] = 0.999;
        }
        for row in &mut lo_confs {
            row[3] = 0.001;
            row[4] = 0.001;
            row[5] = 0.001;
            row[6] = 0.001;
        }
        let hi_lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &hi_confs[slot],
            })
            .collect();
        let lo_lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &lo_confs[slot],
            })
            .collect();
        let c_hi = ctrl.choose_hetero_verify_graph_causal(
            64,
            &hi_lanes,
            &cands,
            Some(62_000.0),
            full_times,
        );
        let c_lo = ctrl.choose_hetero_verify_graph_causal(
            64,
            &lo_lanes,
            &cands,
            Some(62_000.0),
            full_times,
        );
        assert_eq!(c_hi.packed, 182);
        assert_eq!(c_lo.packed, 182);
        assert_eq!(
            c_hi.expected_emitted.to_bits(),
            c_lo.expected_emitted.to_bits()
        );

        // 4. Below-`local_floor` rung (`P=384 < 512` on `b256`) still computes exact
        //    `delta_e(384 -> 512) > 0` so C1024 upgrades cleanly from 384 to 512.
        let b256_graphs: Vec<NamedSpecGraph> = [384, 512, 768, 1024, 1536, 2048]
            .into_iter()
            .map(|p| verify_graph(256, p))
            .collect();
        let b256_cands: Vec<&NamedSpecGraph> = b256_graphs.iter().collect();
        let b256_confs = vec![[0.92f32, 0.86, 0.78, 0.65, 0.50, 0.35, 0.20]; 256];
        let b256_lanes: Vec<SplitLaneInput<'_>> = (0..256)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &b256_confs[slot],
            })
            .collect();
        let b256_times = |g: &NamedSpecGraph| match g.graph.packed {
            384 => Some(138_000.0),
            512 => Some(158_000.0),
            768 => Some(200_000.0),
            1024 => Some(244_000.0),
            1536 => Some(330_000.0),
            2048 => Some(418_000.0),
            _ => None,
        };
        let chosen_b256 = ctrl.choose_hetero_verify_graph_causal(
            256,
            &b256_lanes,
            &b256_cands,
            Some(120_000.0),
            b256_times,
        );
        assert!(
            chosen_b256.packed >= 512,
            "must upgrade past below-local_floor rung P=384 when P=512 improves rate, got {}",
            chosen_b256.packed
        );
    }

    #[test]
    fn choose_hetero_verify_graph_causal_adapts_without_polluting_steady_timing() {
        let mut ctrl = SplitDepthController::new();
        // Seed pure-decode steady timing for `b64` rungs first.
        for &(p, v_us) in &[
            (96, 62_000),
            (128, 70_000),
            (192, 90_000),
            (256, 112_000),
            (384, 159_000),
            (512, 209_000),
        ] {
            ctrl.observe_round(64, p, 6_000, 100, v_us, true, 128, &[]);
        }
        let steady_before = ctrl.measured_total_us(64, 128).unwrap();

        let graphs: Vec<NamedSpecGraph> = [96, 128, 192, 256, 384, 512]
            .into_iter()
            .map(|p| verify_graph(64, p))
            .collect();
        let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let raw_conf = [0.91f32, 0.89, 0.86, 0.82, 0.78, 0.74, 0.70];
        let outcomes: Vec<SplitLaneOutcome<'_>> = (0..64)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 1,
                offered: 7,
                accepted: 1,
                confidence: &raw_conf,
                survival: None,
            })
            .collect();
        // Train via non-steady `HeteroSplit` observations (with huge 450ms sibling prefill).
        for _ in 0..16 {
            ctrl.observe_round(64, 128, 6_000, 100, 450_000, false, 128, &outcomes);
        }
        // Pure-decode `verify_us` must be completely untouched by `steady = false`.
        let steady_after = ctrl.measured_total_us(64, 128).unwrap();
        assert_eq!(steady_before.to_bits(), steady_after.to_bits());

        // Adapted selector shrinks to tight rung `<= 128` behind a short prefill.
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &raw_conf,
            })
            .collect();
        let choice =
            ctrl.choose_hetero_verify_graph_causal(64, &lanes, &cands, Some(50_000.0), |g| {
                ctrl.measured_total_us(64, g.graph.packed)
            });
        assert!(
            choice.packed <= 128,
            "calibrated HeteroSplit selector must shrink under over-confident drafts, got {}",
            choice.packed
        );
    }

    #[test]
    fn ember_hetero_split_vs_spec_width_one_cold_ramp_and_churn_ab_c256_to_c2048() {
        // Deterministic A/B benchmark across C256..C2048 comparing Ember's current
        // `SpecWidthOne` (`1` tok/lane) against causal `HeteroSplit` during cold
        // ramp + 15% continuous cold-arrival churn.
        let mut seed = 0x2008_cafe_beef_u64;
        let mut next_f64 = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let configs: &[(&str, usize, &[usize], &[u64], u64)] = &[
            (
                "C256-b64",
                64,
                &[96, 128, 192, 256, 384, 512],
                &[68_000, 76_000, 96_000, 118_000, 165_000, 215_000],
                52_000,
            ),
            (
                "C512-b128",
                128,
                &[192, 256, 384, 512, 768, 1024],
                &[95_000, 108_000, 138_000, 170_000, 235_000, 300_000],
                75_000,
            ),
            (
                "C1024-b256",
                256,
                &[384, 512, 768, 1024, 1536, 2048],
                &[138_000, 158_000, 200_000, 244_000, 330_000, 418_000],
                110_000,
            ),
            (
                "C2048-b512",
                512,
                &[768, 1024, 1536, 2048, 3072, 4096],
                &[208_000, 238_000, 298_000, 358_000, 480_000, 602_000],
                170_000,
            ),
        ];

        for &(label, batch, packeds, verify_us, w1_us) in configs {
            let graphs: Vec<NamedSpecGraph> =
                packeds.iter().map(|&p| verify_graph(batch, p)).collect();
            let cands: Vec<&NamedSpecGraph> = graphs.iter().collect();
            let timing_for = |g: &NamedSpecGraph| -> Option<f64> {
                packeds
                    .iter()
                    .position(|&p| p == g.graph.packed)
                    .map(|i| verify_us[i] as f64)
            };
            let mut ctrl = SplitDepthController::new();
            let mut gens = vec![1i64; batch];
            let mut slot_hard: Vec<bool> = (0..batch).map(|s| s % 10 < 3).collect();

            let mut w1_toks = 0usize;
            let mut w1_total_us = 0u128;
            let mut hs_toks = 0usize;
            let mut hs_total_us = 0u128;
            let mut total_lanes = 0usize;

            for wave in 0..120usize {
                let active_lanes = if wave < 20 {
                    (batch / 4).max(16)
                } else if wave < 40 {
                    batch / 2
                } else {
                    batch
                };
                if wave > 0 && wave % 8 == 0 {
                    for s in 0..active_lanes {
                        if next_f64() < 0.15 {
                            gens[s] += 1;
                            slot_hard[s] = next_f64() < 0.45;
                        }
                    }
                }
                // Mix of suffix prefills (60%) and cold prompt prefills (40%).
                let prefill_us = if next_f64() < 0.60 {
                    verify_us[1]
                } else {
                    verify_us[3].saturating_add(25_000)
                };
                let prop_us = 6_000u64;

                let mut conf_arr = Vec::with_capacity(active_lanes);
                let mut true_accept = Vec::with_capacity(active_lanes);
                for &hard in slot_hard.iter().take(active_lanes) {
                    let base_raw = if hard { 0.84f32 } else { 0.90f32 };
                    let row = [
                        base_raw,
                        base_raw * 0.98,
                        base_raw * 0.96,
                        base_raw * 0.94,
                        base_raw * 0.92,
                        base_raw * 0.90,
                        base_raw * 0.88,
                    ];
                    let step_true = if hard {
                        [0.58, 0.42, 0.30, 0.22, 0.16, 0.12, 0.08]
                    } else {
                        [0.86, 0.72, 0.58, 0.46, 0.36, 0.28, 0.20]
                    };
                    let mut acc = 0usize;
                    for &p_step in &step_true {
                        if next_f64() < p_step {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    conf_arr.push(row);
                    true_accept.push(acc);
                }
                let lane_inputs: Vec<SplitLaneInput<'_>> = (0..active_lanes)
                    .map(|s| SplitLaneInput {
                        slot: s,
                        generation: gens[s],
                        ceiling: 8,
                        confidence: &conf_arr[s],
                    })
                    .collect();

                let choice = ctrl.choose_hetero_verify_graph_causal(
                    batch,
                    &lane_inputs,
                    &cands,
                    Some((prefill_us + prop_us) as f64),
                    timing_for,
                );
                let mut draft_order: Vec<(f64, usize)> = Vec::with_capacity(active_lanes * 7);
                for (s, row) in conf_arr.iter().enumerate() {
                    let mut prod = 1.0f64;
                    for &c in row {
                        prod *= f64::from(c);
                        draft_order.push((prod, s));
                    }
                }
                draft_order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut offered = vec![0usize; active_lanes];
                let extra = choice
                    .packed
                    .saturating_sub(active_lanes)
                    .min(draft_order.len());
                for &(_, s) in &draft_order[..extra] {
                    offered[s] += 1;
                }
                let hs_emit: usize = (0..active_lanes)
                    .map(|s| 1 + true_accept[s].min(offered[s]))
                    .sum();
                let v_us = verify_us[choice.index];
                let hs_wave_us = v_us.max(prefill_us + prop_us);
                let w1_wave_us = w1_us.max(prefill_us);

                let outcomes: Vec<SplitLaneOutcome<'_>> = (0..active_lanes)
                    .map(|s| SplitLaneOutcome {
                        slot: s,
                        generation: gens[s],
                        offered: offered[s],
                        accepted: true_accept[s].min(offered[s]),
                        confidence: &conf_arr[s],
                        survival: None,
                    })
                    .collect();
                ctrl.observe_round(
                    batch,
                    choice.packed,
                    prop_us,
                    100,
                    hs_wave_us.saturating_sub(prop_us),
                    false,
                    hs_emit,
                    &outcomes,
                );

                if wave >= 20 {
                    w1_toks += active_lanes;
                    w1_total_us += u128::from(w1_wave_us);
                    hs_toks += hs_emit;
                    hs_total_us += u128::from(hs_wave_us);
                    total_lanes += active_lanes;
                }
            }

            let w1_rate = (w1_toks as f64) / ((w1_total_us as f64) * 1e-6);
            let hs_rate = (hs_toks as f64) / ((hs_total_us as f64) * 1e-6);
            let hs_tok_per_lane = (hs_toks as f64) / (total_lanes as f64);
            eprintln!(
                "Ember HeteroSplit vs SpecWidthOne [{label}]: SpecWidthOne={w1_rate:.1} tok/s (1.00 tok/lane) -> HeteroSplit={hs_rate:.1} tok/s ({hs_tok_per_lane:.2} tok/lane) | speedup={:.2}x",
                hs_rate / w1_rate,
            );
            assert!(
                hs_rate > w1_rate * 1.85,
                "[{label}] HeteroSplit must deliver >1.85x decode throughput over SpecWidthOne during mixed hetero waves (w1={w1_rate:.1}, hs={hs_rate:.1})"
            );
            assert!(
                hs_tok_per_lane > 2.0,
                "[{label}] HeteroSplit must sustain >2.0 tok/lane vs SpecWidthOne's 1.0 (got {hs_tok_per_lane:.2})"
            );
        }
    }
}
