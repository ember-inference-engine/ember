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
//! historical depth prior mean_c[d] from strictly prior rounds.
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

/// Steady samples collected per `(batch, packed)` verify rung before trusting
/// its measured mean over cost-calibration exploration.
pub(crate) const SPLIT_COST_PROBE_SAMPLES: usize = 2;

/// Inline lane budget for zero-allocation hot-path frontier simulation.
const INLINE_LANES: usize = 64;
/// Inline draft depth budget covering standard `D = 7` DSpark packages.
const INLINE_DEPTHS: usize = 7;

/// Population calibration decay (equivalent window ~256 updates).
const POP_CAL_DECAY: f64 = 255.0 / 256.0;
/// Per-slot calibration decay (equivalent window ~32 updates).
const SLOT_CAL_DECAY: f64 = 31.0 / 32.0;
/// Dinkelbach rate EWMA decay (equivalent window ~64 rounds).
const RATE_DECAY: f64 = 63.0 / 64.0;
/// Timing EWMA cap (steady-state smoothing window).
const TIME_WINDOW_CAP: f64 = 64.0;
/// Calibration factor bounds preventing extreme distortion on noisy samples.
const CAL_FACTOR_MIN: f64 = 0.10;
const CAL_FACTOR_MAX: f64 = 1.50;
/// Prior weight anchoring a cold slot's depth estimate to the population ratio.
const SLOT_PRIOR_WEIGHT: f64 = 2.0;
/// Cold-start prior for mean marginal draft confidence at depth `d` when
/// forecasting across a multi-token rung gap without peeking ahead.
const CONF_PRIOR_INIT: f64 = 0.65;
const CONF_PRIOR_MIN: f64 = 0.05;
const CONF_PRIOR_MAX: f64 = 0.99;

/// Whether `EMBER_MTP_SPLIT` explicitly disables two-phase split execution.
///
/// Split execution activates automatically only on packages that declare a
/// validated split family (`packed-proposal*` + `packed-verify*`). Setting
/// `EMBER_MTP_SPLIT=0|off|false|no` keeps an A/B package on its fused
/// `packed-speculative*` graphs without changing the binary or package.
#[must_use]
pub(crate) fn split_disabled_by_env() -> bool {
    let Ok(raw) = std::env::var("EMBER_MTP_SPLIT") else {
        return false;
    };
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// Why [`SplitDepthController::choose_verify_graph`] selected a verify rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitVerifyReason {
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
    depths: Vec<DecayedRatio>,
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
#[derive(Clone, Debug, Default)]
pub(crate) struct SplitDepthController {
    /// Global per-depth cumulative survival / cumulative confidence ratio.
    population: Vec<DecayedRatio>,
    /// Historical per-depth mean raw confidence (used for causal multi-token
    /// rung-gap forecasting so un-admitted confidences are never inspected).
    conf_prior: Vec<DecayedMean>,
    /// Per-physical-slot calibration keyed by request generation.
    slots: Vec<Option<SlotCalibration>>,
    /// Measured phase-1 (`packed-proposal`) latency per captured batch `B`.
    draft_us: BTreeMap<usize, RunningTime>,
    /// Measured midpoint (sync + confidence read + decision + TP agreement)
    /// latency per captured batch `B`.
    mid_us: BTreeMap<usize, RunningTime>,
    /// Measured phase-2 (`packed-verify`) latency per `(B, P)`.
    verify_us: BTreeMap<(usize, usize), RunningTime>,
    /// Measured exposed non-GPU host overhead outside `draft + mid + verify`
    /// per captured batch `B` (0 on pipelined C1; non-zero on serial C4–C32).
    host_us: BTreeMap<usize, RunningTime>,
    /// Online Dinkelbach throughput rate (`tokens / us`) per batch `B`.
    rates: BTreeMap<usize, RateEstimate>,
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
    }

    fn mean_confidence(&self, depth: usize) -> f64 {
        self.conf_prior
            .get(depth)
            .copied()
            .unwrap_or_default()
            .mean()
    }

    fn calibration_factor(&self, slot: usize, generation: i64, depth: usize) -> f64 {
        let pop = self.population.get(depth).copied().unwrap_or_default();
        let pop_factor = pop.factor();
        let Some(slot_cal) = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == generation)
        else {
            return pop_factor;
        };
        let Some(&est) = slot_cal.depths.get(depth) else {
            return pop_factor;
        };
        if est.weight <= 0.0 {
            return pop_factor;
        }
        // Blend slot-local estimate with population prior so a cold slot
        // inherits population D6/D7 calibration immediately and adapts as it
        // accumulates verified trials.
        let blended_actual = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
        let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
        if blended_predicted > 1e-6 {
            (blended_actual / blended_predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
        } else {
            pop_factor
        }
    }

    /// Estimated total round time (`draft + mid + verify(B, P) + host`) in microseconds.
    #[must_use]
    pub(crate) fn estimated_total_us(&self, batch: usize, packed: usize) -> f64 {
        let draft = self
            .draft_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(1_200.0, |t| t.mean_us);
        let mid = self
            .mid_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(60.0, |t| t.mean_us);
        let verify = self.estimated_verify_us(batch, packed);
        let host = self
            .host_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(0.0, |t| t.mean_us);
        (draft + mid + verify + host).max(1.0)
    }

    fn estimated_verify_us(&self, batch: usize, packed: usize) -> f64 {
        if let Some(t) = self
            .verify_us
            .get(&(batch, packed))
            .filter(|t| t.samples > 0)
        {
            return t.mean_us.max(1.0);
        }
        // Ordinary least-squares interpolation across measured rungs for `batch`.
        let mut count = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut last = (0usize, 0.0f64);
        for (&(b, p), t) in &self.verify_us {
            if b == batch && t.samples > 0 {
                count += 1;
                sum_x += p as f64;
                sum_y += t.mean_us;
                last = (p, t.mean_us);
            }
        }
        if count >= 2 {
            let mx = sum_x / count as f64;
            let my = sum_y / count as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&(b, p), t) in &self.verify_us {
                if b == batch && t.samples > 0 {
                    let dx = p as f64 - mx;
                    num += dx * (t.mean_us - my);
                    den += dx * dx;
                }
            }
            if den > 1e-9 {
                let slope = (num / den).max(1.0);
                let intercept = my - slope * mx;
                return (intercept + slope * packed as f64).max(100.0);
            }
        }
        if count == 1 && last.0 > 0 {
            let scale = 0.5 + 0.5 * (packed as f64 / last.0 as f64);
            return (last.1 * scale).max(100.0);
        }
        // Cold-boot fallback before any verify timing exists: strictly monotone
        // in `packed` with a realistic DSV4.1 slope.
        4_000.0 + 400.0 * packed as f64
    }

    fn lambda_for(&self, batch: usize, lane_count: usize) -> f64 {
        if let Some(rate) = self.rates.get(&batch) {
            return rate.rate();
        }
        // Conservative cold-start throughput prior (tok/us) scaled by active
        // lanes until the first steady round updates `self.rates[batch]`.
        let approx_tok = (lane_count as f64) * 3.5;
        let approx_us = 4_500.0 + 1_200.0 * (lane_count as f64);
        approx_tok / approx_us
    }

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
        if candidates.len() == 1 || lane_count == 0 {
            let packed = candidates[0].graph.packed;
            let expected = self.expected_emitted_single_budget(lanes, packed);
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
        // covers the whole ceiling), smallest unmeasured rung first so boot
        // calibration stays bounded and fast. Depends only on sample counts and
        // host ceilings (zero dependence on round `t`'s sampled drafts).
        for (index, cand) in candidates.iter().enumerate() {
            let p = cand.graph.packed;
            let samples = self.verify_us.get(&(batch, p)).map_or(0, |t| t.samples);
            if samples >= SPLIT_COST_PROBE_SAMPLES {
                continue;
            }
            let prev_covers_ceiling =
                index > 0 && candidates[index - 1].graph.packed >= total_ceiling;
            if !prev_covers_ceiling {
                return SplitVerifyChoice {
                    index,
                    packed: p,
                    expected_emitted: self.expected_emitted_single_budget(lanes, p),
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
                expected_emitted: self.expected_emitted_single_budget(lanes, p),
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
        let (chosen_index, expected_emitted) =
            self.choose_causal_stopping_rung(batch, lanes, candidates, total_ceiling, lambda);

        let chosen_p = candidates[chosen_index].graph.packed;
        let chosen_us = self.estimated_total_us(batch, chosen_p);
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

    fn choose_causal_stopping_rung(
        &self,
        batch: usize,
        lanes: &[SplitLaneInput<'_>],
        candidates: &[&NamedSpecGraph],
        total_ceiling: usize,
        lambda: f64,
    ) -> (usize, f64) {
        let lane_count = lanes.len();
        let mut ceilings_stack = [1usize; INLINE_LANES];
        let mut ceilings_heap: Vec<usize> = Vec::new();
        let ceilings: &mut [usize] = if lane_count <= INLINE_LANES {
            &mut ceilings_stack[..lane_count]
        } else {
            ceilings_heap.resize(lane_count, 1);
            &mut ceilings_heap
        };
        let mut lengths_stack = [1usize; INLINE_LANES];
        let mut lengths_heap: Vec<usize> = Vec::new();
        let lengths: &mut [usize] = if lane_count <= INLINE_LANES {
            &mut lengths_stack[..lane_count]
        } else {
            lengths_heap.resize(lane_count, 1);
            &mut lengths_heap
        };
        let mut surv_raw_stack = [1.0f64; INLINE_LANES];
        let mut surv_raw_heap: Vec<f64> = Vec::new();
        let surv_raw: &mut [f64] = if lane_count <= INLINE_LANES {
            &mut surv_raw_stack[..lane_count]
        } else {
            surv_raw_heap.resize(lane_count, 1.0);
            &mut surv_raw_heap
        };
        let mut prev_cal_stack = [1.0f64; INLINE_LANES];
        let mut prev_cal_heap: Vec<f64> = Vec::new();
        let prev_cal: &mut [f64] = if lane_count <= INLINE_LANES {
            &mut prev_cal_stack[..lane_count]
        } else {
            prev_cal_heap.resize(lane_count, 1.0);
            &mut prev_cal_heap
        };

        for (i, lane) in lanes.iter().enumerate() {
            let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            ceilings[i] = lane.ceiling.clamp(1, max_avail + 1);
        }

        let mut p_real = lane_count;
        let mut expected_real = lane_count as f64;
        let mut chosen_u = 0usize;

        let mut v_lens_stack = [1usize; INLINE_LANES];
        let mut v_lens_heap: Vec<usize> = Vec::new();
        let v_lens: &mut [usize] = if lane_count <= INLINE_LANES {
            &mut v_lens_stack[..lane_count]
        } else {
            v_lens_heap.resize(lane_count, 1);
            &mut v_lens_heap
        };
        let mut v_surv_stack = [1.0f64; INLINE_LANES];
        let mut v_surv_heap: Vec<f64> = Vec::new();
        let v_surv: &mut [f64] = if lane_count <= INLINE_LANES {
            &mut v_surv_stack[..lane_count]
        } else {
            v_surv_heap.resize(lane_count, 1.0);
            &mut v_surv_heap
        };
        let mut v_cal_stack = [1.0f64; INLINE_LANES];
        let mut v_cal_heap: Vec<f64> = Vec::new();
        let v_cal: &mut [f64] = if lane_count <= INLINE_LANES {
            &mut v_cal_stack[..lane_count]
        } else {
            v_cal_heap.resize(lane_count, 1.0);
            &mut v_cal_heap
        };

        for u in 0..candidates.len() {
            let p_u = candidates[u].graph.packed;
            // Advance the true GPU-allocator frontier up to `p_u`. Every step
            // strictly inside `p_u` is already committed once we reach rung `u`.
            while p_real < p_u {
                let mut best: Option<(usize, f64)> = None;
                let mut best_bits = i64::MIN;
                let mut best_len = usize::MAX;
                let mut best_slot = usize::MAX;
                for i in 0..lane_count {
                    let cur_len = lengths[i];
                    if cur_len >= ceilings[i] {
                        continue;
                    }
                    let d = cur_len - 1;
                    let c = sanitized_conf(lanes[i].confidence[d]);
                    let prob = surv_raw[i] * c;
                    let bits = ordered_f64_bits(prob);
                    let slot = lanes[i].slot;
                    let better = match best {
                        None => true,
                        Some(_) => {
                            bits > best_bits
                                || (bits == best_bits
                                    && (cur_len < best_len
                                        || (cur_len == best_len && slot < best_slot)))
                        }
                    };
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
                    self.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
                let cal = prev_cal[winner].min((prob * factor).clamp(0.0, 1.0));
                prev_cal[winner] = cal;
                expected_real += cal;
                p_real += 1;
            }
            chosen_u = u;

            if u + 1 >= candidates.len() || p_u >= total_ceiling {
                break;
            }

            // Decide whether to upgrade from `P_u` to `P_{u+1}` using ONLY
            // `\mathcal{F}_{P_u - L}`:
            //   - admitted `(lengths, surv_raw, prev_cal)` at `P_u`
            //   - each lane's immediate causal frontier confidence `confidence[lengths[i] - 1]`
            //   - historical `mean_confidence(d)` for any deeper step `d >= lengths[i]`.
            let t_u = self.estimated_total_us(batch, p_u);
            v_lens.copy_from_slice(lengths);
            v_surv.copy_from_slice(surv_raw);
            v_cal.copy_from_slice(prev_cal);

            let max_p_tail = candidates
                .last()
                .map_or(p_u, |c| c.graph.packed)
                .min(total_ceiling);
            let mut p_cur = p_u;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            let mut upgrade = false;

            while p_cur < max_p_tail {
                let mut best: Option<(usize, f64)> = None;
                let mut best_bits = i64::MIN;
                let mut best_len = usize::MAX;
                let mut best_slot = usize::MAX;
                for i in 0..lane_count {
                    let cur_len = v_lens[i];
                    if cur_len >= ceilings[i] {
                        continue;
                    }
                    let d = cur_len - 1;
                    // Strictly causal: read round `t`'s confidence ONLY at the
                    // immediate frontier (`cur_len == lengths[i]`); deeper
                    // positions use strictly historical prior mean confidence.
                    let c = if cur_len == lengths[i] {
                        sanitized_conf(lanes[i].confidence[d])
                    } else {
                        self.mean_confidence(d)
                    };
                    let prob = v_surv[i] * c;
                    let bits = ordered_f64_bits(prob);
                    let slot = lanes[i].slot;
                    let better = match best {
                        None => true,
                        Some(_) => {
                            bits > best_bits
                                || (bits == best_bits
                                    && (cur_len < best_len
                                        || (cur_len == best_len && slot < best_slot)))
                        }
                    };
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
                let d = v_lens[winner] - 1;
                v_surv[winner] = prob;
                v_lens[winner] += 1;
                let factor =
                    self.calibration_factor(lanes[winner].slot, lanes[winner].generation, d);
                let cal = v_cal[winner].min((prob * factor).clamp(0.0, 1.0));
                v_cal[winner] = cal;
                delta_e += cal;
                p_cur += 1;

                while next_idx < candidates.len()
                    && (p_cur == candidates[next_idx].graph.packed || p_cur == max_p_tail)
                {
                    let t_v = self.estimated_total_us(batch, candidates[next_idx].graph.packed);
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

    fn expected_emitted_single_budget(&self, lanes: &[SplitLaneInput<'_>], packed: usize) -> f64 {
        if lanes.is_empty() {
            return 0.0;
        }
        let dummy = [packed];
        let mut out = [0.0f64; 1];
        self.simulate_allocator_into(lanes, &dummy, packed, &mut out);
        out[0]
    }

    /// Exact causal prefix frontier simulation matching
    /// `PreparedCausalPrefixAllocation` (`causal_prefix.py:42-56`).
    ///
    /// Uses inline stack storage for the common `L <= 64, D <= 7` serving path
    /// and spills cleanly to heap only for wider horizons or larger waves.
    fn simulate_allocator_into(
        &self,
        lanes: &[SplitLaneInput<'_>],
        budgets: &[usize],
        max_p: usize,
        out: &mut [f64],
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

        if lane_count <= INLINE_LANES && max_depth <= INLINE_DEPTHS {
            let mut cum_raw = [0.0f64; INLINE_LANES * INLINE_DEPTHS];
            let mut cum_cal = [0.0f64; INLINE_LANES * INLINE_DEPTHS];
            let mut lengths = [1usize; INLINE_LANES];
            let mut ceilings = [1usize; INLINE_LANES];
            let mut slots = [0usize; INLINE_LANES];
            self.fill_curves(
                lanes,
                max_depth,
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
                &mut lengths[..lane_count],
                &ceilings[..lane_count],
                &slots[..lane_count],
                budgets,
                max_p,
                out,
            );
        } else {
            let stride = max_depth.max(1);
            let mut cum_raw = vec![0.0f64; lane_count * stride];
            let mut cum_cal = vec![0.0f64; lane_count * stride];
            let mut lengths = vec![1usize; lane_count];
            let mut ceilings = vec![1usize; lane_count];
            let mut slots = vec![0usize; lane_count];
            self.fill_curves(
                lanes,
                stride,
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
                &mut lengths,
                &ceilings,
                &slots,
                budgets,
                max_p,
                out,
            );
        }
    }

    fn fill_curves(
        &self,
        lanes: &[SplitLaneInput<'_>],
        stride: usize,
        cum_raw: &mut [f64],
        cum_cal: &mut [f64],
        ceilings: &mut [usize],
        slots: &mut [usize],
    ) {
        for (i, lane) in lanes.iter().enumerate() {
            let avail = lane.confidence.len().min(stride);
            let ceiling = lane.ceiling.clamp(1, avail + 1);
            ceilings[i] = ceiling;
            slots[i] = lane.slot;
            let mut raw = 1.0f64;
            let mut prev_cal = 1.0f64;
            let base = i * stride;
            for d in 0..ceiling.saturating_sub(1) {
                let c = f64::from(lane.confidence[d]);
                let clamped = if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                raw *= clamped;
                let factor = self.calibration_factor(lane.slot, lane.generation, d);
                let cal = prev_cal.min((raw * factor).clamp(0.0, 1.0));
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
        if steady {
            self.draft_us.entry(batch).or_default().observe(draft_us);
            self.mid_us.entry(batch).or_default().observe(mid_us);
            self.verify_us
                .entry((batch, packed))
                .or_default()
                .observe(verify_us);
            if extra_host_us > 0 || self.host_us.contains_key(&batch) {
                self.host_us
                    .entry(batch)
                    .or_default()
                    .observe(extra_host_us);
            }
            self.rates
                .entry(batch)
                .or_insert(RateEstimate {
                    tokens: emitted as f64 * 4.0,
                    micros: total_us as f64 * 4.0,
                })
                .observe(emitted, total_us);
        }

        // Update historical `conf_prior[d]` across all drafted depths of this
        // completed round (strictly in `\mathcal{F}_{t-1}` for future rounds,
        // eliminating selection bias on deeper rung-gap forecasts), while
        // keeping cumulative survival calibration strictly on verified depths
        // (`0..offered`) with non-negative survival validation.
        let max_conf_d = outcomes
            .iter()
            .map(|o| o.confidence.len())
            .max()
            .unwrap_or(0)
            .min(MAX_SPECULATIVE_DRAFTS);
        let max_d = outcomes
            .iter()
            .map(|o| o.offered.min(o.confidence.len()))
            .max()
            .unwrap_or(0)
            .min(MAX_SPECULATIVE_DRAFTS);
        if max_conf_d == 0 {
            return;
        }
        self.ensure_population(max_conf_d.max(max_d));

        let mut pop_actual = [0.0f64; INLINE_DEPTHS];
        let mut pop_pred = [0.0f64; INLINE_DEPTHS];
        let mut pop_count = [0usize; INLINE_DEPTHS];
        let mut pop_conf = [0.0f64; INLINE_DEPTHS];
        let mut pop_conf_count = [0usize; INLINE_DEPTHS];
        let mut pop_actual_heap: Vec<f64> = Vec::new();
        let mut pop_pred_heap: Vec<f64> = Vec::new();
        let mut pop_count_heap: Vec<usize> = Vec::new();
        let mut pop_conf_heap: Vec<f64> = Vec::new();
        let mut pop_conf_count_heap: Vec<usize> = Vec::new();
        let cap_d = max_conf_d.max(max_d);
        let use_heap = cap_d > INLINE_DEPTHS;
        if use_heap {
            pop_actual_heap.resize(cap_d, 0.0);
            pop_pred_heap.resize(cap_d, 0.0);
            pop_count_heap.resize(cap_d, 0);
            pop_conf_heap.resize(cap_d, 0.0);
            pop_conf_count_heap.resize(cap_d, 0);
        }

        for outcome in outcomes {
            let conf_len = outcome.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
            for d in 0..conf_len {
                let clamped = sanitized_conf(outcome.confidence[d]);
                if use_heap {
                    pop_conf_heap[d] += clamped;
                    pop_conf_count_heap[d] += 1;
                } else {
                    pop_conf[d] += clamped;
                    pop_conf_count[d] += 1;
                }
            }
            let verified = outcome.offered.min(conf_len);
            if verified == 0 {
                continue;
            }
            if self.slots.len() <= outcome.slot {
                self.slots.resize_with(outcome.slot + 1, || None);
            }
            let slot_entry = match &mut self.slots[outcome.slot] {
                Some(entry) if entry.generation == outcome.generation => entry,
                slot_opt => {
                    *slot_opt = Some(SlotCalibration {
                        generation: outcome.generation,
                        depths: vec![DecayedRatio::default(); verified],
                    });
                    slot_opt.as_mut().expect("just initialized")
                }
            };
            if slot_entry.depths.len() < verified {
                slot_entry.depths.resize(verified, DecayedRatio::default());
            }

            let mut raw = 1.0f64;
            for d in 0..verified {
                let clamped = sanitized_conf(outcome.confidence[d]);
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
                slot_entry.depths[d].observe(actual, raw, SLOT_CAL_DECAY);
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
            }
            if conf_count > 0 {
                self.conf_prior[d].observe(conf_sum / conf_count as f64, POP_CAL_DECAY);
            }
        }
    }
}

#[inline]
fn sanitized_conf(raw: f32) -> f64 {
    let c = f64::from(raw);
    if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn run_frontier_loop(
    lane_count: usize,
    stride: usize,
    cum_raw: &[f64],
    cum_cal: &[f64],
    lengths: &mut [usize],
    ceilings: &[usize],
    slots: &[usize],
    budgets: &[usize],
    max_p: usize,
    out: &mut [f64],
) {
    let mut expected = lane_count as f64;
    let mut filled = vec![false; budgets.len()];
    for (idx, &budget) in budgets.iter().enumerate() {
        if budget <= lane_count {
            out[idx] = expected;
            filled[idx] = true;
        }
    }
    let total_extra: usize = ceilings.iter().map(|&c| c.saturating_sub(1)).sum();
    let max_steps = max_p.saturating_sub(lane_count).min(total_extra);
    for step in 0..max_steps {
        let mut best_lane: Option<usize> = None;
        let mut best_bits = i64::MIN;
        let mut best_len = usize::MAX;
        let mut best_slot = usize::MAX;
        for i in 0..lane_count {
            let cur_len = lengths[i];
            if cur_len >= ceilings[i] {
                continue;
            }
            let d = cur_len - 1;
            let bits = ordered_f64_bits(cum_raw[i * stride + d]);
            let slot = slots[i];
            let better = match best_lane {
                None => true,
                Some(_) => {
                    bits > best_bits
                        || (bits == best_bits
                            && (cur_len < best_len || (cur_len == best_len && slot < best_slot)))
                }
            };
            if better {
                best_lane = Some(i);
                best_bits = bits;
                best_len = cur_len;
                best_slot = slot;
            }
        }
        let Some(winner) = best_lane else {
            break;
        };
        let d = lengths[winner] - 1;
        lengths[winner] += 1;
        expected += cum_cal[winner * stride + d];
        let p_now = lane_count + step + 1;
        for (idx, &budget) in budgets.iter().enumerate() {
            if !filled[idx] && budget == p_now {
                out[idx] = expected;
                filled[idx] = true;
            }
        }
    }
    for (idx, &is_filled) in filled.iter().enumerate() {
        if !is_filled {
            out[idx] = expected;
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
        assert_eq!(seen, vec![2, 2, 3, 3, 4, 4, 6, 6, 8, 8]);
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
}
