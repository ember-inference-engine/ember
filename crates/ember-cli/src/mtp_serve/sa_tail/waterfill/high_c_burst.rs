//! High-C (`C=256..1024`, `B=64..256` lanes/rank) Heterogeneous SA-16 +
//! Grammar-Forced Waterfill Burst Planner & Single-Pass Throughput Rung Selector.
//!
//! At high DP4-EP4 concurrency (`C=512..1024`), GDDR7 MoE weight bandwidth is
//! already saturated per decode step, while a coding-agent swarm is strongly
//! bimodal: a subset of lanes hit exact code/tool suffix matches (`SA-16`) or
//! deterministic JSON/DSML schema spans (`forced_draft_tokens`) with `> 90%`
//! token acceptance, while concurrent prose/reasoning lanes sit at `35–60%`
//! DSpark confidence.
//!
//! This module (`0` `unsafe`, zero steady-state allocations via
//! [`HighCBurstScratch`] + [`plan_high_c_hetero_waterfill_into`] /
//! [`choose_high_c_burst_rung_into`]):
//! 1. Compacts low-confidence unmatched lanes down to `1..2` tokens — even
//!    when per-step DSpark confidence vectors are absent (falling back cleanly
//!    to geometric `dspark_hazard_fallback`) — and reallocates reclaimed packed
//!    budget tokens directly to high-survival SA-16 & grammar-forced burst lanes
//!    (up to `W = 16` tokens/lane).
//! 2. Preserves **strict causal prefix monotonicity** on every lane (every
//!    step's priority score is monotonically non-increasing along depth `d`),
//!    guaranteeing valid prefix allocation and unbiased speculative rejection
//!    sampling under optional interactive QoS boosts.
//! 3. Evaluates all candidate signed packed verifier rungs `[(packed_cap, step_us)]`
//!    in a single sorted pass to select the exact fleet-throughput-maximizing
//!    `E[accepted(P)] / step_us(P)` rung and reports exact uplift vs. uniform
//!    allocation.

#![allow(dead_code)]

use std::cmp::Ordering;

use anyhow::{ensure, Result};

use crate::mtp_serve::split_depth::{fast_min_cal, sanitized_conf, SplitDepthController};

/// Default maximum total tokens allocated to a single burst lane (`1 + D + E = 16`).
pub(crate) const DEFAULT_HIGH_C_MAX_BURST_WIDTH: usize = 16;
/// Default minimum suffix match length identifying a strong SA burst lane.
pub(crate) const DEFAULT_STRONG_SA_MATCH_MIN_LEN: u16 = 4;
/// Default survival prior for deterministic grammar/tool-call forced tokens.
pub(crate) const DEFAULT_FORCED_TOKEN_SURVIVAL: f64 = 0.995;
/// Default priority multiplier for interactive QoS lanes under packed contention.
pub(crate) const DEFAULT_INTERACTIVE_PRIORITY_BOOST: f64 = 1.25;

/// Policy governing High-C heterogeneous SA-16 / grammar-forced waterfill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HighCBurstConfig {
    /// Maximum total tokens (`1 + drafts`) allowed per lane (`<= 16`).
    pub(crate) max_burst_width: usize,
    /// Minimum width retained on unmatched lanes before they yield all drafts
    /// (`1` allows full compaction to `D=0`; `2` keeps at least 1 draft).
    pub(crate) min_unmatched_width: usize,
    /// Minimum SA suffix match length to count a lane as a strong SA burst lane.
    pub(crate) strong_sa_match_min_len: u16,
    /// Survival probability assigned to deterministic grammar-forced tokens `(0, 1]`.
    pub(crate) forced_token_survival: f64,
    /// Marginal priority multiplier (`>= 1.0`) for interactive QoS lanes.
    /// Does NOT inflate reported `expected_accepted_tokens` (which always sums
    /// true unweighted survival probabilities).
    pub(crate) interactive_priority_boost: f64,
    /// Minimum unweighted survival probability below which an unmatched lane's
    /// draft step is eligible for proactive compaction when packed budget is full.
    pub(crate) compact_survival_floor: f64,
}

impl Default for HighCBurstConfig {
    fn default() -> Self {
        Self {
            max_burst_width: DEFAULT_HIGH_C_MAX_BURST_WIDTH,
            min_unmatched_width: 1,
            strong_sa_match_min_len: DEFAULT_STRONG_SA_MATCH_MIN_LEN,
            forced_token_survival: DEFAULT_FORCED_TOKEN_SURVIVAL,
            interactive_priority_boost: DEFAULT_INTERACTIVE_PRIORITY_BOOST,
            compact_survival_floor: 0.01,
        }
    }
}

impl HighCBurstConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.max_burst_width >= 2 && self.max_burst_width <= 64,
            "max_burst_width ({}) must be in 2..=64",
            self.max_burst_width
        );
        ensure!(
            self.min_unmatched_width >= 1 && self.min_unmatched_width <= self.max_burst_width,
            "min_unmatched_width ({}) must be in 1..={}",
            self.min_unmatched_width,
            self.max_burst_width
        );
        ensure!(
            self.forced_token_survival.is_finite()
                && self.forced_token_survival > 0.0
                && self.forced_token_survival <= 1.0,
            "forced_token_survival ({}) must be finite in (0, 1]",
            self.forced_token_survival
        );
        ensure!(
            self.interactive_priority_boost.is_finite()
                && self.interactive_priority_boost >= 1.0
                && self.interactive_priority_boost <= 8.0,
            "interactive_priority_boost ({}) must be finite in [1, 8]",
            self.interactive_priority_boost
        );
        ensure!(
            self.compact_survival_floor.is_finite()
                && self.compact_survival_floor >= 0.0
                && self.compact_survival_floor < 1.0,
            "compact_survival_floor ({}) must be finite in [0, 1)",
            self.compact_survival_floor
        );
        Ok(())
    }
}

/// Borrowed per-lane input for High-C heterogeneous waterfill planning.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HighCBurstLane<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: i64,
    /// Legal Phase-1 base ceiling (`1..=prop_depth + 1`).
    pub(crate) base_ceiling: usize,
    /// Legal Phase-2 ceiling (`1..=verify_width`).
    pub(crate) legal_phase2_ceiling: usize,
    /// Whether this lane carries interactive QoS priority.
    pub(crate) is_interactive: bool,
    /// Optional per-position Phase-1 DSpark confidences (`0..prop_depth`).
    /// When empty, geometric `dspark_hazard_fallback` is used so High-C
    /// compaction still functions even without live confidence vectors.
    pub(crate) dspark_conf: &'a [f32],
    /// Geometric per-step DSpark survival fallback when `dspark_conf` is empty.
    pub(crate) dspark_hazard_fallback: f64,
    /// Available SA-16 tail extension tokens following DSpark (`0..=E`).
    pub(crate) sa_extra_len: usize,
    /// Matched suffix length (`0` if unmatched).
    pub(crate) sa_match_len: u16,
    /// Prefix of `sa_extra_len` where all suffix occurrences agree.
    pub(crate) sa_agree_len: usize,
    /// Calibrated consistent SA per-token survival hazard.
    pub(crate) sa_hazard_cons: f64,
    /// Calibrated post-divergence SA per-token survival hazard.
    pub(crate) sa_hazard_div: f64,
    /// Deterministic grammar-forced tokens immediately extending the lane.
    pub(crate) grammar_forced_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandKind {
    Dspark,
    SaTail,
    GrammarForced,
}

#[derive(Debug, Clone, Copy)]
struct BurstCand {
    /// Monotonically non-increasing priority score used for greedy selection.
    priority_bits: u64,
    /// True unweighted survival probability `P(accept >= d + 1)` for exact
    /// expected accepted token accounting.
    true_survival: f64,
    row: u32,
    depth: u16,
    slot: u32,
    kind: CandKind,
}

impl BurstCand {
    #[inline]
    fn cmp_desc(&self, other: &Self) -> Ordering {
        other
            .priority_bits
            .cmp(&self.priority_bits)
            .then_with(|| self.depth.cmp(&other.depth))
            .then_with(|| self.slot.cmp(&other.slot))
            .then_with(|| self.row.cmp(&other.row))
    }
}

/// Reusable scratch buffer eliminating per-round heap allocations across wide
/// High-C cohorts (`B = 64..512`).
#[derive(Clone, Debug, Default)]
pub(crate) struct HighCBurstScratch {
    cands: Vec<BurstCand>,
    /// Unmatched candidates pruned from `cands` by `compact_survival_floor`,
    /// retained exclusively so [`compute_uniform_baseline`] accounts for their
    /// exact survival probability without inflating `uplift_bps_vs_uniform`.
    pruned_baseline: Vec<(u32, u16, f64)>,
    lane_max_lens: Vec<usize>,
    lane_dspark_end: Vec<usize>,
    lane_sa_end: Vec<usize>,
    uniform_prefix_sum: Vec<f64>,
}

/// Summary telemetry for one High-C heterogeneous waterfill allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct HighCBurstStats {
    pub(crate) row_count: usize,
    pub(crate) packed_cap: usize,
    pub(crate) total_allocated_tokens: usize,
    pub(crate) total_sa_tokens: usize,
    pub(crate) total_forced_tokens: usize,
    pub(crate) burst_lanes: usize,
    pub(crate) compacted_unmatched_lanes: usize,
    pub(crate) expected_accepted_tokens: f64,
    pub(crate) uniform_baseline_expected_tokens: f64,
    /// Signed basis-point uplift vs. uniform per-lane depth at the same `packed_cap`.
    pub(crate) uplift_bps_vs_uniform: i32,
}

/// Concrete per-lane allocation produced by [`plan_high_c_hetero_waterfill`].
#[derive(Debug, Clone, Default)]
pub(crate) struct HighCBurstPlan {
    pub(crate) alloc_lens: Vec<usize>,
    pub(crate) sa_lens: Vec<usize>,
    pub(crate) forced_lens: Vec<usize>,
    pub(crate) stats: HighCBurstStats,
}

/// Candidate signed packed verifier rung evaluated by [`choose_high_c_burst_rung`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HighCBurstRungCandidate {
    pub(crate) packed_cap: usize,
    pub(crate) est_step_us: f64,
}

/// Throughput-optimal signed packed verifier rung chosen for a High-C cohort.
#[derive(Debug, Clone)]
pub(crate) struct HighCBurstRungChoice {
    pub(crate) rung_index: usize,
    pub(crate) packed_cap: usize,
    pub(crate) est_step_us: f64,
    pub(crate) expected_tok_per_sec: f64,
    pub(crate) plan: HighCBurstPlan,
}

/// Populate `scratch.cands` with strictly-causal per-step candidates for all
/// `lanes`, returning the exact total maximum feasible tokens across all lanes.
fn build_candidates(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    config: HighCBurstConfig,
    calibration: Option<&SplitDepthController>,
    scratch: &mut HighCBurstScratch,
) -> usize {
    let row_count = lanes.len();
    let prop_width = prop_depth + 1;
    scratch.cands.clear();
    scratch.pruned_baseline.clear();
    scratch.lane_max_lens.clear();
    scratch.lane_dspark_end.clear();
    scratch.lane_sa_end.clear();
    scratch.lane_max_lens.reserve(row_count);
    scratch.lane_dspark_end.reserve(row_count);
    scratch.lane_sa_end.reserve(row_count);

    let mut total_max = 0usize;
    let mut factors_stack = [1.0f64; 16];
    let mut factors_heap: Vec<f64> = if prop_depth > factors_stack.len() {
        vec![1.0f64; prop_depth]
    } else {
        Vec::new()
    };

    for (row, lane) in lanes.iter().enumerate() {
        let base_lim = lane.base_ceiling.clamp(1, prop_width);
        let phase2_cap = lane.legal_phase2_ceiling.min(config.max_burst_width).max(1);
        let dspark_limit = base_lim.min(phase2_cap);
        let can_extend = base_lim == prop_width && phase2_cap > prop_width;
        let sa_avail = if can_extend {
            lane.sa_extra_len.min(phase2_cap.saturating_sub(prop_width))
        } else {
            0
        };
        let sa_end = dspark_limit + sa_avail;
        // Grammar-forced extensions follow the Phase-1 proposal prefix, so
        // they must obey the same `can_extend` guard as SA extensions and
        // never violate a truncated `base_ceiling` (e.g. near `max_tokens` or
        // EOS/stop ceilings).
        let forced_avail = if can_extend {
            lane.grammar_forced_tokens
                .min(phase2_cap.saturating_sub(sa_end))
        } else {
            0
        };
        let max_len = (sa_end + forced_avail).min(phase2_cap).max(1);

        scratch.lane_max_lens.push(max_len);
        scratch.lane_dspark_end.push(dspark_limit);
        scratch.lane_sa_end.push(sa_end);
        total_max = total_max.saturating_add(max_len);

        if max_len <= 1 {
            continue;
        }

        let d_limit = max_len - 1;
        let dspark_steps = d_limit.min(dspark_limit - 1);
        let factors: &[f64] = if let Some(ctrl) = calibration {
            let dst = if dspark_steps <= factors_stack.len() {
                &mut factors_stack[..dspark_steps]
            } else {
                &mut factors_heap[..dspark_steps]
            };
            ctrl.fill_lane_calibration_factors(lane.slot, lane.generation, dst);
            dst
        } else {
            &[]
        };

        let prio_boost = if lane.is_interactive {
            config.interactive_priority_boost
        } else {
            1.0
        };
        let fallback_h = sanitized_conf(lane.dspark_hazard_fallback as f32);
        let h_cons = sanitized_conf(lane.sa_hazard_cons as f32);
        let h_div = sanitized_conf(lane.sa_hazard_div as f32).min(h_cons);
        let is_unmatched = !lane.is_interactive && sa_avail == 0 && forced_avail == 0;

        let mut raw = 1.0f64;
        let mut cal = 1.0f64;
        let mut prev_prio = f64::INFINITY;
        let mut pruned_unmatched = false;

        for d in 0..d_limit {
            let (next_cal, kind) = if d < dspark_steps {
                let sc = lane
                    .dspark_conf
                    .get(d)
                    .copied()
                    .map(sanitized_conf)
                    .unwrap_or(fallback_h);
                raw = if d == 0 { sc } else { raw * sc };
                let f = factors.get(d).copied().unwrap_or(1.0);
                (fast_min_cal(cal, raw * f), CandKind::Dspark)
            } else if d < sa_end - 1 {
                let sa_step = d - dspark_steps;
                let h_sa = if sa_step < lane.sa_agree_len {
                    h_cons
                } else {
                    h_div
                };
                (fast_min_cal(cal, cal * h_sa), CandKind::SaTail)
            } else {
                // Deterministic grammar-forced extension step: near-1.0 step
                // transition conditional on reaching this position.
                (
                    fast_min_cal(cal, cal * config.forced_token_survival),
                    CandKind::GrammarForced,
                )
            };

            if !next_cal.is_finite() || next_cal <= 0.0 {
                break;
            }
            cal = next_cal;
            if pruned_unmatched
                || (is_unmatched
                    && (1 + d) >= config.min_unmatched_width
                    && cal < config.compact_survival_floor)
            {
                // Pruned from active waterfill compaction, but preserved in
                // `pruned_baseline` so uniform-baseline telemetry stays exact.
                pruned_unmatched = true;
                scratch.pruned_baseline.push((row as u32, d as u16, cal));
                continue;
            }

            // Strictly monotone priority score guarantees that taking ANY
            // prefix of sorted candidates forms a valid causal prefix on every lane.
            let mut prio = (cal * prio_boost).min(prev_prio);
            if !prio.is_finite() || prio <= 0.0 {
                break;
            }
            // Guarantee exact bit-level monotonicity even under FP rounding.
            if prio > prev_prio {
                prio = prev_prio;
            }
            prev_prio = prio;

            scratch.cands.push(BurstCand {
                priority_bits: prio.to_bits(),
                true_survival: cal,
                row: row as u32,
                depth: d as u16,
                slot: u32::try_from(lane.slot).unwrap_or(u32::MAX),
                kind,
            });
        }
    }

    total_max
}

/// Compute exact uniform-allocation baseline expected accepted tokens for the
/// same `packed_cap` (`base_depth = packed_cap / row_count`, distributing the
/// remainder `packed_cap % row_count` to the lowest-index feasible lanes),
/// including any unmatched candidates pruned by `compact_survival_floor`.
fn compute_uniform_baseline(
    row_count: usize,
    packed_cap: usize,
    scratch: &HighCBurstScratch,
) -> f64 {
    if row_count == 0 || packed_cap <= row_count {
        return row_count as f64;
    }
    let extra = packed_cap - row_count;
    let base_extra = extra / row_count;
    let rem = extra % row_count;
    let mut expected = row_count as f64;
    for c in &scratch.cands {
        let r = c.row as usize;
        let allowed_extra = base_extra + usize::from(r < rem);
        if (c.depth as usize) < allowed_extra {
            expected += c.true_survival;
        }
    }
    for &(row, depth, survival) in &scratch.pruned_baseline {
        let r = row as usize;
        let allowed_extra = base_extra + usize::from(r < rem);
        if (depth as usize) < allowed_extra {
            expected += survival;
        }
    }
    expected
}

/// Materialize per-lane allocations from the top `extra_budget` sorted
/// candidates in `scratch.cands` directly into reusable `out` buffers (zero
/// steady-state heap allocations once warmed).
fn materialize_plan_into(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    packed_cap: usize,
    config: HighCBurstConfig,
    scratch: &HighCBurstScratch,
    out: &mut HighCBurstPlan,
) {
    let row_count = lanes.len();
    debug_assert!(packed_cap >= row_count);
    let prop_width = prop_depth + 1;
    out.alloc_lens.clear();
    out.alloc_lens.resize(row_count, 1usize);
    out.sa_lens.clear();
    out.sa_lens.resize(row_count, 0usize);
    out.forced_lens.clear();
    out.forced_lens.resize(row_count, 0usize);

    if row_count == 0 || packed_cap == row_count {
        out.stats = HighCBurstStats {
            row_count,
            packed_cap,
            total_allocated_tokens: row_count,
            expected_accepted_tokens: row_count as f64,
            uniform_baseline_expected_tokens: row_count as f64,
            ..HighCBurstStats::default()
        };
        return;
    }

    let take = (packed_cap - row_count).min(scratch.cands.len());
    let mut expected = row_count as f64;
    for c in &scratch.cands[..take] {
        let r = c.row as usize;
        out.alloc_lens[r] += 1;
        expected += c.true_survival;
        match c.kind {
            CandKind::Dspark => {}
            CandKind::SaTail => out.sa_lens[r] += 1,
            CandKind::GrammarForced => out.forced_lens[r] += 1,
        }
    }

    let mut total_allocated = 0usize;
    let mut total_sa = 0usize;
    let mut total_forced = 0usize;
    let mut burst_lanes = 0usize;
    let mut compacted_unmatched = 0usize;
    for (row, lane) in lanes.iter().enumerate() {
        let len = out.alloc_lens[row];
        let sa = out.sa_lens[row];
        let forced = out.forced_lens[row];
        total_allocated += len;
        total_sa += sa;
        total_forced += forced;
        if (sa + forced) > 0
            && (len >= prop_width + 4 || lane.sa_match_len >= config.strong_sa_match_min_len)
        {
            burst_lanes += 1;
        }
        if lane.sa_extra_len == 0
            && lane.grammar_forced_tokens == 0
            && len < lane.base_ceiling.min(prop_width)
        {
            compacted_unmatched += 1;
        }
    }

    let uniform = compute_uniform_baseline(row_count, packed_cap, scratch);
    let uplift_bps = if uniform > 0.0 {
        (((expected / uniform) - 1.0) * 10_000.0).round() as i32
    } else {
        0
    };

    out.stats = HighCBurstStats {
        row_count,
        packed_cap,
        total_allocated_tokens: total_allocated,
        total_sa_tokens: total_sa,
        total_forced_tokens: total_forced,
        burst_lanes,
        compacted_unmatched_lanes: compacted_unmatched,
        expected_accepted_tokens: expected,
        uniform_baseline_expected_tokens: uniform,
        uplift_bps_vs_uniform: uplift_bps,
    };
}

/// Zero-steady-state-allocation High-C heterogeneous waterfill planner writing
/// into caller-reused `out` buffers. Refuses `packed_cap < lanes.len()` so
/// `alloc_lens.iter().sum() <= packed_cap` always holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_high_c_hetero_waterfill_into(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    packed_cap: usize,
    config: HighCBurstConfig,
    calibration: Option<&SplitDepthController>,
    scratch: &mut HighCBurstScratch,
    out: &mut HighCBurstPlan,
) -> Result<()> {
    config.validate()?;
    ensure!(
        packed_cap >= lanes.len(),
        "packed_cap ({packed_cap}) must be >= lanes.len() ({})",
        lanes.len()
    );
    if lanes.is_empty() || packed_cap == lanes.len() {
        materialize_plan_into(lanes, prop_depth, packed_cap, config, scratch, out);
        return Ok(());
    }

    let _total_max = build_candidates(lanes, prop_depth, config, calibration, scratch);
    let extra_budget = packed_cap - lanes.len();
    if scratch.cands.len() > extra_budget {
        scratch
            .cands
            .select_nth_unstable_by(extra_budget, |a, b| a.cmp_desc(b));
    }
    materialize_plan_into(lanes, prop_depth, packed_cap, config, scratch, out);
    Ok(())
}

/// Compute the strictly-causal High-C heterogeneous SA-16 + grammar-forced
/// waterfill allocation for one packed budget `packed_cap`.
pub(crate) fn plan_high_c_hetero_waterfill(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    packed_cap: usize,
    config: HighCBurstConfig,
    calibration: Option<&SplitDepthController>,
    scratch: &mut HighCBurstScratch,
) -> Result<HighCBurstPlan> {
    let mut plan = HighCBurstPlan::default();
    plan_high_c_hetero_waterfill_into(
        lanes,
        prop_depth,
        packed_cap,
        config,
        calibration,
        scratch,
        &mut plan,
    )?;
    Ok(plan)
}

/// Evaluate all candidate signed packed verifier rungs in a single sorted pass,
/// writing the winning plan into reusable `out_plan` (zero steady-state
/// allocations) and returning `(rung_index, packed_cap, est_step_us, expected_tok_per_sec)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_high_c_burst_rung_into(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    rungs: &[HighCBurstRungCandidate],
    config: HighCBurstConfig,
    calibration: Option<&SplitDepthController>,
    scratch: &mut HighCBurstScratch,
    out_plan: &mut HighCBurstPlan,
) -> Result<Option<(usize, usize, f64, f64)>> {
    config.validate()?;
    if lanes.is_empty() || rungs.is_empty() {
        return Ok(None);
    }

    let _total_max = build_candidates(lanes, prop_depth, config, calibration, scratch);
    scratch.cands.sort_unstable_by(|a, b| a.cmp_desc(b));

    // Prefix sums of true unweighted survival so any rung `P` evaluates in O(1)!
    scratch.uniform_prefix_sum.clear();
    scratch.uniform_prefix_sum.reserve(scratch.cands.len() + 1);
    scratch.uniform_prefix_sum.push(lanes.len() as f64);
    let mut acc = lanes.len() as f64;
    for c in &scratch.cands {
        acc += c.true_survival;
        scratch.uniform_prefix_sum.push(acc);
    }

    let mut best: Option<(usize, f64, HighCBurstRungCandidate)> = None;
    for (idx, &rung) in rungs.iter().enumerate() {
        if rung.packed_cap < lanes.len() || !rung.est_step_us.is_finite() || rung.est_step_us <= 0.0
        {
            continue;
        }
        let take = (rung.packed_cap - lanes.len()).min(scratch.cands.len());
        let expected = scratch.uniform_prefix_sum[take];
        let tok_per_sec = (expected * 1_000_000.0) / rung.est_step_us;
        let wins = match best {
            None => true,
            Some((_, best_tps, best_rung)) => {
                tok_per_sec > best_tps
                    || (tok_per_sec == best_tps && rung.packed_cap < best_rung.packed_cap)
            }
        };
        if wins {
            best = Some((idx, tok_per_sec, rung));
        }
    }

    let Some((rung_index, expected_tok_per_sec, chosen)) = best else {
        return Ok(None);
    };
    materialize_plan_into(
        lanes,
        prop_depth,
        chosen.packed_cap,
        config,
        scratch,
        out_plan,
    );
    Ok(Some((
        rung_index,
        chosen.packed_cap,
        chosen.est_step_us,
        expected_tok_per_sec,
    )))
}

/// Evaluate all candidate signed packed verifier rungs in a single sorted pass
/// and choose the rung maximizing expected fleet throughput
/// `E[accepted(P)] / est_step_us(P)`.
pub(crate) fn choose_high_c_burst_rung(
    lanes: &[HighCBurstLane<'_>],
    prop_depth: usize,
    rungs: &[HighCBurstRungCandidate],
    config: HighCBurstConfig,
    calibration: Option<&SplitDepthController>,
    scratch: &mut HighCBurstScratch,
) -> Result<Option<HighCBurstRungChoice>> {
    let mut plan = HighCBurstPlan::default();
    let Some((rung_index, packed_cap, est_step_us, expected_tok_per_sec)) =
        choose_high_c_burst_rung_into(
            lanes,
            prop_depth,
            rungs,
            config,
            calibration,
            scratch,
            &mut plan,
        )?
    else {
        return Ok(None);
    };
    Ok(Some(HighCBurstRungChoice {
        rung_index,
        packed_cap,
        est_step_us,
        expected_tok_per_sec,
        plan,
    }))
}

#[cfg(test)]
mod tests;
