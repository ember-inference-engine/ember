//! Exact heterogeneous per-lane geometric water-filling (`h_i^1 ..= h_i^{D_i}`
//! with `h_i in [1e-6, 1 - 1e-6]`) for DP-EP adaptive speculation pricing.
//!
//! Replaces O(`D * L`) full-multiset materialization + `select_nth_unstable`
//! (`448` elements/rank at C256) with two exact, zero-allocation paths backed
//! by lazily boxed [`HeteroScratch`]:
//!
//! 1. **Uniform-depth (`D in {5, 7, 10, 11, 15}`) sorted-lane frontier solver**
//!    (steady-state `W=8/D=7` waves, wide `W=6/D=5` Export 2+ waves with
//!    `lanes >= FRONTIER_D5_MIN_LANES`, and deep High-C / hybrid-SA
//!    `D in {10, 11, 15}` waves): sorts only the `L` lane hazards
//!    (`64` at C256, `512` at C2048), brackets each budget `extra` via
//!    branchless `cmov` (`select_unpredictable`) lockstep binary searches with
//!    quadratic IEEE-754 log2 correction, repairs the `D`-row frontier
//!    `k[0..D]` to exact `f64` optimality (`min(included) >= max(excluded)` in
//!    0–4 steps), and sums exact powers via incremental delta strips
//!    (`k_prev[d]..k_next[d]`) without materializing excluded tails.
//! 2. **Mixed-ceiling & small-batch/narrow-depth branchless 64-bin log-radix
//!    selector** (mixed per-lane `max_tokens` ceilings, `W=4/D=3` waves, and
//!    `W=6/D=5` small batches `< FRONTIER_D5_MIN_LANES` where a single linear
//!    radix pass beats sorting + lockstep binary search): accumulates exact
//!    `(count, sum)` into 64 monotone logarithmic IEEE-754 bins
//!    (`(bits >> 49).saturating_sub(0x1fb8).min(63)`) alongside a 64-bit
//!    per-lane bin mask so boundary resolution skips ~85–90% of lanes with one
//!    bit test.

use std::hint::select_unpredictable;

use super::{
    predict_rank_emit_with_scratch, shrunk_lane_hazard, DpEpLaneHazard, DpEpLaneHazards,
    DpEpRankStepReport, EmitPrediction, RankLaneSummary, MAX_ELECTION_CANDIDATES,
    MAX_INLINE_DRAFTS,
};

const BIN_SHIFT: u32 = 49;
/// `0x3f70_0000_0000_0000 >> 49 = 0x1fb8` -> exact `2^-8 = 0.00390625`.
const BASE_BIN: u64 = 0x1fb8;
/// 64 monotone bins covering `[2^-8, 1.0)` at 8 bins/octave (`< 2^-8` folds into bin 0).
const NUM_BINS: usize = 64;
/// IEEE-754 bit pattern of `1.0f64`.
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;
/// Minimum active lanes per rank for dispatching uniform `D=5` (`W=6`) waves
/// to the sorted-lane frontier solver instead of the 64-bin log-radix selector.
/// Measured off-card via `waterfill_d5_frontier_vs_radix_offcard_ab_c64_to_c2048`
/// (`--release`, 400 iters): below 48 lanes (`C64-b16`, `C128-b32`) the 64-bin
/// log-radix pass outperforms the direct `D=5` frontier solver, while at
/// `C192-b48..C2048-b512` (`lanes >= 48`) the frontier solver leads across all
/// tested widths.
const FRONTIER_D5_MIN_LANES: usize = 48;

/// Lazily boxed reusable scratch storage for heterogeneous per-lane
/// water-filling, keeping [`super::DpEpSpecPolicy`] compact (8 bytes) on
/// uniform workloads while avoiding per-step stack zeroing and heap
/// allocations on heterogeneous workloads.
#[derive(Debug, Default)]
pub(super) struct HeteroScratch {
    /// Sorted inverted hazards (`!h.to_bits()`), boundary-bin buffer, or
    /// large-budget fallback buffer of `!pow.to_bits()`.
    pub(super) slots: Vec<u64>,
    /// Monotone 24-bit fixed-point `-log2(h_i)` for uniform-depth lockstep
    /// frontier search, avoiding repeated per-iteration `neg_log2_u32` calls.
    log2_u32: Vec<u32>,
    /// Active lane exact shrunk hazards `h_i` (mixed-ceiling radix path).
    h: Vec<f64>,
    /// Active lane draft ceilings `d_i` (mixed-ceiling radix path).
    d: Vec<u8>,
    /// 64-bit bitmask of occupied radix bins per lane (mixed-ceiling path).
    mask: Vec<u64>,
}

/// Precomputed geometric survival powers `h^1..=h^{MAX_INLINE_DRAFTS}` and
/// prefix sums shared across all candidates or ranks using the same uniform
/// hazard `h`.
#[derive(Clone, Copy)]
pub(super) struct UniformCurve {
    pows: [f64; MAX_INLINE_DRAFTS],
    prefix: [f64; MAX_INLINE_DRAFTS + 1],
}

impl UniformCurve {
    #[inline(always)]
    pub(super) fn new(h: f64) -> Self {
        let mut pows = [0.0f64; MAX_INLINE_DRAFTS];
        let mut prefix = [0.0f64; MAX_INLINE_DRAFTS + 1];
        let mut p = h;
        let mut s = 0.0f64;
        let mut i = 0usize;
        while i < MAX_INLINE_DRAFTS {
            pows[i] = p;
            s += p;
            prefix[i + 1] = s;
            p *= h;
            i += 1;
        }
        Self { pows, prefix }
    }

    #[inline(always)]
    pub(super) fn predict_rank(
        &self,
        lanes: usize,
        cap_hist: &[u16; MAX_INLINE_DRAFTS + 1],
        total_possible: usize,
        extra: usize,
    ) -> EmitPrediction {
        if extra == 0 || total_possible == 0 {
            return EmitPrediction {
                expected: lanes as f64,
                capacity: lanes,
            };
        }
        let take_total = extra.min(total_possible);
        if lanes > 0 {
            let uniform_d = total_possible / lanes;
            if (1..=MAX_INLINE_DRAFTS).contains(&uniform_d)
                && uniform_d * lanes == total_possible
                && usize::from(cap_hist[uniform_d]) == lanes
            {
                let (full_depths, rem) = if take_total == total_possible {
                    (uniform_d, 0usize)
                } else {
                    let mut r = take_total;
                    let mut q = 0usize;
                    while r >= lanes {
                        r -= lanes;
                        q += 1;
                    }
                    (q, r)
                };
                let mut gain = (lanes as f64) * self.prefix[full_depths];
                if rem > 0 {
                    gain += (rem as f64) * self.pows[full_depths];
                }
                return EmitPrediction {
                    expected: lanes as f64 + gain,
                    capacity: lanes + take_total,
                };
            }
        }
        let mut ge = [0usize; MAX_INLINE_DRAFTS + 1];
        let mut running = 0usize;
        for d in (1..=MAX_INLINE_DRAFTS).rev() {
            running += usize::from(cap_hist[d]);
            ge[d] = running;
        }
        let mut rem = take_total;
        let mut gain = 0.0f64;
        for (d, &avail) in ge[1..=MAX_INLINE_DRAFTS].iter().enumerate() {
            let take = rem.min(avail);
            if take == 0 {
                break;
            }
            gain += (take as f64) * self.pows[d];
            rem -= take;
            if rem == 0 {
                break;
            }
        }
        EmitPrediction {
            expected: lanes as f64 + gain,
            capacity: lanes + take_total,
        }
    }
}

/// Predict total fleet emitted tokens and capacity for a single candidate
/// `(cand_width, cand_packed)` across all active ranks, reusing precomputed
/// [`RankLaneSummary`] histograms and [`UniformCurve`] when applicable.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn predict_fleet_emit_single(
    reports: &[DpEpRankStepReport],
    rank_summaries: &[RankLaneSummary],
    cand_width: usize,
    cand_packed: usize,
    win_width: usize,
    pop_h: f64,
    prior_num: f64,
    observed_hazard: Option<f64>,
    split: bool,
    scratch: &mut Option<Box<HeteroScratch>>,
) -> EmitPrediction {
    let summary_ok = cand_width == win_width && cand_packed >= win_width;
    let fast_curve = observed_hazard
        .filter(|_| summary_ok)
        .map(UniformCurve::new);
    let mut fleet = EmitPrediction::default();
    for (r_idx, r) in reports.iter().enumerate() {
        if r.spec_lanes == 0 {
            continue;
        }
        let local_summary;
        let summary = if let Some(s) = rank_summaries.get(r_idx) {
            s
        } else {
            local_summary = r.spec_lane_hazards.summarize_for(win_width, split);
            &local_summary
        };
        let rank = if summary_ok && summary.has_hist {
            let lanes = summary.lanes as usize;
            let extra = cand_packed.saturating_sub(lanes);
            if let Some(curve) = fast_curve {
                curve.predict_rank(
                    lanes,
                    &summary.cap_hist,
                    summary.total_possible as usize,
                    extra,
                )
            } else if observed_hazard.is_none() && summary.all_same_stats {
                if summary.has_uniform_stats {
                    let h =
                        shrunk_lane_hazard(summary.uniform_succ, summary.uniform_trials, prior_num);
                    UniformCurve::new(h).predict_rank(
                        lanes,
                        &summary.cap_hist,
                        summary.total_possible as usize,
                        extra,
                    )
                } else {
                    EmitPrediction {
                        expected: lanes as f64,
                        capacity: lanes,
                    }
                }
            } else {
                predict_rank_emit_with_scratch(
                    &r.spec_lane_hazards,
                    Some(summary),
                    win_width,
                    cand_packed,
                    pop_h,
                    cand_width,
                    observed_hazard,
                    split,
                    scratch.get_or_insert_with(Default::default),
                )
            }
        } else {
            predict_rank_emit_with_scratch(
                &r.spec_lane_hazards,
                Some(summary),
                win_width,
                cand_packed,
                pop_h,
                cand_width,
                observed_hazard,
                split,
                scratch.get_or_insert_with(Default::default),
            )
        };
        fleet.expected += rank.expected;
        fleet.capacity += rank.capacity;
    }
    fleet
}

// ---------------------------------------------------------------------------
// Path 1: Exact sorted-lane `D`-row frontier water-filling (`D in {5, 7}`).
// ---------------------------------------------------------------------------

#[inline(always)]
fn pow_d(h: f64, d: usize) -> f64 {
    match d {
        0 => h,
        1 => h * h,
        2 => h * h * h,
        3 => {
            let h2 = h * h;
            h2 * h2
        }
        4 => {
            let h2 = h * h;
            h2 * h2 * h
        }
        5 => {
            let h2 = h * h;
            h2 * h2 * h2
        }
        6 => {
            let h2 = h * h;
            h2 * h2 * h2 * h
        }
        7 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4
        }
        8 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h
        }
        9 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h2
        }
        10 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h2 * h
        }
        11 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h4
        }
        12 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h4 * h
        }
        13 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h4 * h2
        }
        14 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            h4 * h4 * h4 * h2 * h
        }
        _ => h.powi((d + 1) as i32),
    }
}

#[inline(always)]
fn sum_pows(h: f64, k: usize) -> f64 {
    match k {
        0 => 0.0,
        1 => h,
        2 => h * (1.0 + h),
        3 => {
            let h2 = h * h;
            h + h2 + h2 * h
        }
        4 => {
            let h2 = h * h;
            (h + h2) * (1.0 + h2)
        }
        5 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            (h + h2) * (1.0 + h2) + h4 * h
        }
        6 => {
            let h2 = h * h;
            let h3 = h2 * h;
            (h + h2 + h3) * (1.0 + h3)
        }
        7 => {
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            (h + h2 + h3) * (1.0 + h4) + h4
        }
        8 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            (h + h2) * (1.0 + h2) * (1.0 + h4)
        }
        9 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            let h8 = h4 * h4;
            (h + h2) * (1.0 + h2) * (1.0 + h4) + h8 * h
        }
        10 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            let h5 = h4 * h;
            ((h + h2) * (1.0 + h2) + h5) * (1.0 + h5)
        }
        11 => {
            let h2 = h * h;
            let h4 = h2 * h2;
            let h5 = h4 * h;
            ((h + h2) * (1.0 + h2) + h5) * (1.0 + h5) + h5 * h5 * h
        }
        12 => {
            let h2 = h * h;
            let h3 = h2 * h;
            let h6 = h3 * h3;
            (h + h2 + h3) * (1.0 + h3) * (1.0 + h6)
        }
        13 => {
            let h2 = h * h;
            let h3 = h2 * h;
            let h6 = h3 * h3;
            (h + h2 + h3) * (1.0 + h3) * (1.0 + h6) + h6 * h6 * h
        }
        14 => {
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            let h7 = h4 * h3;
            ((h + h2 + h3) * (1.0 + h4) + h4) * (1.0 + h7)
        }
        15 => {
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            let h7 = h4 * h3;
            ((h + h2 + h3) * (1.0 + h4) + h4) * (1.0 + h7) + h7 * h7 * h
        }
        _ => {
            let mut sum = 0.0f64;
            let mut pow = h;
            for _ in 0..k {
                sum += pow;
                pow *= h;
            }
            sum
        }
    }
}

/// Maps inverted IEEE-754 bits `!h.to_bits()` (`h in (0.0, 1.0]`) to a
/// strictly monotone non-decreasing 24-bit fixed-point approximation of
/// `-log2(h) * 2^24` with `< 0.5%` relative error (`-0.343 * f * (1 - f)`
/// quadratic mantissa correction, derivative `>= 0.657 > 0` across every
/// exponent boundary).
#[inline(always)]
fn neg_log2_u32(inv_bits: u64) -> u32 {
    let h_bits = !inv_bits;
    let lin = (ONE_BITS.saturating_sub(h_bits) >> 28) as u32;
    let f = u64::from(lin & 0x00ff_ffff);
    let corr = ((((f * ((1u64 << 24) - f)) >> 24) * 22_479) >> 16) as u32;
    lin.saturating_sub(corr)
}

/// Branchless (`cmov`) 2-way lockstep upper bound on ascending-sorted `c` (`!c.is_empty()`).
#[inline(always)]
fn ub2_u32(c: &[u32], t0: u32, t1: u32) -> (usize, usize) {
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut len = c.len();
    while len > 1 {
        let half = len >> 1;
        let m0 = b0 + half;
        let m1 = b1 + half;
        b0 = select_unpredictable(c[m0] <= t0, m0, b0);
        b1 = select_unpredictable(c[m1] <= t1, m1, b1);
        len -= half;
    }
    (b0 + usize::from(c[b0] <= t0), b1 + usize::from(c[b1] <= t1))
}

/// Branchless (`cmov`) 3-way lockstep upper bound on ascending-sorted `c` (`!c.is_empty()`).
#[inline(always)]
fn ub3_u32(c: &[u32], t0: u32, t1: u32, t2: u32) -> (usize, usize, usize) {
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut len = c.len();
    while len > 1 {
        let half = len >> 1;
        let m0 = b0 + half;
        let m1 = b1 + half;
        let m2 = b2 + half;
        b0 = select_unpredictable(c[m0] <= t0, m0, b0);
        b1 = select_unpredictable(c[m1] <= t1, m1, b1);
        b2 = select_unpredictable(c[m2] <= t2, m2, b2);
        len -= half;
    }
    (
        b0 + usize::from(c[b0] <= t0),
        b1 + usize::from(c[b1] <= t1),
        b2 + usize::from(c[b2] <= t2),
    )
}

#[inline(always)]
fn counts_u32_d<const D: usize>(c: &[u32], tau: u32) -> ([usize; D], usize) {
    let mut k = [0usize; D];
    match D {
        5 => {
            let (k0, k1, k2) = ub3_u32(c, tau, tau >> 1, tau / 3);
            let (k3, k4) = ub2_u32(c, tau >> 2, tau / 5);
            k[0] = k0;
            k[1] = k1;
            k[2] = k2;
            k[3] = k3;
            k[4] = k4;
            (k, k0 + k1 + k2 + k3 + k4)
        }
        7 => {
            let (k0, k1, k2) = ub3_u32(c, tau, tau >> 1, tau / 3);
            let (k3, k4) = ub2_u32(c, tau >> 2, tau / 5);
            let (k5, k6) = ub2_u32(c, tau / 6, tau / 7);
            k[0] = k0;
            k[1] = k1;
            k[2] = k2;
            k[3] = k3;
            k[4] = k4;
            k[5] = k5;
            k[6] = k6;
            (k, k0 + k1 + k2 + k3 + k4 + k5 + k6)
        }
        10 => {
            let (k0, k1, k2) = ub3_u32(c, tau, tau >> 1, tau / 3);
            let (k3, k4, k5) = ub3_u32(c, tau >> 2, tau / 5, tau / 6);
            let (k6, k7) = ub2_u32(c, tau / 7, tau >> 3);
            let (k8, k9) = ub2_u32(c, tau / 9, tau / 10);
            k[0] = k0;
            k[1] = k1;
            k[2] = k2;
            k[3] = k3;
            k[4] = k4;
            k[5] = k5;
            k[6] = k6;
            k[7] = k7;
            k[8] = k8;
            k[9] = k9;
            (k, k0 + k1 + k2 + k3 + k4 + k5 + k6 + k7 + k8 + k9)
        }
        11 => {
            let (k0, k1, k2) = ub3_u32(c, tau, tau >> 1, tau / 3);
            let (k3, k4, k5) = ub3_u32(c, tau >> 2, tau / 5, tau / 6);
            let (k6, k7, k8) = ub3_u32(c, tau / 7, tau >> 3, tau / 9);
            let (k9, k10) = ub2_u32(c, tau / 10, tau / 11);
            k[0] = k0;
            k[1] = k1;
            k[2] = k2;
            k[3] = k3;
            k[4] = k4;
            k[5] = k5;
            k[6] = k6;
            k[7] = k7;
            k[8] = k8;
            k[9] = k9;
            k[10] = k10;
            (k, k0 + k1 + k2 + k3 + k4 + k5 + k6 + k7 + k8 + k9 + k10)
        }
        15 => {
            let (k0, k1, k2) = ub3_u32(c, tau, tau >> 1, tau / 3);
            let (k3, k4, k5) = ub3_u32(c, tau >> 2, tau / 5, tau / 6);
            let (k6, k7, k8) = ub3_u32(c, tau / 7, tau >> 3, tau / 9);
            let (k9, k10, k11) = ub3_u32(c, tau / 10, tau / 11, tau / 12);
            let (k12, k13, k14) = ub3_u32(c, tau / 13, tau / 14, tau / 15);
            k[0] = k0;
            k[1] = k1;
            k[2] = k2;
            k[3] = k3;
            k[4] = k4;
            k[5] = k5;
            k[6] = k6;
            k[7] = k7;
            k[8] = k8;
            k[9] = k9;
            k[10] = k10;
            k[11] = k11;
            k[12] = k12;
            k[13] = k13;
            k[14] = k14;
            (
                k,
                k0 + k1 + k2 + k3 + k4 + k5 + k6 + k7 + k8 + k9 + k10 + k11 + k12 + k13 + k14,
            )
        }
        _ => unreachable!("counts_u32_d supports D in {{5, 7, 10, 11, 15}}"),
    }
}

/// Find the exact `D`-row frontier `k[0..D]` on descending-hazard `s`
/// (`s[i] = !h_i.to_bits()`, ascending) such that `sum(k) == extra` and every
/// included `h_i^(d+1)` (`i < k[d]`) is `>=` every excluded `h_i^(d+1)` (`i >= k[d]`).
///
/// Also returns `(lo, c_lo)` as a valid warm-start lower bracket for the next
/// larger `extra`.
#[inline]
fn find_exact_frontier<const D: usize>(
    s: &[u64],
    c_arr: &[u32],
    extra: usize,
    lo_init: u32,
    c_lo_init: usize,
    hi_init: u32,
) -> ([usize; D], u32, usize) {
    let n = s.len();
    let total = n * D;
    if n == 1 {
        let mut k = [0usize; D];
        for slot in k.iter_mut().take(extra) {
            *slot = 1;
        }
        return (k, lo_init, c_lo_init);
    }

    let (mut lo, mut c_lo) = if c_lo_init < extra {
        (lo_init, c_lo_init)
    } else {
        (0, 0)
    };
    let mut hi = hi_init;
    let mut c_hi = total;

    let mut t: u32 = if lo > 0 && c_lo > 0 {
        let est = ((f64::from(lo) * (extra as f64)) / (c_lo as f64)) as u32;
        if est > lo && est < hi {
            est
        } else {
            lo + ((hi - lo) >> 1)
        }
    } else {
        let c_avg = (u64::from(c_arr[n >> 1]) + u64::from(c_arr[n >> 2])) >> 1;
        let t_guess = ((c_avg.saturating_mul(((extra * 16) / n + 8) as u64)) >> 4)
            .min(u64::from(u32::MAX)) as u32;
        if t_guess > lo && t_guess < hi {
            t_guess
        } else {
            lo + ((hi - lo) >> 1)
        }
    };

    let mut best_k = [0usize; D];
    let mut best_sum = 0usize;
    let mut best_diff = usize::MAX;

    for iter in 0..6 {
        let (k, c) = counts_u32_d::<D>(c_arr, t);
        let diff = c.abs_diff(extra);
        if diff < best_diff {
            best_diff = diff;
            best_k = k;
            best_sum = c;
        }
        if diff <= 3 {
            break;
        }
        if c < extra {
            lo = t;
            c_lo = c;
        } else {
            hi = t;
            c_hi = c;
        }
        if c_hi.saturating_sub(c_lo) <= 4 || hi - lo <= (hi >> 7).max(1) {
            break;
        }
        if c_hi > c_lo && iter % 3 != 2 {
            let span = hi - lo;
            let step =
                ((f64::from(span) * ((extra - c_lo) as f64)) / ((c_hi - c_lo) as f64)) as u32;
            let margin = span >> 3;
            t = lo.saturating_add(step).clamp(lo + margin, hi - margin);
        } else {
            t = lo + ((hi - lo) >> 1);
        }
    }

    // Exact `f64` frontier repair using inverted-bit `u64` comparisons
    // (smaller `!bits` == larger `f64` value; `0` = +inf, `u64::MAX` = -inf).
    let mut k = best_k;
    let mut sum_k = best_sum;
    let mut out_inv = [u64::MAX; D];
    let mut in_inv = [0u64; D];
    for d in 0..D {
        if k[d] < n {
            out_inv[d] = !pow_d(f64::from_bits(!s[k[d]]), d).to_bits();
        }
        if k[d] > 0 {
            in_inv[d] = !pow_d(f64::from_bits(!s[k[d] - 1]), d).to_bits();
        }
    }

    while sum_k < extra {
        let mut best_d = 0usize;
        let mut best_v = out_inv[0];
        for (d, &val) in out_inv.iter().enumerate().skip(1) {
            let take = val < best_v;
            best_v = select_unpredictable(take, val, best_v);
            best_d = select_unpredictable(take, d, best_d);
        }
        in_inv[best_d] = best_v;
        k[best_d] += 1;
        sum_k += 1;
        out_inv[best_d] = if k[best_d] < n {
            !pow_d(f64::from_bits(!s[k[best_d]]), best_d).to_bits()
        } else {
            u64::MAX
        };
    }
    while sum_k > extra {
        let mut worst_d = 0usize;
        let mut worst_v = in_inv[0];
        for (d, &val) in in_inv.iter().enumerate().skip(1) {
            let take = val > worst_v;
            worst_v = select_unpredictable(take, val, worst_v);
            worst_d = select_unpredictable(take, d, worst_d);
        }
        out_inv[worst_d] = worst_v;
        k[worst_d] -= 1;
        sum_k -= 1;
        in_inv[worst_d] = if k[worst_d] > 0 {
            !pow_d(f64::from_bits(!s[k[worst_d] - 1]), worst_d).to_bits()
        } else {
            0
        };
    }
    loop {
        let mut worst_d = 0usize;
        let mut worst_v = in_inv[0];
        let mut best_d = 0usize;
        let mut best_v = out_inv[0];
        for d in 1..D {
            let tw = in_inv[d] > worst_v;
            worst_v = select_unpredictable(tw, in_inv[d], worst_v);
            worst_d = select_unpredictable(tw, d, worst_d);
            let tb = out_inv[d] < best_v;
            best_v = select_unpredictable(tb, out_inv[d], best_v);
            best_d = select_unpredictable(tb, d, best_d);
        }
        // `worst_v <= best_v` in inverted bits means `min(in) >= max(out)`.
        if worst_v <= best_v {
            break;
        }
        out_inv[worst_d] = worst_v;
        k[worst_d] -= 1;
        in_inv[worst_d] = if k[worst_d] > 0 {
            !pow_d(f64::from_bits(!s[k[worst_d] - 1]), worst_d).to_bits()
        } else {
            0
        };

        in_inv[best_d] = best_v;
        k[best_d] += 1;
        out_inv[best_d] = if k[best_d] < n {
            !pow_d(f64::from_bits(!s[k[best_d]]), best_d).to_bits()
        } else {
            u64::MAX
        };
    }
    (k, lo, c_lo)
}

/// Sum all powers under an optimal `D`-row frontier `k` (guaranteed
/// `k[0] >= k[1] >= ... >= k[D - 1]` because `h in [1e-6, 1 - 1e-6]` is
/// strictly decreasing in exponent `d`).
#[inline(always)]
fn sum_frontier<const D: usize>(s: &[u64], k: &[usize; D]) -> f64 {
    let mut total = 0.0f64;
    for &b in &s[..k[D - 1]] {
        total += sum_pows(f64::from_bits(!b), D);
    }
    for d in (1..D).rev() {
        for &b in &s[k[d]..k[d - 1]] {
            total += sum_pows(f64::from_bits(!b), d);
        }
    }
    total
}

#[inline(always)]
fn sum_pows_tail<const D: usize>(h: f64, from_d: usize) -> f64 {
    match D {
        7 => match from_d {
            0 => sum_pows(h, 7),
            1 => {
                let h2 = h * h;
                let h3 = h2 * h;
                let h4 = h2 * h2;
                (h2 + h3 + h4) * (1.0 + h3)
            }
            2 => {
                let h2 = h * h;
                let h3 = h2 * h;
                let h4 = h2 * h2;
                h3 + h4 + h4 * (h + h2 + h3)
            }
            3 => {
                let h2 = h * h;
                let h4 = h2 * h2;
                h4 * (1.0 + h) * (1.0 + h2)
            }
            4 => {
                let h2 = h * h;
                let h4 = h2 * h2;
                h4 * h * (1.0 + h + h2)
            }
            5 => {
                let h2 = h * h;
                let h6 = h2 * h2 * h2;
                h6 * (1.0 + h)
            }
            6 => {
                let h2 = h * h;
                h2 * h2 * h2 * h
            }
            _ => 0.0,
        },
        5 => match from_d {
            0 => sum_pows(h, 5),
            1 => {
                let h2 = h * h;
                h2 * (1.0 + h) * (1.0 + h2)
            }
            2 => {
                let h2 = h * h;
                h2 * h * (1.0 + h + h2)
            }
            3 => {
                let h2 = h * h;
                let h4 = h2 * h2;
                h4 * (1.0 + h)
            }
            4 => {
                let h2 = h * h;
                h2 * h2 * h
            }
            _ => 0.0,
        },
        _ => {
            if from_d == 0 {
                sum_pows(h, D)
            } else if from_d < D {
                pow_d(h, from_d - 1) * sum_pows(h, D - from_d)
            } else {
                0.0
            }
        }
    }
}

/// Sum the exact tail `sum_frontier::<D>(s, [n; D]) - sum_frontier::<D>(s, prev)`
/// in a single pass per lane instead of `D` separate depth sweeps.
#[inline(always)]
fn sum_tail_to_full<const D: usize>(s: &[u64], prev: &[usize; D]) -> f64 {
    let n = s.len();
    let mut delta = 0.0f64;
    for d in (1..D).rev() {
        for &b in &s[prev[d]..prev[d - 1]] {
            delta += sum_pows_tail::<D>(f64::from_bits(!b), d);
        }
    }
    for &b in &s[prev[0]..n] {
        delta += sum_pows(f64::from_bits(!b), D);
    }
    delta
}

/// Sum the exact delta `sum_frontier::<D>(s, next) - sum_frontier::<D>(s, prev)`
/// when `prev[d] <= next[d]` for all `d in 0..D`.
#[inline(always)]
fn sum_delta<const D: usize>(s: &[u64], prev: &[usize; D], next: &[usize; D]) -> f64 {
    let mut delta = 0.0f64;
    for d in 0..D {
        for &b in &s[prev[d]..next[d]] {
            delta += pow_d(f64::from_bits(!b), d);
        }
    }
    delta
}

#[inline(always)]
fn fill_hazards_uniform_slice<const SPLIT: bool>(
    slice: &[DpEpLaneHazard],
    prior_num: f64,
    out: &mut [u64],
    n: &mut usize,
) {
    let mut idx = *n;
    let out_len = out.len();
    for lane in slice {
        let ceiling = if SPLIT {
            lane.split_ceiling
        } else {
            lane.ceiling
        };
        if ceiling == 0 {
            continue;
        }
        let (succ, trials) = if SPLIT {
            (lane.split_succ, lane.split_trials)
        } else {
            (lane.succ, lane.trials)
        };
        let h = shrunk_lane_hazard(succ, trials, prior_num);
        if idx < out_len {
            out[idx] = !h.to_bits();
            idx += 1;
        }
    }
    *n = idx;
}

/// Exact uniform-depth (`D in {5, 7}`) water-filling for heterogeneous ranks
/// where every active lane has `D` drafts (`lanes * D == total_possible`).
#[allow(clippy::too_many_arguments)]
fn accumulate_hetero_uniform<const D: usize>(
    hazards: &DpEpLaneHazards,
    lanes: usize,
    total_possible: usize,
    prior_num: f64,
    split: bool,
    full_indices: &[usize],
    constrained_asc: &[(usize, usize)],
    fleet_out: &mut [EmitPrediction; MAX_ELECTION_CANDIDATES],
    scratch: &mut HeteroScratch,
) {
    if scratch.slots.len() < lanes {
        scratch.slots.resize(lanes, 0);
    }
    let mut n = 0usize;
    let slice = hazards.as_slice();
    if slice.len() == lanes {
        let dst = &mut scratch.slots[..lanes];
        if split {
            for (slot, lane) in dst.iter_mut().zip(slice) {
                *slot =
                    !shrunk_lane_hazard(lane.split_succ, lane.split_trials, prior_num).to_bits();
            }
        } else {
            for (slot, lane) in dst.iter_mut().zip(slice) {
                *slot = !shrunk_lane_hazard(lane.succ, lane.trials, prior_num).to_bits();
            }
        }
        n = lanes;
    } else if split {
        fill_hazards_uniform_slice::<true>(slice, prior_num, &mut scratch.slots, &mut n);
    } else {
        fill_hazards_uniform_slice::<false>(slice, prior_num, &mut scratch.slots, &mut n);
    }
    debug_assert_eq!(n, lanes);
    let s = &mut scratch.slots[..n];
    s.sort_unstable();
    if scratch.log2_u32.len() < n {
        scratch.log2_u32.resize(n, 0);
    }
    let c_arr = &mut scratch.log2_u32[..n];
    for (dst, &inv) in c_arr.iter_mut().zip(s.iter()) {
        *dst = neg_log2_u32(inv);
    }

    let hi_bound = c_arr[n - 1].saturating_mul(D as u32).saturating_add(1);
    let lanes_f = lanes as f64;
    let mut lo = 0u32;
    let mut c_lo = 0usize;
    let mut prev_k = [0usize; D];
    let mut prev_extra = 0usize;
    let mut prev_gain = 0.0f64;
    let mut has_prev = false;

    for &(ci, extra) in constrained_asc {
        let (k, next_lo, next_c_lo) = find_exact_frontier::<D>(s, c_arr, extra, lo, c_lo, hi_bound);
        lo = next_lo;
        c_lo = next_c_lo;
        let gain = if has_prev
            && extra.saturating_sub(prev_extra) < k[0]
            && (0..D).all(|d| prev_k[d] <= k[d])
        {
            prev_gain + sum_delta::<D>(s, &prev_k, &k)
        } else {
            sum_frontier::<D>(s, &k)
        };
        fleet_out[ci].expected += lanes_f + gain;
        fleet_out[ci].capacity += lanes + extra;
        prev_k = k;
        prev_extra = extra;
        prev_gain = gain;
        has_prev = true;
    }

    if !full_indices.is_empty() {
        let full_gain = if has_prev {
            prev_gain + sum_tail_to_full::<D>(s, &prev_k)
        } else {
            sum_frontier::<D>(s, &[n; D])
        };
        let expected = lanes_f + full_gain;
        let capacity = lanes + total_possible;
        for &ci in full_indices {
            fleet_out[ci].expected += expected;
            fleet_out[ci].capacity += capacity;
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: Branchless 64-bin log-radix selector (mixed ceilings / `width != 8`).
// ---------------------------------------------------------------------------

#[inline(always)]
fn bin_of_bits(bits: u64) -> usize {
    (bits >> BIN_SHIFT)
        .saturating_sub(BASE_BIN)
        .min((NUM_BINS - 1) as u64) as usize
}

#[inline(always)]
fn bin_bounds(bin: usize) -> (f64, f64) {
    let lo = if bin == 0 {
        0.0
    } else {
        f64::from_bits((BASE_BIN + bin as u64) << BIN_SHIFT)
    };
    let hi = if bin + 1 >= NUM_BINS {
        f64::INFINITY
    } else {
        f64::from_bits((BASE_BIN + (bin + 1) as u64) << BIN_SHIFT)
    };
    (lo, hi)
}

#[inline(always)]
fn add_sample(val: f64, counts: &mut [u16; NUM_BINS], sums: &mut [f64; NUM_BINS]) -> u64 {
    let b = bin_of_bits(val.to_bits());
    counts[b] += 1;
    sums[b] += val;
    1u64 << b
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_histogram_slice<const SPLIT: bool>(
    slice: &[DpEpLaneHazard],
    cap_limit: usize,
    prior_num: f64,
    out_h: &mut [f64],
    out_d: &mut [u8],
    out_mask: &mut [u64],
    n: &mut usize,
    counts: &mut [u16; NUM_BINS],
    sums: &mut [f64; NUM_BINS],
) {
    let mut idx = *n;
    let out_len = out_h.len().min(out_d.len()).min(out_mask.len());
    for lane in slice {
        let ceiling = usize::from(if SPLIT {
            lane.split_ceiling
        } else {
            lane.ceiling
        });
        if ceiling <= 1 {
            continue;
        }
        let drafts = ceiling.min(cap_limit) - 1;
        if drafts == 0 {
            continue;
        }
        let (succ, trials) = if SPLIT {
            (lane.split_succ, lane.split_trials)
        } else {
            (lane.succ, lane.trials)
        };
        let h = shrunk_lane_hazard(succ, trials, prior_num);
        let mask = if drafts == 7 {
            let h2 = h * h;
            let p3 = h2 * h;
            let h4 = h2 * h2;
            let p5 = h4 * h;
            let p6 = h4 * h2;
            let p7 = h4 * p3;
            add_sample(h, counts, sums)
                | add_sample(h2, counts, sums)
                | add_sample(p3, counts, sums)
                | add_sample(h4, counts, sums)
                | add_sample(p5, counts, sums)
                | add_sample(p6, counts, sums)
                | add_sample(p7, counts, sums)
        } else {
            let mut m = 0u64;
            let mut pow = h;
            for _ in 0..drafts {
                m |= add_sample(pow, counts, sums);
                pow *= h;
            }
            m
        };
        if idx < out_len {
            out_h[idx] = h;
            out_d[idx] = drafts.min(u8::MAX as usize) as u8;
            out_mask[idx] = mask;
            idx += 1;
        }
    }
    *n = idx;
}

#[derive(Clone, Copy)]
struct BoundaryTask {
    cand_idx: usize,
    extra: usize,
    bin: usize,
    rem: usize,
    base_sum: f64,
    bin_count: usize,
    bin_sum: f64,
}

fn resolve_boundary_bin(
    h_slice: &[f64],
    d_slice: &[u8],
    mask_slice: &[u64],
    tasks: &[BoundaryTask],
    lanes: usize,
    fleet_out: &mut [EmitPrediction; MAX_ELECTION_CANDIDATES],
    slots: &mut Vec<u64>,
) {
    let first = tasks[0];
    let target_bin = first.bin;
    let bit = 1u64 << target_bin;
    let (lo, hi) = bin_bounds(target_bin);

    if tasks.len() == 1 && first.rem == 1 {
        let mut best = 0.0f64;
        for i in 0..mask_slice.len() {
            if (mask_slice[i] & bit) == 0 {
                continue;
            }
            let h = h_slice[i];
            let d = usize::from(d_slice[i]);
            if d == 7 {
                let h2 = h * h;
                let p3 = h2 * h;
                let h4 = h2 * h2;
                let vals = [h, h2, p3, h4, h4 * h, h4 * h2, h4 * p3];
                for &v in &vals {
                    if v < lo {
                        break;
                    }
                    if v < hi && v > best {
                        best = v;
                    }
                }
            } else {
                let mut pow = h;
                for _ in 0..d {
                    if pow < lo {
                        break;
                    }
                    if pow < hi && pow > best {
                        best = pow;
                    }
                    pow *= h;
                }
            }
        }
        fleet_out[first.cand_idx].expected += lanes as f64 + (first.base_sum + best);
        fleet_out[first.cand_idx].capacity += lanes + first.extra;
        return;
    }

    if tasks.len() == 1 && first.rem + 1 == first.bin_count {
        let mut worst = f64::INFINITY;
        for i in 0..mask_slice.len() {
            if (mask_slice[i] & bit) == 0 {
                continue;
            }
            let h = h_slice[i];
            let d = usize::from(d_slice[i]);
            if d == 7 {
                let h2 = h * h;
                let p3 = h2 * h;
                let h4 = h2 * h2;
                let vals = [h, h2, p3, h4, h4 * h, h4 * h2, h4 * p3];
                for &v in &vals {
                    if v < lo {
                        break;
                    }
                    if v < hi && v < worst {
                        worst = v;
                    }
                }
            } else {
                let mut pow = h;
                for _ in 0..d {
                    if pow < lo {
                        break;
                    }
                    if pow < hi && pow < worst {
                        worst = pow;
                    }
                    pow *= h;
                }
            }
        }
        let gain = first.base_sum + (first.bin_sum - worst);
        fleet_out[first.cand_idx].expected += lanes as f64 + gain;
        fleet_out[first.cand_idx].capacity += lanes + first.extra;
        return;
    }

    let bin_count = first.bin_count;
    if slots.len() < bin_count {
        slots.resize(bin_count, 0);
    }
    let buf = &mut slots[..bin_count];
    let mut cnt = 0usize;
    for i in 0..mask_slice.len() {
        if (mask_slice[i] & bit) == 0 {
            continue;
        }
        let h = h_slice[i];
        let d = usize::from(d_slice[i]);
        if d == 7 {
            let h2 = h * h;
            let p3 = h2 * h;
            let h4 = h2 * h2;
            let vals = [h, h2, p3, h4, h4 * h, h4 * h2, h4 * p3];
            for &v in &vals {
                if v < lo {
                    break;
                }
                if v < hi {
                    buf[cnt] = !v.to_bits();
                    cnt += 1;
                }
            }
        } else {
            let mut pow = h;
            for _ in 0..d {
                if pow < lo {
                    break;
                }
                if pow < hi {
                    buf[cnt] = !pow.to_bits();
                    cnt += 1;
                }
                pow *= h;
            }
        }
    }
    debug_assert_eq!(cnt, bin_count);
    let active = &mut buf[..cnt];
    let mut end = cnt;
    for t in tasks.iter().rev() {
        if t.rem < end {
            active[..end].select_nth_unstable(t.rem - 1);
            end = t.rem;
        }
    }
    let mut partial = 0.0f64;
    let mut cursor = 0usize;
    for t in tasks {
        for &inv in &active[cursor..t.rem] {
            partial += f64::from_bits(!inv);
        }
        cursor = t.rem;
        fleet_out[t.cand_idx].expected += lanes as f64 + (t.base_sum + partial);
        fleet_out[t.cand_idx].capacity += lanes + t.extra;
    }
}

/// Evaluate all constrained (and optional full-budget) candidates on one
/// heterogeneous rank: dispatches to the O(`L log L`) sorted-lane frontier
/// solver when every active lane shares uniform draft depth `D == 7` (or
/// `D == 5` with `lanes >= FRONTIER_D5_MIN_LANES`), and to the branchless
/// 64-bin log-radix selector for mixed ceilings / other widths.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_hetero_waterfill(
    hazards: &DpEpLaneHazards,
    lanes: usize,
    total_possible: usize,
    cap_limit: usize,
    uniform_depth: usize,
    prior_num: f64,
    split: bool,
    full_indices: &[usize],
    constrained_asc: &[(usize, usize)],
    fleet_out: &mut [EmitPrediction; MAX_ELECTION_CANDIDATES],
    scratch: &mut HeteroScratch,
) {
    match uniform_depth {
        7 => accumulate_hetero_uniform::<7>(
            hazards,
            lanes,
            total_possible,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
        10 => accumulate_hetero_uniform::<10>(
            hazards,
            lanes,
            total_possible,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
        11 => accumulate_hetero_uniform::<11>(
            hazards,
            lanes,
            total_possible,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
        15 => accumulate_hetero_uniform::<15>(
            hazards,
            lanes,
            total_possible,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
        5 if lanes >= FRONTIER_D5_MIN_LANES => accumulate_hetero_uniform::<5>(
            hazards,
            lanes,
            total_possible,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
        _ => accumulate_hetero_radix(
            hazards,
            lanes,
            total_possible,
            cap_limit,
            prior_num,
            split,
            full_indices,
            constrained_asc,
            fleet_out,
            scratch,
        ),
    }
}

/// Out-of-line branchless 64-bin log-radix selector for mixed-ceiling waves so
/// its `counts[64]`/`sums[64]` stack frame never bloats the `all_d7` path.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accumulate_hetero_radix(
    hazards: &DpEpLaneHazards,
    lanes: usize,
    total_possible: usize,
    cap_limit: usize,
    prior_num: f64,
    split: bool,
    full_indices: &[usize],
    constrained_asc: &[(usize, usize)],
    fleet_out: &mut [EmitPrediction; MAX_ELECTION_CANDIDATES],
    scratch: &mut HeteroScratch,
) {
    let mut counts = [0u16; NUM_BINS];
    let mut sums = [0.0f64; NUM_BINS];

    let slice = hazards.as_slice();
    let max_lanes = slice.len();
    if scratch.h.len() < max_lanes {
        scratch.h.resize(max_lanes, 0.0);
        scratch.d.resize(max_lanes, 0);
        scratch.mask.resize(max_lanes, 0);
    }

    let mut n = 0usize;
    if split {
        fill_histogram_slice::<true>(
            slice,
            cap_limit,
            prior_num,
            &mut scratch.h,
            &mut scratch.d,
            &mut scratch.mask,
            &mut n,
            &mut counts,
            &mut sums,
        );
    } else {
        fill_histogram_slice::<false>(
            slice,
            cap_limit,
            prior_num,
            &mut scratch.h,
            &mut scratch.d,
            &mut scratch.mask,
            &mut n,
            &mut counts,
            &mut sums,
        );
    }

    if !full_indices.is_empty() {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        for chunk in sums.chunks_exact(4) {
            s0 += chunk[0];
            s1 += chunk[1];
            s2 += chunk[2];
            s3 += chunk[3];
        }
        let expected = lanes as f64 + ((s0 + s1) + (s2 + s3));
        let capacity = lanes + total_possible;
        for &ci in full_indices {
            fleet_out[ci].expected += expected;
            fleet_out[ci].capacity += capacity;
        }
    }

    let mut tasks = [BoundaryTask {
        cand_idx: 0,
        extra: 0,
        bin: 0,
        rem: 0,
        base_sum: 0.0,
        bin_count: 0,
        bin_sum: 0.0,
    }; MAX_ELECTION_CANDIDATES];
    let mut task_len = 0usize;

    let mut b = NUM_BINS - 1;
    let mut taken = 0usize;
    let mut prefix_sum = 0.0f64;
    for &(ci, extra) in constrained_asc {
        loop {
            let c = usize::from(counts[b]);
            if taken + c >= extra {
                let rem = extra - taken;
                if rem == c {
                    fleet_out[ci].expected += lanes as f64 + (prefix_sum + sums[b]);
                    fleet_out[ci].capacity += lanes + extra;
                } else {
                    tasks[task_len] = BoundaryTask {
                        cand_idx: ci,
                        extra,
                        bin: b,
                        rem,
                        base_sum: prefix_sum,
                        bin_count: c,
                        bin_sum: sums[b],
                    };
                    task_len += 1;
                }
                break;
            }
            taken += c;
            prefix_sum += sums[b];
            debug_assert!(b > 0);
            b -= 1;
        }
    }

    let h_active = &scratch.h[..n];
    let d_active = &scratch.d[..n];
    let mask_active = &scratch.mask[..n];
    let mut i = 0usize;
    while i < task_len {
        let bin = tasks[i].bin;
        let mut j = i + 1;
        while j < task_len && tasks[j].bin == bin {
            j += 1;
        }
        resolve_boundary_bin(
            h_active,
            d_active,
            mask_active,
            &tasks[i..j],
            lanes,
            fleet_out,
            &mut scratch.slots,
        );
        i = j;
    }
}

/// Single-budget helper sharing the exact same frontier + log-radix water-filling.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_hetero_waterfill_single(
    hazards: &DpEpLaneHazards,
    lanes: usize,
    total_possible: usize,
    cap_limit: usize,
    uniform_depth: usize,
    packed: usize,
    extra: usize,
    prior_num: f64,
    split: bool,
    scratch: &mut HeteroScratch,
) -> EmitPrediction {
    let mut fleet_out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
    let constrained = [(0usize, extra)];
    accumulate_hetero_waterfill(
        hazards,
        lanes,
        total_possible,
        cap_limit,
        uniform_depth,
        prior_num,
        split,
        &[],
        &constrained,
        &mut fleet_out,
        scratch,
    );
    debug_assert_eq!(fleet_out[0].capacity, packed);
    fleet_out[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_top_k(
        hazards: &DpEpLaneHazards,
        cap_limit: usize,
        prior_num: f64,
        split: bool,
        extra: usize,
    ) -> f64 {
        let mut all = Vec::new();
        for lane in hazards.iter() {
            let ceiling = lane.ceiling_for(split);
            if ceiling <= 1 {
                continue;
            }
            let drafts = ceiling.min(cap_limit) - 1;
            let (succ, trials) = lane.stats_for(split);
            let h = shrunk_lane_hazard(succ, trials, prior_num);
            let mut pow = h;
            for _ in 0..drafts {
                all.push(pow);
                pow *= h;
            }
        }
        all.sort_by(|a, b| b.total_cmp(a));
        all[..extra].iter().sum()
    }

    #[test]
    fn waterfill_frontier_and_radix_match_brute_force_across_all_regimes() {
        let mut rng = 0xd1b5_4a32_d192_ed03u64;
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let mut scratch = HeteroScratch::default();
        for &width in &[4usize, 6, 8, 11, 12, 16] {
            let target_d = width - 1;
            for &split in &[false, true] {
                for &mode in &[0u8, 1, 2, 3, 4, 5, 6] {
                    let n = match mode {
                        0 => 16,
                        1 => 64,
                        2 => 72,
                        3 => 32,
                        4 => 64,
                        5 => 1,
                        _ => 16,
                    };
                    let mut h = DpEpLaneHazards::default();
                    let mut total = 0usize;
                    let mut active = 0usize;
                    let mut all_uniform = true;
                    for i in 0..n {
                        let ceil = match mode {
                            3 => ((i % target_d) + 2) as u8,
                            2 if i % 9 == 0 => 1,
                            _ => width as u8,
                        };
                        let (succ, trials) = match mode {
                            // Extreme bimodal (low & high).
                            0 if i < 8 => (0.0f32, 30.0f32),
                            0 => (29.0f32, 30.0f32),
                            // Exact ties with mixed ceilings (exercises radix path).
                            3 => (12.0 + (i % 3) as f32 * 4.0, 20.0),
                            // Near-1.0 extreme hazard clustered across half of lanes (exercises exact ties).
                            4 if i < 32 => (1000.0f32, 1000.0f32),
                            // Single lane edge case.
                            5 => (14.0f32, 20.0f32),
                            // All-identical hazards across all 16 lanes (exact tie stress).
                            6 => (15.0f32, 20.0f32),
                            _ => {
                                let t = 4.0 + (next_u64() % 30) as f32;
                                let s = (next_u64() % (t as u64 + 1)) as f32;
                                (s, t)
                            }
                        };
                        if ceil > 0 {
                            active += 1;
                        }
                        let d = usize::from(ceil).min(width).saturating_sub(1);
                        all_uniform &= d == target_d;
                        total += d;
                        h.push(if split {
                            DpEpLaneHazard::split(ceil, succ, trials)
                        } else {
                            DpEpLaneHazard::fused(ceil, succ, trials)
                        });
                    }
                    let uniform_depth = if all_uniform { target_d } else { 0 };
                    let prior_num = 4.0 * 0.70;
                    let mut extras = vec![
                        1,
                        2,
                        active / 2,
                        active,
                        active + 1,
                        total / 2,
                        total - 2,
                        total - 1,
                    ];
                    extras.retain(|&e| e >= 1 && e < total);
                    extras.sort_unstable();
                    extras.dedup();
                    for chunk in extras.chunks(MAX_ELECTION_CANDIDATES - 1) {
                        let mut out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
                        let full_ci = chunk.len();
                        let pairs: Vec<(usize, usize)> =
                            chunk.iter().enumerate().map(|(i, &e)| (i, e)).collect();
                        accumulate_hetero_waterfill(
                            &h,
                            active,
                            total,
                            width,
                            uniform_depth,
                            prior_num,
                            split,
                            &[full_ci],
                            &pairs,
                            &mut out,
                            &mut scratch,
                        );
                        let want_full =
                            active as f64 + brute_top_k(&h, width, prior_num, split, total);
                        assert_eq!(out[full_ci].capacity, active + total);
                        assert!(
                            (out[full_ci].expected - want_full).abs() <= 1e-10,
                            "full mismatch width={width} split={split} mode={mode}: got={} want={want_full}",
                            out[full_ci].expected
                        );
                        for &(ci, extra) in &pairs {
                            let want =
                                active as f64 + brute_top_k(&h, width, prior_num, split, extra);
                            assert_eq!(out[ci].capacity, active + extra);
                            assert!(
                                (out[ci].expected - want).abs() <= 1e-10,
                                "width={width} split={split} mode={mode} uniform_depth={uniform_depth} extra={extra}: got={} want={want}",
                                out[ci].expected
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neg_log2_u32_is_strictly_monotone_across_exponent_boundaries() {
        // Test every power-of-two exponent boundary in `[1e-6, 1.0)` plus a
        // dense logarithmic grid to prove `neg_log2_u32(!h.to_bits())` never
        // dips as `h` increases.
        let mut hs = Vec::new();
        for exp in 1..=19 {
            let b = 2.0_f64.powi(-exp);
            let below = f64::from_bits(b.to_bits() - 1);
            let below2 = f64::from_bits(b.to_bits() - 16);
            let above = f64::from_bits(b.to_bits() + 1);
            let above2 = f64::from_bits(b.to_bits() + 16);
            hs.extend_from_slice(&[below2, below, b, above, above2]);
        }
        for i in 0..=2000 {
            let t = i as f64 / 2000.0;
            let h = 1e-6_f64 * ((1.0_f64 - 1e-6) / 1e-6).powf(t);
            hs.push(h);
        }
        hs.push(1.0);
        hs.sort_by(|a, b| a.total_cmp(b));
        hs.dedup();
        let mut prev_h = hs[0];
        let mut prev_v = neg_log2_u32(!prev_h.to_bits());
        for &h in &hs[1..] {
            let v = neg_log2_u32(!h.to_bits());
            assert!(
                v <= prev_v,
                "neg_log2_u32 non-monotone: h={prev_h} -> {prev_v}, h={h} -> {v}"
            );
            prev_h = h;
            prev_v = v;
        }
    }

    #[test]
    fn uniform_curve_predict_rank_matches_reference_loop() {
        let ref_predict = |lanes: usize,
                           cap_hist: &[u16; MAX_INLINE_DRAFTS + 1],
                           total_possible: usize,
                           extra: usize,
                           h: f64| {
            if extra == 0 || total_possible == 0 {
                return EmitPrediction {
                    expected: lanes as f64,
                    capacity: lanes,
                };
            }
            let take_total = extra.min(total_possible);
            let mut ge = [0usize; MAX_INLINE_DRAFTS + 1];
            let mut running = 0usize;
            for d in (1..=MAX_INLINE_DRAFTS).rev() {
                running += usize::from(cap_hist[d]);
                ge[d] = running;
            }
            let mut rem = take_total;
            let mut gain = 0.0f64;
            let mut pow = h;
            for &avail in &ge[1..=MAX_INLINE_DRAFTS] {
                let take = rem.min(avail);
                if take == 0 {
                    break;
                }
                gain += (take as f64) * pow;
                rem -= take;
                if rem == 0 {
                    break;
                }
                pow *= h;
            }
            EmitPrediction {
                expected: lanes as f64 + gain,
                capacity: lanes + take_total,
            }
        };

        let make_hist = |entries: &[(usize, u16)]| {
            let mut h = [0u16; MAX_INLINE_DRAFTS + 1];
            for &(d, c) in entries {
                h[d] = c;
            }
            h
        };
        let cases: Vec<(usize, [u16; MAX_INLINE_DRAFTS + 1])> = vec![
            (0, make_hist(&[])),
            (1, make_hist(&[(7, 1)])),
            (6, make_hist(&[(7, 6)])),
            (16, make_hist(&[(7, 16)])),
            (64, make_hist(&[(7, 64)])),
            // Uniform Export 2+ D=5 (W=6) and wide-C D=3 (W=4) cases:
            (16, make_hist(&[(5, 16)])),
            (64, make_hist(&[(5, 64)])),
            (16, make_hist(&[(3, 16)])),
            (64, make_hist(&[(3, 64)])),
            // Deep High-C & Hybrid DSpark[5]+SA[6..10] uniform/mixed cases:
            (16, make_hist(&[(10, 16)])),
            (64, make_hist(&[(11, 64)])),
            (32, make_hist(&[(15, 32)])),
            (
                12,
                make_hist(&[
                    (0, 1),
                    (1, 2),
                    (2, 1),
                    (3, 2),
                    (4, 1),
                    (5, 2),
                    (6, 1),
                    (7, 2),
                ]),
            ),
            (16, make_hist(&[(2, 3), (4, 4), (7, 9)])),
            (20, make_hist(&[(5, 8), (8, 4), (11, 5), (15, 3)])),
        ];
        for &(lanes, cap_hist) in &cases {
            let total_possible: usize = cap_hist
                .iter()
                .enumerate()
                .map(|(d, &c)| d * usize::from(c))
                .sum();
            for &h in &[1e-6_f64, 0.25, 0.65, 0.999_999] {
                let curve = UniformCurve::new(h);
                for extra in 0..=(total_possible + 3) {
                    let got = curve.predict_rank(lanes, &cap_hist, total_possible, extra);
                    let want = ref_predict(lanes, &cap_hist, total_possible, extra, h);
                    assert_eq!(got.capacity, want.capacity);
                    assert!(
                        (got.expected - want.expected).abs() <= 1e-11,
                        "lanes={lanes} h={h} extra={extra}: got={} want={}",
                        got.expected,
                        want.expected
                    );
                }
            }
        }
    }

    #[test]
    fn sum_tail_to_full_matches_sum_delta_for_d5_and_d7() {
        for &n in &[1usize, 8, 16, 64] {
            let s: Vec<u64> = (0..n)
                .map(|i| {
                    let h = 0.95 - (i as f64 / (n.max(1) as f64)) * 0.85;
                    !h.to_bits()
                })
                .collect();
            let full7 = [n; 7];
            for prev in &[
                [0; 7],
                full7,
                [n, n / 2, n / 3, n / 4, n / 5, n / 6, 0],
                [n, n, n, n / 2, n / 2, 0, 0],
                [n.min(5), n.min(4), n.min(3), n.min(2), n.min(1), 0, 0],
            ] {
                let got = sum_tail_to_full::<7>(&s, prev);
                let want = sum_delta::<7>(&s, prev, &full7);
                assert!(
                    (got - want).abs() <= 1e-11,
                    "D=7 n={n} prev={prev:?}: got={got} want={want}"
                );
            }
            let full5 = [n; 5];
            for prev in &[
                [0; 5],
                full5,
                [n, n / 2, n / 3, n / 4, 0],
                [n.min(4), n.min(3), n.min(2), n.min(1), 0],
            ] {
                let got = sum_tail_to_full::<5>(&s, prev);
                let want = sum_delta::<5>(&s, prev, &full5);
                assert!(
                    (got - want).abs() <= 1e-11,
                    "D=5 n={n} prev={prev:?}: got={got} want={want}"
                );
            }
        }
    }

    fn make_d5_hazards(lanes: usize) -> (DpEpLaneHazards, Vec<(usize, usize)>, usize) {
        let (width, depth) = (6usize, 5usize);
        let mut h = DpEpLaneHazards::default();
        let mut rng = (lanes as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (depth as u64);
        for _ in 0..lanes {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let t = 8.0 + (rng % 24) as f32;
            let s = ((rng >> 8) % (t as u64 + 1)) as f32;
            h.push(DpEpLaneHazard::split(width as u8, s, t));
        }
        let total = lanes * depth;
        let extras: Vec<(usize, usize)> = [1usize, 2, 3]
            .iter()
            .enumerate()
            .filter_map(|(ci, &m)| {
                let e = (lanes * m).min(total.saturating_sub(1));
                (e > 0 && e < total).then_some((ci, e))
            })
            .collect();
        (h, extras, total)
    }

    #[test]
    fn waterfill_d5_frontier_matches_radix_c64_to_c2048() {
        let mut scratch_radix = HeteroScratch::default();
        let mut scratch_frontier = HeteroScratch::default();
        let mut scratch_dispatched = HeteroScratch::default();
        let prior_num = 4.0 * 0.70;
        let (width, depth) = (6usize, 5usize);

        for &(label, lanes) in &[
            ("C64-b16", 16usize),
            ("C128-b32", 32),
            ("C192-b48", 48),
            ("C256-b64", 64),
            ("C512-b128", 128),
            ("C1024-b256", 256),
            ("C2048-b512", 512),
        ] {
            let (h, extras, total) = make_d5_hazards(lanes);
            let full_ci = extras.len();
            let mut out_radix = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
            let mut out_frontier = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
            let mut out_dispatched = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
            accumulate_hetero_radix(
                &h,
                lanes,
                total,
                width,
                prior_num,
                true,
                &[full_ci],
                &extras,
                &mut out_radix,
                &mut scratch_radix,
            );
            // Exercise the direct `D=5` sorted-lane frontier solver across ALL widths,
            // including `< FRONTIER_D5_MIN_LANES` (16 and 32 lanes), so below-threshold
            // correctness is verified non-trivially alongside the gated dispatcher.
            accumulate_hetero_uniform::<5>(
                &h,
                lanes,
                total,
                prior_num,
                true,
                &[full_ci],
                &extras,
                &mut out_frontier,
                &mut scratch_frontier,
            );
            accumulate_hetero_waterfill(
                &h,
                lanes,
                total,
                width,
                depth,
                prior_num,
                true,
                &[full_ci],
                &extras,
                &mut out_dispatched,
                &mut scratch_dispatched,
            );
            for ci in 0..=full_ci {
                assert_eq!(out_frontier[ci].capacity, out_radix[ci].capacity);
                assert!(
                    (out_frontier[ci].expected - out_radix[ci].expected).abs() <= 1e-10,
                    "D={depth} direct frontier {label} ci={ci}: frontier={} radix={}",
                    out_frontier[ci].expected,
                    out_radix[ci].expected
                );
                assert_eq!(out_dispatched[ci].capacity, out_radix[ci].capacity);
                assert!(
                    (out_dispatched[ci].expected - out_radix[ci].expected).abs() <= 1e-10,
                    "D={depth} dispatched {label} ci={ci}: dispatched={} radix={}",
                    out_dispatched[ci].expected,
                    out_radix[ci].expected
                );
            }
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn waterfill_d5_frontier_vs_radix_offcard_ab_c64_to_c2048() {
        // Off-card CPU release A/B directly comparing Path 2 radix against BOTH
        // direct `accumulate_hetero_uniform::<5>` (exposing the below-48 crossover)
        // and the gated dispatcher (`FRONTIER_D5_MIN_LANES = 48`) across C64..C2048.
        let mut scratch_radix = HeteroScratch::default();
        let mut scratch_frontier = HeteroScratch::default();
        let mut scratch_dispatched = HeteroScratch::default();
        let prior_num = 4.0 * 0.70;
        let iters = 400usize;
        let (width, depth) = (6usize, 5usize);

        for &(label, lanes) in &[
            ("C64-b16", 16usize),
            ("C128-b32", 32),
            ("C192-b48", 48),
            ("C256-b64", 64),
            ("C512-b128", 128),
            ("C1024-b256", 256),
            ("C2048-b512", 512),
        ] {
            let (h, extras, total) = make_d5_hazards(lanes);
            let full_ci = extras.len();

            let t_radix = std::time::Instant::now();
            for _ in 0..iters {
                let mut out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
                accumulate_hetero_radix(
                    &h,
                    lanes,
                    total,
                    width,
                    prior_num,
                    true,
                    &[full_ci],
                    &extras,
                    &mut out,
                    &mut scratch_radix,
                );
                std::hint::black_box(&out);
            }
            let radix_ns = t_radix.elapsed().as_nanos() as f64 / iters as f64;

            let t_frontier = std::time::Instant::now();
            for _ in 0..iters {
                let mut out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
                accumulate_hetero_uniform::<5>(
                    &h,
                    lanes,
                    total,
                    prior_num,
                    true,
                    &[full_ci],
                    &extras,
                    &mut out,
                    &mut scratch_frontier,
                );
                std::hint::black_box(&out);
            }
            let frontier_ns = t_frontier.elapsed().as_nanos() as f64 / iters as f64;

            let t_dispatched = std::time::Instant::now();
            for _ in 0..iters {
                let mut out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
                accumulate_hetero_waterfill(
                    &h,
                    lanes,
                    total,
                    width,
                    depth,
                    prior_num,
                    true,
                    &[full_ci],
                    &extras,
                    &mut out,
                    &mut scratch_dispatched,
                );
                std::hint::black_box(&out);
            }
            let dispatched_ns = t_dispatched.elapsed().as_nanos() as f64 / iters as f64;
            let path = if lanes >= FRONTIER_D5_MIN_LANES {
                "frontier"
            } else {
                "radix"
            };
            eprintln!(
                "Ember Waterfill D=5/W=6 A/B [{label} -> {path}]: radix={radix_ns:.0} ns, direct_frontier={frontier_ns:.0} ns ({:.2}x), dispatched={dispatched_ns:.0} ns ({:.2}x)",
                radix_ns / frontier_ns.max(1.0),
                radix_ns / dispatched_ns.max(1.0)
            );
        }
    }
}
