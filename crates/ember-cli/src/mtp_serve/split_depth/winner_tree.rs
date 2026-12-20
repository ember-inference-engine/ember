//! High-throughput, 100% safe-Rust midpoint engines for [`super::SplitDepthController`]:
//!
//! 1. **Certified 8-byte `u64` Winner Tree (`causal_rung_matrix_fast` & `walk_rungs_fast`)**:
//!    Replaces the 16-byte `u128` winner tree (whose `select_unpredictable` lowers
//!    to mispredicted `jb` branches on x86-64) with a compact 8-byte `u64` power-of-two
//!    winner tree (`cmp` + `cmova`, 2 cycles/level, fits inside L1d even at `L=512`),
//!    positive-only raw IEEE-754 probability packing (zero `ordered_f64_key` bit-flips
//!    and zero-probability tail skipping), off-critical-path `next_key`/`next_prob`
//!    precomputation, compile-time `SORTED`/`HAS_SA_TAIL` specialization, and a
//!    monotonic upper-bound early exit (`any_rung_reachable`) for Dinkelbach stopping.
//!
//!    Every active key packs `(prob_hi51 << 13) | ((!d & 15) << 9) | inv_rank`
//!    (exact 51-bit probability prefix + exact `(d ASC, slot ASC, lane ASC)` tie-breaker).
//!    Exact ties (`prob_a == prob_b`) resolve at full speed with zero branches. A
//!    branchless pop-time exactness certificate (`near_tie_hit |= pb > prev_pb`) plus
//!    O(1)-guarded boundary leaf verification guarantees 100% `to_bits()` bit-exact
//!    parity with `*_general`; any `< 2^-41` near-tie inversion transparently falls
//!    back to a branchless 128-bit `(u64, u64)` `3-cycle` decoupled winner tree.
//! 2. **Partial Log-MSD Top-K Selection (`expected_emitted_fast`)**:
//!    O(1)/O(L) zero-draft bypass (`CeilingCap`) and partial top-K bucket selection
//!    using TLS scratch for single-budget evaluation (`SingleCandidate`,
//!    `CostCalibration`), bit-exact with `simulate_allocator_into`.

use std::cell::RefCell;

use super::super::dp_ep_split_depth::{pair_index, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS};
use super::{
    conf_bin, fast_min_cal, sanitized_conf, NamedSpecGraph, SplitDepthController, SplitLaneInput,
    COND_CONF_BINS, INLINE_DEPTHS, INLINE_DEPTHS_PADDED, INLINE_DEPTH_MASK, INLINE_LANES,
    MAX_SPECULATIVE_DRAFTS,
};

const BAND_MASK: u64 = !0x1FFFu64;
const BAND_SPAN: u64 = 1u64 << 13;
const MIN_ACTIVE_HI51: u64 = 0x2000u64;

/// Pack a strictly positive probability `0 < prob <= 1.0`, depth `d < 16`, and
/// inverted `(slot ASC, lane ASC)` rank `inv_rank < 512` into a single `u64`.
///
/// Since `0 < prob <= 1.0`, bits 63 and 62 of `prob_bits` are always `0`, so
/// `prob_bits << 2` never overflows and preserves the top 51 bits (10 exponent
/// bits and 41 mantissa bits, `2^-41 ≈ 4.5e-13` resolution). Active keys are
/// always `>= 0x2000 > 0`; `0` is the empty-lane sentinel.
///
/// Note: callers may invoke this speculatively inside `select_unpredictable`
/// when `prob <= 0.0` and discard the result; all bit ops are branchless and
/// total across all `u64` inputs.
#[inline(always)]
fn key51(prob_bits: u64, d: usize, inv_rank: u64) -> u64 {
    let hi = (prob_bits << 2) & BAND_MASK;
    let hi = std::hint::select_unpredictable(hi == 0, MIN_ACTIVE_HI51, hi);
    hi | ((((!d) & 15) as u64) << 9) | inv_rank
}

#[inline(always)]
fn wt_build_u64<const LEAVES: usize, const TREE_LEN: usize>(tree: &mut [u64; TREE_LEN]) -> u64 {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    for p in (1..LEAVES).rev() {
        let l = tree[p << 1];
        let r = tree[(p << 1) | 1];
        tree[p] = std::hint::select_unpredictable(l > r, l, r);
    }
    tree[1]
}

/// Branchless single-word `u64` winner-tree update (`cmp` + `cmova`, 2 cyc/lvl).
#[inline(always)]
fn wt_upd_u64<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &mut [u64; TREE_LEN],
    lane: usize,
    mut cur: u64,
) -> u64 {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    let mut p = LEAVES + (lane & (LEAVES - 1));
    tree[p] = cur;
    let mut lvl = LEAVES;
    while lvl > 1 {
        let sib = tree[p ^ 1];
        cur = std::hint::select_unpredictable(sib > cur, sib, cur);
        p >>= 1;
        tree[p] = cur;
        lvl >>= 1;
    }
    cur
}

/// Verify that no unpopped leaf sharing the final popped `prob_hi51` band holds
/// a strictly larger full 64-bit probability than the last popped item.
///
/// O(1) fast path: when `root == 0`, `prev_key == 0` (zero pops), or
/// `(root ^ prev_key) >= BAND_SPAN` (`hi51(root) < hi51(prev_key)`), every leaf
/// in the tree strictly has `hi51(leaf) <= hi51(root) < hi51(prev_key)` and no
/// leaf scan is needed.
#[inline(always)]
fn boundary_has_inversion<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &[u64; TREE_LEN],
    probs: &[u64; LEAVES],
    lane_count: usize,
    root: u64,
    prev_key: u64,
    prev_prob: u64,
) -> bool {
    if root != 0 && (root ^ prev_key) < BAND_SPAN {
        let band = prev_key & BAND_MASK;
        for i in 0..lane_count {
            if (tree[LEAVES + i] & BAND_MASK) == band && probs[i] > prev_prob {
                return true;
            }
        }
    }
    false
}

/// Exact 128-bit winner-tree node stored as two `u64` words so LLVM lowers
/// comparisons to decoupled branchless `cmp + cmova + cmove` instead of `u128`
/// `jb` branches.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct ExactNode {
    hi: u64,
    lo: u64,
}

impl ExactNode {
    const EMPTY: Self = Self { hi: 0, lo: 0 };

    #[inline(always)]
    fn max_branchless(a: Self, b: Self) -> Self {
        let lo_max = std::hint::select_unpredictable(a.lo > b.lo, a.lo, b.lo);
        let hi_gt = a.hi > b.hi;
        let hi_eq = a.hi == b.hi;
        let hi = std::hint::select_unpredictable(hi_gt, a.hi, b.hi);
        let lo_base = std::hint::select_unpredictable(hi_gt, a.lo, b.lo);
        let lo = std::hint::select_unpredictable(hi_eq, lo_max, lo_base);
        Self { hi, lo }
    }
}

#[inline(always)]
fn wt_build_exact<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &mut [ExactNode; TREE_LEN],
) -> ExactNode {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    for p in (1..LEAVES).rev() {
        tree[p] = ExactNode::max_branchless(tree[p << 1], tree[(p << 1) | 1]);
    }
    tree[1]
}

#[inline(always)]
fn wt_upd_exact<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &mut [ExactNode; TREE_LEN],
    lane: usize,
    mut cur: ExactNode,
) -> ExactNode {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    let mut p = LEAVES + (lane & (LEAVES - 1));
    tree[p] = cur;
    let mut lvl = LEAVES;
    while lvl > 1 {
        cur = ExactNode::max_branchless(tree[p ^ 1], cur);
        p >>= 1;
        tree[p] = cur;
        lvl >>= 1;
    }
    cur
}

#[inline(always)]
fn slots_are_non_decreasing(lanes: &[SplitLaneInput<'_>]) -> bool {
    let mut prev = lanes[0].slot;
    for lane in &lanes[1..] {
        if lane.slot < prev {
            return false;
        }
        prev = lane.slot;
    }
    true
}

/// Populate inverted `(slot ASC, lane ASC)` rank tables for unsorted waves.
#[inline(never)]
fn build_unsorted_ranks<const LEAVES: usize>(
    lanes: &[SplitLaneInput<'_>],
    inv_rank: &mut [u16; LEAVES],
    inv_rank_to_lane: &mut [u16; LEAVES],
) {
    let lane_count = lanes.len();
    let mut order = [(0u32, 0u16); LEAVES];
    for (i, lane) in lanes.iter().enumerate() {
        order[i] = (lane.slot as u32, i as u16);
    }
    order[..lane_count].sort_unstable();
    for (rank, &(_, lane)) in order[..lane_count].iter().enumerate() {
        let ir = (LEAVES - 1) - rank;
        inv_rank[lane as usize] = ir as u16;
        inv_rank_to_lane[ir] = lane;
    }
}

/// Inline stack capacity for returning idle slots whose `synced_epoch != pop_epoch`,
/// avoiding heap allocation on waves with up to 8 stale returning slots.
const INLINE_STALE_SLOTS: usize = 8;

/// Single-pass per-lane calibration factor binding: binds every synced lane
/// directly into `lane_factors` and collects returning stale slots into
/// `stale_inline` (overflowing to `stale_overflow` only past 8 stale slots).
#[inline(always)]
fn bind_synced_and_collect_stale<'a, const LEAVES: usize>(
    ctrl: &'a SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    lane_factors: &mut [&'a [f64; INLINE_DEPTHS_PADDED]; LEAVES],
    stale_lanes: &mut [u16; LEAVES],
    stale_inline: &mut [[f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS],
    stale_overflow: &mut Vec<[f64; INLINE_DEPTHS_PADDED]>,
) -> usize {
    if ctrl.slots_empty() {
        return 0;
    }
    let mut stale_count = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        if let Some(f) = ctrl.lane_factors_if_synced(lane.slot, lane.generation) {
            lane_factors[i] = f;
        } else if let Some(blended) = ctrl.compute_stale_slot_factors(lane.slot, lane.generation) {
            stale_lanes[stale_count] = i as u16;
            if stale_count < INLINE_STALE_SLOTS {
                stale_inline[stale_count] = blended;
            } else {
                stale_overflow.push(blended);
            }
            stale_count += 1;
        }
    }
    stale_count
}

/// Patch collected stale slot factor slices into `lane_factors` after the
/// mutable borrow of `stale_inline`/`stale_overflow` ends.
#[inline(always)]
fn patch_stale_factors<'a, const LEAVES: usize>(
    lane_factors: &mut [&'a [f64; INLINE_DEPTHS_PADDED]; LEAVES],
    stale_lanes: &[u16; LEAVES],
    stale_count: usize,
    stale_inline: &'a [[f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS],
    stale_overflow: &'a [[f64; INLINE_DEPTHS_PADDED]],
) {
    let inline_n = stale_count.min(INLINE_STALE_SLOTS);
    for k in 0..inline_n {
        lane_factors[usize::from(stale_lanes[k])] = &stale_inline[k];
    }
    for k in inline_n..stale_count {
        lane_factors[usize::from(stale_lanes[k])] = &stale_overflow[k - INLINE_STALE_SLOTS];
    }
}

/// Monotonic upper-bound reachability check for Dinkelbach rung lookahead:
/// returns `true` if any remaining candidate `v >= next_idx` could still
/// satisfy `delta_e - lambda * (t_v - t_u) > 0.0` given that every remaining
/// positive pop has calibrated survival `<= upper_per_pop`.
#[inline(always)]
fn any_rung_reachable(
    candidates: &[&NamedSpecGraph],
    cand_us: &[f64],
    next_idx: usize,
    t_u: f64,
    p_cur: usize,
    max_p_tail: usize,
    delta_e: f64,
    lambda: f64,
    upper_per_pop: f64,
) -> bool {
    for v in next_idx..candidates.len() {
        let dt = cand_us[v] - t_u;
        if dt <= 0.0 {
            return true;
        }
        let p_v = candidates[v].graph.packed.min(max_p_tail);
        let rem = p_v.saturating_sub(p_cur);
        if (delta_e + (rem as f64) * upper_per_pop) - lambda * dt > 0.0 {
            return true;
        }
    }
    false
}

/// Advance `next_idx` across all candidates reachable after the positive-prob
/// tree empties (`p_cur` advances to `effective_max_p` with `cal = 0.0`).
#[inline(always)]
fn finish_zero_tail_candidates(
    candidates: &[&NamedSpecGraph],
    cand_us: &[f64],
    mut next_idx: usize,
    t_u: f64,
    effective_max_p: usize,
    max_p_tail: usize,
    delta_e: f64,
    lambda: f64,
) -> bool {
    while next_idx < candidates.len() {
        let p_v = candidates[next_idx].graph.packed;
        if p_v <= effective_max_p || effective_max_p == max_p_tail {
            if delta_e - lambda * (cand_us[next_idx] - t_u) > 0.0 {
                return true;
            }
            if p_v <= effective_max_p {
                next_idx += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    false
}

// ============================================================================
// 1. `causal_rung_matrix_fast`: Certified 8-byte `u64` + 128-bit `3cyc` Fallback
// ============================================================================

#[inline(never)]
pub(super) fn causal_rung_matrix_fast(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    packeds: &[usize],
    min_lookahead_override: Option<usize>,
    sa_tail_start: usize,
) -> Option<([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS])> {
    let lane_count = lanes.len();
    if !(2..=INLINE_LANES).contains(&lane_count) {
        return None;
    }
    macro_rules! dispatch_matrix {
        ($L:expr, $T:expr) => {{
            let sorted = slots_are_non_decreasing(lanes);
            let has_sa = sa_tail_start < usize::MAX;
            let res = match (sorted, has_sa) {
                (true, false) => causal_rung_matrix_certified_u64::<$L, $T, true, false>(
                    ctrl,
                    lanes,
                    packeds,
                    min_lookahead_override,
                    sa_tail_start,
                ),
                (false, false) => causal_rung_matrix_certified_u64::<$L, $T, false, false>(
                    ctrl,
                    lanes,
                    packeds,
                    min_lookahead_override,
                    sa_tail_start,
                ),
                (true, true) => causal_rung_matrix_certified_u64::<$L, $T, true, true>(
                    ctrl,
                    lanes,
                    packeds,
                    min_lookahead_override,
                    sa_tail_start,
                ),
                (false, true) => causal_rung_matrix_certified_u64::<$L, $T, false, true>(
                    ctrl,
                    lanes,
                    packeds,
                    min_lookahead_override,
                    sa_tail_start,
                ),
            };
            match res {
                CertResult::Ok(v) => Some(v),
                CertResult::OutOfTier => None,
                CertResult::NearTie => causal_rung_matrix_exact::<$L, $T>(
                    ctrl,
                    lanes,
                    packeds,
                    min_lookahead_override,
                    sa_tail_start,
                ),
            }
        }};
    }
    match lane_count {
        2..=8 => dispatch_matrix!(8, 16),
        9..=16 => dispatch_matrix!(16, 32),
        17..=32 => dispatch_matrix!(32, 64),
        33..=64 => dispatch_matrix!(64, 128),
        65..=128 => dispatch_matrix!(128, 256),
        129..=256 => dispatch_matrix!(256, 512),
        _ => dispatch_matrix!(INLINE_LANES, 1024),
    }
}

enum CertResult<T> {
    Ok(T),
    OutOfTier,
    NearTie,
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn causal_rung_matrix_certified_u64<
    const LEAVES: usize,
    const TREE_LEN: usize,
    const SORTED: bool,
    const HAS_SA_TAIL: bool,
>(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    packeds: &[usize],
    min_lookahead_override: Option<usize>,
    sa_tail_start: usize,
) -> CertResult<([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS])> {
    let lane_count = lanes.len();
    let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);

    let mut max_drafts = [0u8; LEAVES];
    let mut total_ceiling = 0usize;
    let mut local_floor = lane_count;
    for (i, lane) in lanes.iter().enumerate() {
        local_floor += usize::from(lane.ceiling > 1);
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let drafts = ceiling - 1;
        if drafts > INLINE_DEPTHS || lane.slot > u32::MAX as usize {
            return CertResult::OutOfTier;
        }
        max_drafts[i] = drafts as u8;
        total_ceiling = total_ceiling.saturating_add(ceiling);
    }
    let local_floor = min_lookahead_override.unwrap_or(local_floor);

    let mut stale_lanes = [0u16; LEAVES];
    let mut stale_inline = [[0.0f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS];
    let mut stale_overflow = Vec::new();
    let mut lane_factors = [ctrl.cached_pop_factors_ref(); LEAVES];
    let stale_count = bind_synced_and_collect_stale::<LEAVES>(
        ctrl,
        lanes,
        &mut lane_factors,
        &mut stale_lanes,
        &mut stale_inline,
        &mut stale_overflow,
    );
    if stale_count > 0 {
        patch_stale_factors::<LEAVES>(
            &mut lane_factors,
            &stale_lanes,
            stale_count,
            &stale_inline,
            &stale_overflow,
        );
    }

    let mut inv_rank = [0u16; LEAVES];
    let mut inv_rank_to_lane = [0u16; LEAVES];
    if !SORTED {
        build_unsorted_ranks::<LEAVES>(lanes, &mut inv_rank, &mut inv_rank_to_lane);
    }

    let cond_table = ctrl.cached_cond_table_ref();
    let cond_bins = ctrl.cached_cond_bins_ref();

    let mut real_tree = [0u64; TREE_LEN];
    let mut real_hi = [0u64; LEAVES];
    let mut real_raw = [0.0f64; LEAVES];
    let mut real_d = [0u8; LEAVES];
    let mut real_bins = [0u8; LEAVES];
    let mut prev_cal = [1.0f64; LEAVES];

    for (i, lane) in lanes.iter().enumerate() {
        if max_drafts[i] > 0 {
            let c0 = sanitized_conf(lane.confidence[0]);
            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            if HAS_SA_TAIL {
                real_raw[i] = c0;
                let cal0 = if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * lane_factors[i][0])
                } else {
                    c0
                };
                if cal0 > 0.0 {
                    real_bins[i] = conf_bin(c0) as u8;
                    let cb = cal0.to_bits();
                    real_hi[i] = cb;
                    real_tree[LEAVES + i] = key51(cb, 0, ir);
                }
            } else if c0 > 0.0 {
                real_bins[i] = conf_bin(c0) as u8;
                let pb = c0.to_bits();
                real_hi[i] = pb;
                real_tree[LEAVES + i] = key51(pb, 0, ir);
            }
        }
    }

    let mut real_root = wt_build_u64::<LEAVES, TREE_LEN>(&mut real_tree);
    let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
    let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];

    let mut p_real = lane_count;
    let mut expected_real = lane_count as f64;
    let max_p_tail = packeds[rung_count - 1].min(total_ceiling);

    let mut near_tie_hit = false;
    let mut prev_real_prob = u64::MAX;
    let mut prev_real_key = 0u64;

    for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
        while p_real < p_u && real_root != 0 {
            let w = real_root;
            let i = if SORTED {
                ((LEAVES - 1) - ((w as usize) & (LEAVES - 1))) & (LEAVES - 1)
            } else {
                usize::from(inv_rank_to_lane[(w as usize) & (LEAVES - 1)]) & (LEAVES - 1)
            };
            let pb = real_hi[i];
            near_tie_hit |= pb > prev_real_prob;
            prev_real_prob = pb;
            prev_real_key = w;

            let val = f64::from_bits(pb);
            let d = usize::from(real_d[i]);
            let nd = d + 1;
            real_d[i] = nd as u8;
            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = sanitized_conf(lanes[i].confidence[nd]);
                real_bins[i] = conf_bin(sc) as u8;
                let nval = if HAS_SA_TAIL {
                    if nd < sa_tail_start {
                        let nr = real_raw[i] * sc;
                        real_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                let ok = nval > 0.0;
                let nb = nval.to_bits();
                real_hi[i] = std::hint::select_unpredictable(ok, nb, 0);
                std::hint::select_unpredictable(ok, key51(nb, nd, ir), 0)
            } else {
                real_hi[i] = 0;
                0
            };
            real_root = wt_upd_u64::<LEAVES, TREE_LEN>(&mut real_tree, i, nk);

            let cal = if HAS_SA_TAIL {
                val
            } else {
                let c = fast_min_cal(prev_cal[i], val * lane_factors[i][d]);
                prev_cal[i] = c;
                c
            };
            expected_real += cal;
            p_real += 1;
        }
        if near_tie_hit
            || boundary_has_inversion::<LEAVES, TREE_LEN>(
                &real_tree,
                &real_hi,
                lane_count,
                real_root,
                prev_real_key,
                prev_real_prob,
            )
        {
            return CertResult::NearTie;
        }
        expected_at[u] = expected_real;

        if u + 1 >= rung_count || p_real >= max_p_tail || real_root == 0 || p_u < local_floor {
            continue;
        }

        let mut next_idx = u + 1;
        while next_idx < rung_count && packeds[next_idx] <= p_real {
            delta_e_mat[pair_index(u, next_idx)] = 0.0;
            next_idx += 1;
        }
        if next_idx >= rung_count {
            continue;
        }
        let mut target_p = packeds[next_idx];

        let mut lt = real_tree;
        let mut lh = real_hi;
        let mut l_raw = real_raw;
        let mut ld = real_d;
        let mut lb = real_bins;
        let mut vc = prev_cal;

        let mut n_key = [0u64; LEAVES];
        let mut n_hi = [0u64; LEAVES];
        let mut n_raw = [0.0f64; LEAVES];
        for i in 0..lane_count {
            let h = lh[i];
            let nd = usize::from(ld[i]) + 1;
            if h != 0 && nd < usize::from(max_drafts[i]) {
                let cur = f64::from_bits(h);
                let sc = if HAS_SA_TAIL && nd >= sa_tail_start {
                    sanitized_conf(lanes[i].confidence[nd])
                } else {
                    let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                    let c = cond_table[nd & INLINE_DEPTH_MASK][pbin];
                    lb[i] = cond_bins[nd & INLINE_DEPTH_MASK][pbin];
                    c
                };
                let nval = if HAS_SA_TAIL {
                    if nd < sa_tail_start {
                        let nr = l_raw[i] * sc;
                        n_raw[i] = nr;
                        fast_min_cal(cur, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(cur, cur * sc)
                    }
                } else {
                    cur * sc
                };
                if nval > 0.0 {
                    let nb = nval.to_bits();
                    n_hi[i] = nb;
                    let ir = if SORTED {
                        ((LEAVES - 1) - i) as u64
                    } else {
                        u64::from(inv_rank[i])
                    };
                    n_key[i] = key51(nb, nd, ir);
                }
            }
        }

        let mut lr = real_root;
        let mut p_cur = p_real;
        let mut delta_e = 0.0f64;
        let mut prev_look_prob = u64::MAX;
        let mut prev_look_key = 0u64;

        while p_cur < max_p_tail && next_idx < rung_count && lr != 0 {
            let w = lr;
            let i = if SORTED {
                ((LEAVES - 1) - ((w as usize) & (LEAVES - 1))) & (LEAVES - 1)
            } else {
                usize::from(inv_rank_to_lane[(w as usize) & (LEAVES - 1)]) & (LEAVES - 1)
            };
            let pb = lh[i];
            let nk = n_key[i];
            let nh = n_hi[i];
            lh[i] = nh;
            if HAS_SA_TAIL {
                l_raw[i] = n_raw[i];
            }
            let d = usize::from(ld[i]);
            ld[i] = (d + 1) as u8;

            // Launch 8-byte branchless winner-tree update immediately so FP
            // calibration and `d + 2` precomputation run off the critical path.
            lr = wt_upd_u64::<LEAVES, TREE_LEN>(&mut lt, i, nk);

            near_tie_hit |= pb > prev_look_prob;
            prev_look_prob = pb;
            prev_look_key = w;

            let val = f64::from_bits(pb);
            let cal = if HAS_SA_TAIL {
                val
            } else {
                let c = fast_min_cal(vc[i], val * lane_factors[i][d]);
                vc[i] = c;
                c
            };
            delta_e += cal;
            p_cur += 1;

            let n2_d = d + 2;
            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            if !HAS_SA_TAIL && LEAVES >= 64 {
                // 100% branchless `d + 2` precomputation eliminates branch
                // mispredictions across mixed depths on wider tiers.
                let p1 = f64::from_bits(nh);
                let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                let sc = cond_table[n2_d & INLINE_DEPTH_MASK][pbin];
                let next_bin = cond_bins[n2_d & INLINE_DEPTH_MASK][pbin];
                let p2 = p1 * sc;
                let ok = (nh != 0) & (n2_d < usize::from(max_drafts[i])) & (p2 > 0.0);
                let p2_bits = p2.to_bits();
                lb[i] = std::hint::select_unpredictable(ok, next_bin, lb[i]);
                n_hi[i] = std::hint::select_unpredictable(ok, p2_bits, 0);
                n_key[i] = std::hint::select_unpredictable(ok, key51(p2_bits, n2_d, ir), 0);
            } else if nh != 0 && n2_d < usize::from(max_drafts[i]) {
                let p1 = f64::from_bits(nh);
                let sc = if HAS_SA_TAIL && n2_d >= sa_tail_start {
                    sanitized_conf(lanes[i].confidence[n2_d])
                } else {
                    let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                    let c = cond_table[n2_d & INLINE_DEPTH_MASK][pbin];
                    lb[i] = cond_bins[n2_d & INLINE_DEPTH_MASK][pbin];
                    c
                };
                let p2 = if HAS_SA_TAIL {
                    if n2_d < sa_tail_start {
                        let nr = l_raw[i] * sc;
                        n_raw[i] = nr;
                        fast_min_cal(p1, nr * lane_factors[i][n2_d])
                    } else {
                        fast_min_cal(p1, p1 * sc)
                    }
                } else {
                    p1 * sc
                };
                let ok = p2 > 0.0;
                let p2_bits = p2.to_bits();
                n_hi[i] = std::hint::select_unpredictable(ok, p2_bits, 0);
                n_key[i] = std::hint::select_unpredictable(ok, key51(p2_bits, n2_d, ir), 0);
            } else {
                n_hi[i] = 0;
                n_key[i] = 0;
            }

            if p_cur >= target_p {
                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
                target_p = if next_idx < rung_count {
                    packeds[next_idx]
                } else {
                    usize::MAX
                };
            }
        }
        if near_tie_hit
            || boundary_has_inversion::<LEAVES, TREE_LEN>(
                &lt,
                &lh,
                lane_count,
                lr,
                prev_look_key,
                prev_look_prob,
            )
        {
            return CertResult::NearTie;
        }
        while next_idx < rung_count {
            delta_e_mat[pair_index(u, next_idx)] = delta_e;
            next_idx += 1;
        }
    }

    CertResult::Ok((expected_at, delta_e_mat))
}

/// Branchless 128-bit `(u64, u64)` exact fallback for `causal_rung_matrix_fast`
/// when `< 2^-41` near-ties occur (zero `jb` branches, 100% bit-exact).
#[cold]
#[inline(never)]
fn causal_rung_matrix_exact<const LEAVES: usize, const TREE_LEN: usize>(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    packeds: &[usize],
    min_lookahead_override: Option<usize>,
    sa_tail_start: usize,
) -> Option<([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS])> {
    let lane_count = lanes.len();
    let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);

    let mut max_drafts = [0u8; LEAVES];
    let mut total_ceiling = 0usize;
    let mut local_floor = lane_count;
    for (i, lane) in lanes.iter().enumerate() {
        local_floor += usize::from(lane.ceiling > 1);
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let drafts = ceiling - 1;
        if drafts > INLINE_DEPTHS || lane.slot > u32::MAX as usize {
            return None;
        }
        max_drafts[i] = drafts as u8;
        total_ceiling = total_ceiling.saturating_add(ceiling);
    }
    let local_floor = min_lookahead_override.unwrap_or(local_floor);

    let mut stale_lanes = [0u16; LEAVES];
    let mut stale_inline = [[0.0f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS];
    let mut stale_overflow = Vec::new();
    let mut lane_factors = [ctrl.cached_pop_factors_ref(); LEAVES];
    let stale_count = bind_synced_and_collect_stale::<LEAVES>(
        ctrl,
        lanes,
        &mut lane_factors,
        &mut stale_lanes,
        &mut stale_inline,
        &mut stale_overflow,
    );
    if stale_count > 0 {
        patch_stale_factors::<LEAVES>(
            &mut lane_factors,
            &stale_lanes,
            stale_count,
            &stale_inline,
            &stale_overflow,
        );
    }

    let cond_table = ctrl.cached_cond_table_ref();
    let cond_bins = ctrl.cached_cond_bins_ref();

    let mut real_tree = [ExactNode::EMPTY; TREE_LEN];
    let mut real_raw = [0.0f64; LEAVES];
    let mut real_bins = [0u8; LEAVES];
    let mut prev_cal = [1.0f64; LEAVES];
    let has_sa = sa_tail_start < usize::MAX;
    for (i, lane) in lanes.iter().enumerate() {
        if max_drafts[i] > 0 {
            let c0 = sanitized_conf(lane.confidence[0]);
            let val0 = if has_sa {
                real_raw[i] = c0;
                if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * lane_factors[i][0])
                } else {
                    c0
                }
            } else {
                c0
            };
            if val0 > 0.0 {
                real_bins[i] = conf_bin(c0) as u8;
                let tie_key = (u64::from(lane.slot as u32) << 16) | u64::from(i as u16);
                real_tree[LEAVES + i] = ExactNode {
                    hi: val0.to_bits(),
                    lo: !tie_key,
                };
            }
        }
    }

    let mut real_root = wt_build_exact::<LEAVES, TREE_LEN>(&mut real_tree);
    let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
    let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];

    let mut p_real = lane_count;
    let mut expected_real = lane_count as f64;
    let max_p_tail = packeds[rung_count - 1].min(total_ceiling);

    for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
        while p_real < p_u && real_root.hi != 0 {
            let w = real_root;
            let val = f64::from_bits(w.hi);
            let tie = !w.lo;
            let d = ((tie >> 48) as usize) & INLINE_DEPTH_MASK;
            let i = (tie as usize) & (LEAVES - 1);

            let nd = d + 1;
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = sanitized_conf(lanes[i].confidence[nd]);
                real_bins[i] = conf_bin(sc) as u8;
                let nval = if has_sa {
                    if nd < sa_tail_start {
                        let nr = real_raw[i] * sc;
                        real_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                if nval > 0.0 {
                    ExactNode {
                        hi: nval.to_bits(),
                        lo: w.lo - (1u64 << 48),
                    }
                } else {
                    ExactNode::EMPTY
                }
            } else {
                ExactNode::EMPTY
            };
            real_root = wt_upd_exact::<LEAVES, TREE_LEN>(&mut real_tree, i, nk);

            let cal = if has_sa {
                val
            } else {
                let c = fast_min_cal(prev_cal[i], val * lane_factors[i][d]);
                prev_cal[i] = c;
                c
            };
            expected_real += cal;
            p_real += 1;
        }
        expected_at[u] = expected_real;

        if u + 1 >= rung_count || p_real >= max_p_tail || real_root.hi == 0 || p_u < local_floor {
            continue;
        }

        let mut next_idx = u + 1;
        while next_idx < rung_count && packeds[next_idx] <= p_real {
            delta_e_mat[pair_index(u, next_idx)] = 0.0;
            next_idx += 1;
        }
        if next_idx >= rung_count {
            continue;
        }
        let mut target_p = packeds[next_idx];

        let mut lt = real_tree;
        let mut l_raw = real_raw;
        let mut lb = real_bins;
        let mut vc = prev_cal;
        let mut lr = real_root;
        let mut p_cur = p_real;
        let mut delta_e = 0.0f64;

        while p_cur < max_p_tail && next_idx < rung_count && lr.hi != 0 {
            let w = lr;
            let val = f64::from_bits(w.hi);
            let tie = !w.lo;
            let d = ((tie >> 48) as usize) & INLINE_DEPTH_MASK;
            let i = (tie as usize) & (LEAVES - 1);

            let nd = d + 1;
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = if nd >= sa_tail_start {
                    sanitized_conf(lanes[i].confidence[nd])
                } else {
                    let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                    let c = cond_table[nd & INLINE_DEPTH_MASK][pbin];
                    lb[i] = cond_bins[nd & INLINE_DEPTH_MASK][pbin];
                    c
                };
                let nval = if has_sa {
                    if nd < sa_tail_start {
                        let nr = l_raw[i] * sc;
                        l_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                if nval > 0.0 {
                    ExactNode {
                        hi: nval.to_bits(),
                        lo: w.lo - (1u64 << 48),
                    }
                } else {
                    ExactNode::EMPTY
                }
            } else {
                ExactNode::EMPTY
            };
            lr = wt_upd_exact::<LEAVES, TREE_LEN>(&mut lt, i, nk);

            let cal = if has_sa {
                val
            } else {
                let c = fast_min_cal(vc[i], val * lane_factors[i][d]);
                vc[i] = c;
                c
            };
            delta_e += cal;
            p_cur += 1;

            if p_cur >= target_p {
                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
                target_p = if next_idx < rung_count {
                    packeds[next_idx]
                } else {
                    usize::MAX
                };
            }
        }
        while next_idx < rung_count {
            delta_e_mat[pair_index(u, next_idx)] = delta_e;
            next_idx += 1;
        }
    }

    Some((expected_at, delta_e_mat))
}

// ============================================================================
// 2. `walk_rungs_fast`: Certified 8-byte `u64` + Upper-Bound Exit + `3cyc` Fallback
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn walk_rungs_fast(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    candidates: &[&NamedSpecGraph],
    cand_us: &[f64],
    total_ceiling: usize,
    lambda: f64,
    sa_tail_start: usize,
) -> Option<(usize, f64)> {
    let lane_count = lanes.len();
    if !(2..=INLINE_LANES).contains(&lane_count) {
        return None;
    }
    macro_rules! dispatch_walk {
        ($L:expr, $T:expr) => {{
            let sorted = slots_are_non_decreasing(lanes);
            let has_sa = sa_tail_start < usize::MAX;
            let res = match (sorted, has_sa) {
                (true, false) => walk_rungs_certified_u64::<$L, $T, true, false>(
                    ctrl,
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                ),
                (false, false) => walk_rungs_certified_u64::<$L, $T, false, false>(
                    ctrl,
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                ),
                (true, true) => walk_rungs_certified_u64::<$L, $T, true, true>(
                    ctrl,
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                ),
                (false, true) => walk_rungs_certified_u64::<$L, $T, false, true>(
                    ctrl,
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                ),
            };
            match res {
                CertResult::Ok(v) => Some(v),
                CertResult::OutOfTier => None,
                CertResult::NearTie => walk_rungs_exact::<$L, $T>(
                    ctrl,
                    lanes,
                    candidates,
                    cand_us,
                    total_ceiling,
                    lambda,
                    sa_tail_start,
                ),
            }
        }};
    }
    match lane_count {
        2..=8 => dispatch_walk!(8, 16),
        9..=16 => dispatch_walk!(16, 32),
        17..=32 => dispatch_walk!(32, 64),
        33..=64 => dispatch_walk!(64, 128),
        65..=128 => dispatch_walk!(128, 256),
        129..=256 => dispatch_walk!(256, 512),
        _ => dispatch_walk!(INLINE_LANES, 1024),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn walk_rungs_certified_u64<
    const LEAVES: usize,
    const TREE_LEN: usize,
    const SORTED: bool,
    const HAS_SA_TAIL: bool,
>(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    candidates: &[&NamedSpecGraph],
    cand_us: &[f64],
    total_ceiling: usize,
    lambda: f64,
    sa_tail_start: usize,
) -> CertResult<(usize, f64)> {
    let lane_count = lanes.len();
    let mut max_drafts = [0u8; LEAVES];
    let mut total_avail_p = lane_count;
    for (i, lane) in lanes.iter().enumerate() {
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let drafts = lane.ceiling.clamp(1, max_avail + 1) - 1;
        if drafts > INLINE_DEPTHS || lane.slot > u32::MAX as usize {
            return CertResult::OutOfTier;
        }
        max_drafts[i] = drafts as u8;
        total_avail_p = total_avail_p.saturating_add(drafts);
    }

    let mut stale_lanes = [0u16; LEAVES];
    let mut stale_inline = [[0.0f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS];
    let mut stale_overflow = Vec::new();
    let mut lane_factors = [ctrl.cached_pop_factors_ref(); LEAVES];
    let stale_count = bind_synced_and_collect_stale::<LEAVES>(
        ctrl,
        lanes,
        &mut lane_factors,
        &mut stale_lanes,
        &mut stale_inline,
        &mut stale_overflow,
    );
    if stale_count > 0 {
        patch_stale_factors::<LEAVES>(
            &mut lane_factors,
            &stale_lanes,
            stale_count,
            &stale_inline,
            &stale_overflow,
        );
    }

    // Upper bound on per-depth calibration factor across active lanes for the
    // monotonic early exit (`any_rung_reachable`). Unused under `HAS_SA_TAIL`,
    // where tree keys already store monotone calibrated survival directly.
    let max_factor_safe = if HAS_SA_TAIL {
        1.0f64
    } else {
        let mut max_factor = 1.0f64;
        if ctrl.slots_empty() {
            let max_md = max_drafts[..lane_count].iter().copied().max().unwrap_or(0);
            for &f in ctrl
                .cached_pop_factors_ref()
                .iter()
                .take(usize::from(max_md))
            {
                if f > max_factor {
                    max_factor = f;
                }
            }
        } else {
            for (i, &md) in max_drafts.iter().enumerate().take(lane_count) {
                let factors = lane_factors[i];
                for &f in factors.iter().take(usize::from(md)) {
                    if f > max_factor {
                        max_factor = f;
                    }
                }
            }
        }
        max_factor * (1.0 + 1e-9)
    };

    let mut inv_rank = [0u16; LEAVES];
    let mut inv_rank_to_lane = [0u16; LEAVES];
    if !SORTED {
        build_unsorted_ranks::<LEAVES>(lanes, &mut inv_rank, &mut inv_rank_to_lane);
    }

    let cond_table = ctrl.cached_cond_table_ref();
    let cond_bins = ctrl.cached_cond_bins_ref();

    let mut real_tree = [0u64; TREE_LEN];
    let mut real_hi = [0u64; LEAVES];
    let mut real_raw = [0.0f64; LEAVES];
    let mut real_d = [0u8; LEAVES];
    let mut real_bins = [0u8; LEAVES];
    let mut prev_cal = [1.0f64; LEAVES];

    for (i, lane) in lanes.iter().enumerate() {
        if max_drafts[i] > 0 {
            let c0 = sanitized_conf(lane.confidence[0]);
            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            if HAS_SA_TAIL {
                real_raw[i] = c0;
                let cal0 = if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * lane_factors[i][0])
                } else {
                    c0
                };
                if cal0 > 0.0 {
                    real_bins[i] = conf_bin(c0) as u8;
                    let cb = cal0.to_bits();
                    real_hi[i] = cb;
                    real_tree[LEAVES + i] = key51(cb, 0, ir);
                }
            } else if c0 > 0.0 {
                real_bins[i] = conf_bin(c0) as u8;
                let pb = c0.to_bits();
                real_hi[i] = pb;
                real_tree[LEAVES + i] = key51(pb, 0, ir);
            }
        }
    }

    let mut real_root = wt_build_u64::<LEAVES, TREE_LEN>(&mut real_tree);
    let mut p_real = lane_count;
    let mut expected_real = lane_count as f64;
    let mut chosen_u = 0usize;
    let max_p_tail = candidates
        .last()
        .map_or(lane_count, |c| c.graph.packed)
        .min(total_ceiling);
    let effective_max_p = max_p_tail.min(total_avail_p);

    let mut near_tie_hit = false;
    let mut prev_real_prob = u64::MAX;
    let mut prev_real_key = 0u64;

    for u in 0..candidates.len() {
        let p_u = candidates[u].graph.packed;
        while p_real < p_u && real_root != 0 {
            let w = real_root;
            let i = if SORTED {
                ((LEAVES - 1) - ((w as usize) & (LEAVES - 1))) & (LEAVES - 1)
            } else {
                usize::from(inv_rank_to_lane[(w as usize) & (LEAVES - 1)]) & (LEAVES - 1)
            };
            let pb = real_hi[i];
            near_tie_hit |= pb > prev_real_prob;
            prev_real_prob = pb;
            prev_real_key = w;

            let val = f64::from_bits(pb);
            let d = usize::from(real_d[i]);
            let nd = d + 1;
            real_d[i] = nd as u8;
            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = sanitized_conf(lanes[i].confidence[nd]);
                real_bins[i] = conf_bin(sc) as u8;
                let nval = if HAS_SA_TAIL {
                    if nd < sa_tail_start {
                        let nr = real_raw[i] * sc;
                        real_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                let ok = nval > 0.0;
                let nb = nval.to_bits();
                real_hi[i] = std::hint::select_unpredictable(ok, nb, 0);
                std::hint::select_unpredictable(ok, key51(nb, nd, ir), 0)
            } else {
                real_hi[i] = 0;
                0
            };
            real_root = wt_upd_u64::<LEAVES, TREE_LEN>(&mut real_tree, i, nk);

            let cal = if HAS_SA_TAIL {
                val
            } else {
                let c = fast_min_cal(prev_cal[i], val * lane_factors[i][d]);
                prev_cal[i] = c;
                c
            };
            expected_real += cal;
            p_real += 1;
        }
        if near_tie_hit
            || boundary_has_inversion::<LEAVES, TREE_LEN>(
                &real_tree,
                &real_hi,
                lane_count,
                real_root,
                prev_real_key,
                prev_real_prob,
            )
        {
            return CertResult::NearTie;
        }
        chosen_u = u;

        if u + 1 >= candidates.len() || p_u >= total_ceiling {
            break;
        }

        let t_u = cand_us[u];
        let mut next_idx = u + 1;
        if real_root == 0 {
            let upgrade = p_u < effective_max_p
                && finish_zero_tail_candidates(
                    candidates,
                    cand_us,
                    next_idx,
                    t_u,
                    effective_max_p,
                    max_p_tail,
                    0.0,
                    lambda,
                );
            if !upgrade {
                break;
            }
            continue;
        }

        // Fast upfront upper-bound check before copying the tree for lookahead!
        // Under unified SA (`HAS_SA_TAIL`), keys directly store monotone calibrated
        // survival `cal(d)`, so `top_val * (1 + 1e-9)` is an exact sound upper bound
        // across both DSpark and SA tail entries with no `max_factor` inflation.
        if (real_root & BAND_MASK) > MIN_ACTIVE_HI51 {
            let top_i = if SORTED {
                ((LEAVES - 1) - ((real_root as usize) & (LEAVES - 1))) & (LEAVES - 1)
            } else {
                usize::from(inv_rank_to_lane[(real_root as usize) & (LEAVES - 1)]) & (LEAVES - 1)
            };
            let top_val = f64::from_bits(real_hi[top_i]);
            let upper = if HAS_SA_TAIL {
                (top_val * (1.0 + 1e-9)).min(1.0)
            } else {
                (top_val * max_factor_safe).min(1.0)
            };
            if !any_rung_reachable(
                candidates, cand_us, next_idx, t_u, p_u, max_p_tail, 0.0, lambda, upper,
            ) {
                break;
            }
        }

        let mut lt = real_tree;
        let mut lh = real_hi;
        let mut l_raw = real_raw;
        let mut ld = real_d;
        let mut lb = real_bins;
        let mut vc = prev_cal;
        let mut lr = real_root;

        let mut p_cur = p_u;
        let mut delta_e = 0.0f64;
        let mut target_p = candidates[next_idx].graph.packed;
        let mut upgrade = false;
        let mut pops = 0usize;
        let mut prev_look_prob = u64::MAX;
        let mut prev_look_key = 0u64;

        while p_cur < max_p_tail && lr != 0 {
            let w = lr;
            let i = if SORTED {
                ((LEAVES - 1) - ((w as usize) & (LEAVES - 1))) & (LEAVES - 1)
            } else {
                usize::from(inv_rank_to_lane[(w as usize) & (LEAVES - 1)]) & (LEAVES - 1)
            };
            let pb = lh[i];
            let val = f64::from_bits(pb);
            let d = usize::from(ld[i]);
            let nd = d + 1;
            ld[i] = nd as u8;

            let ir = if SORTED {
                ((LEAVES - 1) - i) as u64
            } else {
                u64::from(inv_rank[i])
            };
            let nk = if !HAS_SA_TAIL && LEAVES >= 64 {
                let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                let sc = cond_table[nd & INLINE_DEPTH_MASK][pbin];
                let next_bin = cond_bins[nd & INLINE_DEPTH_MASK][pbin];
                let np = val * sc;
                let ok = (nd < usize::from(max_drafts[i])) & (np > 0.0);
                let npb = np.to_bits();
                lb[i] = std::hint::select_unpredictable(ok, next_bin, lb[i]);
                lh[i] = std::hint::select_unpredictable(ok, npb, 0);
                std::hint::select_unpredictable(ok, key51(npb, nd, ir), 0)
            } else if nd < usize::from(max_drafts[i]) {
                let sc = if HAS_SA_TAIL && nd >= sa_tail_start {
                    sanitized_conf(lanes[i].confidence[nd])
                } else {
                    let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                    let c = cond_table[nd & INLINE_DEPTH_MASK][pbin];
                    lb[i] = cond_bins[nd & INLINE_DEPTH_MASK][pbin];
                    c
                };
                let nval = if HAS_SA_TAIL {
                    if nd < sa_tail_start {
                        let nr = l_raw[i] * sc;
                        l_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                let ok = nval > 0.0;
                let nb = nval.to_bits();
                lh[i] = std::hint::select_unpredictable(ok, nb, 0);
                std::hint::select_unpredictable(ok, key51(nb, nd, ir), 0)
            } else {
                lh[i] = 0;
                0
            };
            lr = wt_upd_u64::<LEAVES, TREE_LEN>(&mut lt, i, nk);

            near_tie_hit |= pb > prev_look_prob;
            prev_look_prob = pb;
            prev_look_key = w;

            let cal = if HAS_SA_TAIL {
                val
            } else {
                let c = fast_min_cal(vc[i], val * lane_factors[i][d]);
                vc[i] = c;
                c
            };
            delta_e += cal;
            p_cur += 1;
            pops += 1;

            if p_cur == target_p || p_cur == max_p_tail {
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
                if upgrade || next_idx >= candidates.len() {
                    break;
                }
                target_p = candidates[next_idx].graph.packed;
            }

            // Periodic monotonic upper-bound early exit: once `top_val` has
            // decayed enough that no remaining rung can reach `lambda * dt`,
            // terminate lookahead immediately.
            if (pops & 15) == 0 && lr != 0 && (lr & BAND_MASK) > MIN_ACTIVE_HI51 {
                let top_i = if SORTED {
                    ((LEAVES - 1) - ((lr as usize) & (LEAVES - 1))) & (LEAVES - 1)
                } else {
                    usize::from(inv_rank_to_lane[(lr as usize) & (LEAVES - 1)]) & (LEAVES - 1)
                };
                let top_val = f64::from_bits(lh[top_i]);
                let upper = if HAS_SA_TAIL {
                    (top_val * (1.0 + 1e-9)).min(1.0)
                } else {
                    (top_val * max_factor_safe).min(1.0)
                };
                if !any_rung_reachable(
                    candidates, cand_us, next_idx, t_u, p_cur, max_p_tail, delta_e, lambda, upper,
                ) {
                    break;
                }
            }
        }
        if !upgrade && lr == 0 && p_cur < effective_max_p {
            upgrade = finish_zero_tail_candidates(
                candidates,
                cand_us,
                next_idx,
                t_u,
                effective_max_p,
                max_p_tail,
                delta_e,
                lambda,
            );
        }
        if near_tie_hit
            || boundary_has_inversion::<LEAVES, TREE_LEN>(
                &lt,
                &lh,
                lane_count,
                lr,
                prev_look_key,
                prev_look_prob,
            )
        {
            return CertResult::NearTie;
        }
        if !upgrade {
            break;
        }
    }

    CertResult::Ok((chosen_u, expected_real))
}

/// Branchless 128-bit `(u64, u64)` exact fallback for `walk_rungs_fast` when
/// `< 2^-41` near-ties occur (zero `jb` branches, 100% bit-exact).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn walk_rungs_exact<const LEAVES: usize, const TREE_LEN: usize>(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    candidates: &[&NamedSpecGraph],
    cand_us: &[f64],
    total_ceiling: usize,
    lambda: f64,
    sa_tail_start: usize,
) -> Option<(usize, f64)> {
    let lane_count = lanes.len();
    let mut max_drafts = [0u8; LEAVES];
    let mut total_avail_p = lane_count;
    for (i, lane) in lanes.iter().enumerate() {
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let drafts = lane.ceiling.clamp(1, max_avail + 1) - 1;
        if drafts > INLINE_DEPTHS || lane.slot > u32::MAX as usize {
            return None;
        }
        max_drafts[i] = drafts as u8;
        total_avail_p = total_avail_p.saturating_add(drafts);
    }

    let mut stale_lanes = [0u16; LEAVES];
    let mut stale_inline = [[0.0f64; INLINE_DEPTHS_PADDED]; INLINE_STALE_SLOTS];
    let mut stale_overflow = Vec::new();
    let mut lane_factors = [ctrl.cached_pop_factors_ref(); LEAVES];
    let stale_count = bind_synced_and_collect_stale::<LEAVES>(
        ctrl,
        lanes,
        &mut lane_factors,
        &mut stale_lanes,
        &mut stale_inline,
        &mut stale_overflow,
    );
    if stale_count > 0 {
        patch_stale_factors::<LEAVES>(
            &mut lane_factors,
            &stale_lanes,
            stale_count,
            &stale_inline,
            &stale_overflow,
        );
    }

    let has_sa = sa_tail_start < usize::MAX;
    let max_factor_safe = if has_sa {
        1.0f64
    } else {
        let mut max_factor = 1.0f64;
        if ctrl.slots_empty() {
            let max_md = max_drafts[..lane_count].iter().copied().max().unwrap_or(0);
            for &f in ctrl
                .cached_pop_factors_ref()
                .iter()
                .take(usize::from(max_md))
            {
                if f > max_factor {
                    max_factor = f;
                }
            }
        } else {
            for (i, &md) in max_drafts.iter().enumerate().take(lane_count) {
                for &f in lane_factors[i].iter().take(usize::from(md)) {
                    if f > max_factor {
                        max_factor = f;
                    }
                }
            }
        }
        max_factor * (1.0 + 1e-9)
    };

    let cond_table = ctrl.cached_cond_table_ref();
    let cond_bins = ctrl.cached_cond_bins_ref();

    let mut real_tree = [ExactNode::EMPTY; TREE_LEN];
    let mut real_raw = [0.0f64; LEAVES];
    let mut real_bins = [0u8; LEAVES];
    let mut prev_cal = [1.0f64; LEAVES];
    for (i, lane) in lanes.iter().enumerate() {
        if max_drafts[i] > 0 {
            let c0 = sanitized_conf(lane.confidence[0]);
            let val0 = if has_sa {
                real_raw[i] = c0;
                if 0 < sa_tail_start {
                    fast_min_cal(1.0, c0 * lane_factors[i][0])
                } else {
                    c0
                }
            } else {
                c0
            };
            if val0 > 0.0 {
                real_bins[i] = conf_bin(c0) as u8;
                let tie_key = (u64::from(lane.slot as u32) << 16) | u64::from(i as u16);
                real_tree[LEAVES + i] = ExactNode {
                    hi: val0.to_bits(),
                    lo: !tie_key,
                };
            }
        }
    }

    let mut real_root = wt_build_exact::<LEAVES, TREE_LEN>(&mut real_tree);
    let mut p_real = lane_count;
    let mut expected_real = lane_count as f64;
    let mut chosen_u = 0usize;
    let max_p_tail = candidates
        .last()
        .map_or(lane_count, |c| c.graph.packed)
        .min(total_ceiling);
    let effective_max_p = max_p_tail.min(total_avail_p);

    for u in 0..candidates.len() {
        let p_u = candidates[u].graph.packed;
        while p_real < p_u && real_root.hi != 0 {
            let w = real_root;
            let val = f64::from_bits(w.hi);
            let tie = !w.lo;
            let d = ((tie >> 48) as usize) & INLINE_DEPTH_MASK;
            let i = (tie as usize) & (LEAVES - 1);

            let nd = d + 1;
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = sanitized_conf(lanes[i].confidence[nd]);
                real_bins[i] = conf_bin(sc) as u8;
                let nval = if has_sa {
                    if nd < sa_tail_start {
                        let nr = real_raw[i] * sc;
                        real_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                if nval > 0.0 {
                    ExactNode {
                        hi: nval.to_bits(),
                        lo: w.lo - (1u64 << 48),
                    }
                } else {
                    ExactNode::EMPTY
                }
            } else {
                ExactNode::EMPTY
            };
            real_root = wt_upd_exact::<LEAVES, TREE_LEN>(&mut real_tree, i, nk);

            let cal = if has_sa {
                val
            } else {
                let c = fast_min_cal(prev_cal[i], val * lane_factors[i][d]);
                prev_cal[i] = c;
                c
            };
            expected_real += cal;
            p_real += 1;
        }
        chosen_u = u;

        if u + 1 >= candidates.len() || p_u >= total_ceiling {
            break;
        }

        let t_u = cand_us[u];
        let mut next_idx = u + 1;
        if real_root.hi == 0 {
            let upgrade = p_u < effective_max_p
                && finish_zero_tail_candidates(
                    candidates,
                    cand_us,
                    next_idx,
                    t_u,
                    effective_max_p,
                    max_p_tail,
                    0.0,
                    lambda,
                );
            if !upgrade {
                break;
            }
            continue;
        }

        let mut lt = real_tree;
        let mut l_raw = real_raw;
        let mut lb = real_bins;
        let mut vc = prev_cal;
        let mut lr = real_root;
        let mut p_cur = p_u;
        let mut delta_e = 0.0f64;
        let mut target_p = candidates[next_idx].graph.packed;
        let mut upgrade = false;
        let mut pops = 0usize;

        while p_cur < max_p_tail && lr.hi != 0 {
            let w = lr;
            let val = f64::from_bits(w.hi);
            let tie = !w.lo;
            let d = ((tie >> 48) as usize) & INLINE_DEPTH_MASK;
            let i = (tie as usize) & (LEAVES - 1);

            let nd = d + 1;
            let nk = if nd < usize::from(max_drafts[i]) {
                let sc = if nd >= sa_tail_start {
                    sanitized_conf(lanes[i].confidence[nd])
                } else {
                    let pbin = usize::from(lb[i]) & (COND_CONF_BINS - 1);
                    let c = cond_table[nd & INLINE_DEPTH_MASK][pbin];
                    lb[i] = cond_bins[nd & INLINE_DEPTH_MASK][pbin];
                    c
                };
                let nval = if has_sa {
                    if nd < sa_tail_start {
                        let nr = l_raw[i] * sc;
                        l_raw[i] = nr;
                        fast_min_cal(val, nr * lane_factors[i][nd])
                    } else {
                        fast_min_cal(val, val * sc)
                    }
                } else {
                    val * sc
                };
                if nval > 0.0 {
                    ExactNode {
                        hi: nval.to_bits(),
                        lo: w.lo - (1u64 << 48),
                    }
                } else {
                    ExactNode::EMPTY
                }
            } else {
                ExactNode::EMPTY
            };
            lr = wt_upd_exact::<LEAVES, TREE_LEN>(&mut lt, i, nk);

            let cal = if has_sa {
                val
            } else {
                let c = fast_min_cal(vc[i], val * lane_factors[i][d]);
                vc[i] = c;
                c
            };
            delta_e += cal;
            p_cur += 1;
            pops += 1;

            if p_cur == target_p || p_cur == max_p_tail {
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
                if upgrade || next_idx >= candidates.len() {
                    break;
                }
                target_p = candidates[next_idx].graph.packed;
            }

            if (pops & 15) == 0 && lr.hi != 0 {
                let top_val = f64::from_bits(lr.hi);
                let upper = if has_sa {
                    top_val
                } else {
                    (top_val * max_factor_safe).min(1.0)
                };
                if !any_rung_reachable(
                    candidates, cand_us, next_idx, t_u, p_cur, max_p_tail, delta_e, lambda, upper,
                ) {
                    break;
                }
            }
        }
        if !upgrade && lr.hi == 0 && p_cur < effective_max_p {
            upgrade = finish_zero_tail_candidates(
                candidates,
                cand_us,
                next_idx,
                t_u,
                effective_max_p,
                max_p_tail,
                delta_e,
                lambda,
            );
        }
        if !upgrade {
            break;
        }
    }

    Some((chosen_u, expected_real))
}

// ============================================================================
// 3. `expected_emitted_fast`: O(1)/O(L) Zero-Draft Bypass + Partial Log-MSD Top-K
// ============================================================================

const LOG_B256: usize = 256;
const LOG_SHIFT_256: u32 = 48;
const LOG_BASE_256: u64 = 0x3EF1;

#[derive(Clone, Copy)]
struct SingleBudgetItem {
    prob_bits: u64,
    cal: f64,
    tie_inv: u32,
}

impl SingleBudgetItem {
    const ZERO: Self = Self {
        prob_bits: 0,
        cal: 0.0,
        tie_inv: 0,
    };

    #[inline(always)]
    fn beats(self, other: Self) -> bool {
        (self.prob_bits > other.prob_bits)
            | ((self.prob_bits == other.prob_bits) & (self.tie_inv > other.tie_inv))
    }
}

#[inline(always)]
fn log_bucket_256(prob_bits: u64) -> usize {
    let top = prob_bits >> LOG_SHIFT_256;
    if top <= LOG_BASE_256 {
        0
    } else {
        ((top - LOG_BASE_256) as usize).min(LOG_B256 - 1)
    }
}

#[inline(always)]
fn sort_single_items_desc(slice: &mut [SingleBudgetItem]) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    if n <= 32 {
        for i in 1..n {
            let item = slice[i];
            let mut j = i;
            while j > 0 && item.beats(slice[j - 1]) {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = item;
        }
    } else {
        slice.sort_unstable_by(|a, b| {
            b.prob_bits
                .cmp(&a.prob_bits)
                .then_with(|| b.tie_inv.cmp(&a.tie_inv))
        });
    }
}

struct SingleBudgetScratch {
    raw: Vec<SingleBudgetItem>,
    sorted: Vec<SingleBudgetItem>,
}

impl SingleBudgetScratch {
    fn new() -> Self {
        Self {
            raw: Vec::new(),
            sorted: Vec::new(),
        }
    }
}

thread_local! {
    static SINGLE_BUDGET_SCRATCH: RefCell<SingleBudgetScratch> =
        RefCell::new(SingleBudgetScratch::new());
}

/// Bit-exact fast path for `expected_emitted_single_budget` using O(1)/O(L)
/// zero-draft bypass (`CeilingCap`) and partial Log-MSD top-K selection over
/// safe TLS scratch (`SingleCandidate`, `CostCalibration`).
#[inline(never)]
pub(super) fn expected_emitted_fast(
    ctrl: &SplitDepthController,
    lanes: &[SplitLaneInput<'_>],
    packed: usize,
    sa_tail_start: usize,
) -> Option<f64> {
    let lane_count = lanes.len();
    if !(2..=INLINE_LANES).contains(&lane_count) {
        return None;
    }
    if packed <= lane_count {
        return Some(lane_count as f64);
    }

    let mut max_drafts = [0u8; INLINE_LANES];
    let mut total_extra = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        let max_avail = lane.confidence.len().min(MAX_SPECULATIVE_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let drafts = ceiling - 1;
        if drafts > INLINE_DEPTHS || lane.slot > u32::MAX as usize {
            return None;
        }
        max_drafts[i] = drafts as u8;
        total_extra += drafts;
    }
    let max_steps = packed.saturating_sub(lane_count).min(total_extra);
    if max_steps == 0 {
        return Some(lane_count as f64);
    }

    let sorted_slots = slots_are_non_decreasing(lanes);
    let mut lane_rank = [0u16; INLINE_LANES];
    if !sorted_slots {
        let mut order = [(0u32, 0u16); INLINE_LANES];
        for (i, lane) in lanes.iter().enumerate() {
            order[i] = (lane.slot as u32, i as u16);
        }
        order[..lane_count].sort_unstable();
        for (rank, &(_, lane)) in order[..lane_count].iter().enumerate() {
            lane_rank[lane as usize] = rank as u16;
        }
    }

    let has_slots = !ctrl.slots_empty();
    let has_sa = sa_tail_start < usize::MAX;
    let pop_factors = ctrl.cached_pop_factors_ref();

    let expected = SINGLE_BUDGET_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.raw.clear();
        let cap = sc.raw.capacity();
        if cap < total_extra {
            sc.raw.reserve(total_extra - cap);
        }

        for (i, lane) in lanes.iter().enumerate() {
            let md = usize::from(max_drafts[i]);
            if md == 0 {
                continue;
            }
            let stale_buf;
            let factors: &[f64; INLINE_DEPTHS_PADDED] = if !has_slots {
                pop_factors
            } else if let Some(f) = ctrl.lane_factors_if_synced(lane.slot, lane.generation) {
                f
            } else if let Some(b) = ctrl.compute_stale_slot_factors(lane.slot, lane.generation) {
                stale_buf = b;
                &stale_buf
            } else {
                pop_factors
            };
            let rank = if sorted_slots {
                i as u32
            } else {
                u32::from(lane_rank[i])
            };
            let mut prob = 1.0f64;
            let mut v_cal = 1.0f64;
            for (d, &factor) in factors.iter().enumerate().take(md) {
                let step = sanitized_conf(lane.confidence[d]);
                prob *= step;
                let cal = if d < sa_tail_start {
                    fast_min_cal(v_cal, prob * factor)
                } else {
                    fast_min_cal(v_cal, v_cal * step)
                };
                let key_val = if has_sa { cal } else { prob };
                if key_val <= 0.0 {
                    break;
                }
                v_cal = cal;
                let tie_inv = !(((d as u32) << 9) | rank);
                sc.raw.push(SingleBudgetItem {
                    prob_bits: key_val.to_bits(),
                    cal,
                    tie_inv,
                });
            }
        }

        let n = sc.raw.len();
        let take = max_steps.min(n);
        if take == 0 {
            return lane_count as f64;
        }
        let SingleBudgetScratch { raw, sorted } = &mut *sc;
        if n <= 64 {
            sort_single_items_desc(raw);
            let mut expected = lane_count as f64;
            for item in &raw[..take] {
                expected += item.cal;
            }
            return expected;
        }

        let mut counts = [0u16; LOG_B256];
        let mut min_b = LOG_B256 - 1;
        let mut max_b = 0usize;
        for item in raw.iter() {
            let b = log_bucket_256(item.prob_bits);
            counts[b] += 1;
            min_b = min_b.min(b);
            max_b = max_b.max(b);
        }
        let mut wp = [0u16; LOG_B256];
        let mut sum = 0usize;
        let mut stop_b = min_b;
        for b in (min_b..=max_b).rev() {
            wp[b] = sum as u16;
            sum += usize::from(counts[b]);
            if sum >= take {
                stop_b = b;
                break;
            }
        }
        if sorted.len() < sum {
            sorted.resize(sum, SingleBudgetItem::ZERO);
        }
        let offsets = wp;
        for &item in raw.iter() {
            let b = log_bucket_256(item.prob_bits);
            if b >= stop_b {
                let dst = usize::from(wp[b]);
                wp[b] = (dst + 1) as u16;
                sorted[dst] = item;
            }
        }
        let mut expected = lane_count as f64;
        for b in (stop_b..=max_b).rev() {
            let start = usize::from(offsets[b]);
            let end = usize::from(wp[b]);
            if end - start > 1 {
                sort_single_items_desc(&mut sorted[start..end]);
            }
            let end_take = end.min(take);
            for item in &sorted[start..end_take] {
                expected += item.cal;
            }
            if end_take == take {
                break;
            }
        }
        expected
    });

    Some(expected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::split_depth::SplitLaneOutcome;
    use ember_core::mtp::SpecGraph;

    fn make_graph(batch: usize, packed: usize, drafts: usize, width: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x{width}-drafts{drafts}-tokens{packed}"),
            graph: SpecGraph {
                batch,
                drafts,
                width,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: width as u64,
            draft_cursor_lag: Some(0),
        }
    }

    #[test]
    fn certified_u64_and_exact_fallback_match_general_bit_for_bit_across_all_tiers_and_edge_cases()
    {
        let mut ctrl = SplitDepthController::new();
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Warm population + stale slots: populate 256 slots, then advance `pop_epoch`
        // 24 times on slots 0..8 so slots 8..256 have `synced_epoch != pop_epoch`.
        let init_confs: Vec<[f32; 7]> = (0..256)
            .map(|i| {
                std::array::from_fn(|d| {
                    let base = 0.94 - (d as f32) * 0.08;
                    (base - ((i % 9) as f32) * 0.04).clamp(0.05, 0.99)
                })
            })
            .collect();
        let init_outcomes: Vec<SplitLaneOutcome<'_>> = (0..256)
            .map(|s| SplitLaneOutcome {
                slot: s,
                generation: 1,
                offered: 7,
                accepted: (s % 7) + 1,
                confidence: &init_confs[s],
                survival: None,
            })
            .collect();
        ctrl.observe_round(64, 256, 1_200, 60, 14_000, true, 180, &init_outcomes);
        for round in 0..24usize {
            let sub: Vec<SplitLaneOutcome<'_>> = (0..8)
                .map(|s| SplitLaneOutcome {
                    slot: s,
                    generation: 1,
                    offered: 7,
                    accepted: (s + round) % 8,
                    confidence: &init_confs[s],
                    survival: None,
                })
                .collect();
            ctrl.observe_round(8, 32, 1_100, 50, 9_000, true, 20, &sub);
        }

        // Verify lazy epoch blending matches direct uncached formula bit-for-bit
        // on stale returning slots (`8..256`) as well as freshly synced slots (`0..8`).
        for slot in [0usize, 7, 8, 63, 128, 255] {
            for d in 0..7usize {
                let expected = ctrl.compute_stale_slot_factors(slot, 1).unwrap()[d];
                assert_eq!(
                    ctrl.factor_for_slot(ctrl.slot_calibration(slot, 1), d)
                        .to_bits(),
                    expected.to_bits(),
                    "lazy epoch mismatch slot={slot} d={d}"
                );
            }
        }

        // Test every power-of-two tier boundary including -0.0, +0.0, NaN, >1, <0,
        // ties, duplicate/unsorted slots, stale slots, negative dt, and SA tail.
        for &n in &[
            2usize, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 512,
        ] {
            let confs: Vec<[f32; 15]> = (0..n)
                .map(|i| {
                    if i % 11 == 0 {
                        [
                            -0.0,
                            f32::NAN,
                            1.5,
                            -0.2,
                            0.0,
                            0.6,
                            0.4,
                            0.9,
                            0.8,
                            0.7,
                            0.6,
                            0.5,
                            0.4,
                            0.3,
                            0.2,
                        ]
                    } else if i % 7 == 0 {
                        [0.85; 15]
                    } else {
                        std::array::from_fn(|d| {
                            let r = (next_u64() % 1000) as f32 / 1000.0;
                            (r * (0.94f32).powi(d as i32)).clamp(0.0, 1.0)
                        })
                    }
                })
                .collect();
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: if i % 19 == 0 { i / 2 } else { i % 256 },
                    generation: 1,
                    ceiling: match i % 13 {
                        0 => 1,
                        1 => 4,
                        2 => 16,
                        _ => 8,
                    },
                    confidence: if i % 13 == 2 {
                        &confs[i][..]
                    } else {
                        &confs[i][..7]
                    },
                })
                .collect();
            let total_ceiling: usize = lanes.iter().map(|l| l.ceiling).sum();
            let graphs: Vec<NamedSpecGraph> = [
                n,
                n + n / 2,
                n * 2,
                n * 3,
                n * 5,
                (n * 8).min(total_ceiling.max(n)),
            ]
            .into_iter()
            .map(|p| make_graph(n, p, 5, 16))
            .collect();
            let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

            let cost_vectors: [[f64; 6]; 2] = [
                [10_000.0, 14_000.0, 19_000.0, 26_000.0, 38_000.0, 55_000.0],
                [15_000.0, 14_500.0, 19_000.0, 18_500.0, 35_000.0, 34_000.0],
            ];
            for cand_us in &cost_vectors {
                for &sa_start in &[usize::MAX, 5usize] {
                    for &lambda in &[0.000_01f64, 0.001, 0.02, 1.0] {
                        let ref_res = ctrl.walk_rungs_general(
                            &lanes,
                            &refs,
                            cand_us,
                            total_ceiling,
                            lambda,
                            sa_start,
                        );
                        let fast_res = walk_rungs_fast(
                            &ctrl,
                            &lanes,
                            &refs,
                            cand_us,
                            total_ceiling,
                            lambda,
                            sa_start,
                        )
                        .expect("inline tier must handle n <= 512, d <= 15");
                        assert_eq!(
                            fast_res.0, ref_res.0,
                            "walk_rungs_fast rung mismatch n={n} sa={sa_start} lambda={lambda}"
                        );
                        assert_eq!(
                            fast_res.1.to_bits(),
                            ref_res.1.to_bits(),
                            "walk_rungs_fast expected_real mismatch n={n} sa={sa_start} lambda={lambda}"
                        );

                        // Also cross-check 128-bit exact fallback directly.
                        let exact_res = match n {
                            2..=8 => walk_rungs_exact::<8, 16>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            9..=16 => walk_rungs_exact::<16, 32>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            17..=32 => walk_rungs_exact::<32, 64>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            33..=64 => walk_rungs_exact::<64, 128>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            65..=128 => walk_rungs_exact::<128, 256>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            129..=256 => walk_rungs_exact::<256, 512>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                            _ => walk_rungs_exact::<INLINE_LANES, 1024>(
                                &ctrl,
                                &lanes,
                                &refs,
                                cand_us,
                                total_ceiling,
                                lambda,
                                sa_start,
                            ),
                        }
                        .unwrap();
                        assert_eq!(exact_res.0, ref_res.0);
                        assert_eq!(exact_res.1.to_bits(), ref_res.1.to_bits());
                    }
                }
            }

            // Cross-check `causal_rung_matrix_fast` + `expected_emitted_fast` bit-for-bit.
            let packeds: Vec<usize> = refs.iter().map(|g| g.graph.packed).collect();
            for &sa_start in &[usize::MAX, 5usize] {
                let (got_e, got_m) =
                    causal_rung_matrix_fast(&ctrl, &lanes, &packeds, Some(0), sa_start).unwrap();
                let (ref_e, ref_m) =
                    ctrl.causal_rung_matrix_general(&lanes, &packeds, Some(0), sa_start);
                for u in 0..packeds.len() {
                    assert_eq!(got_e[u].to_bits(), ref_e[u].to_bits(), "n={n} u={u}");
                    for v in (u + 1)..packeds.len() {
                        let idx = pair_index(u, v);
                        assert_eq!(
                            got_m[idx].to_bits(),
                            ref_m[idx].to_bits(),
                            "n={n} u={u} v={v} sa={sa_start}"
                        );
                    }
                }
            }
            for &sa_start in &[usize::MAX, 5usize] {
                for &budget in &[n, n + n / 2, n * 3, total_ceiling + 10] {
                    let fast_e = expected_emitted_fast(&ctrl, &lanes, budget, sa_start).unwrap();
                    let mut ref_out = [0.0f64; 1];
                    ctrl.simulate_allocator_into_with_sa_tail(
                        &lanes,
                        &[budget],
                        budget,
                        &mut ref_out,
                        sa_start,
                    );
                    assert_eq!(
                        fast_e.to_bits(),
                        ref_out[0].to_bits(),
                        "expected_emitted_fast mismatch n={n} sa={sa_start} budget={budget}"
                    );
                }
            }
        }
    }

    #[test]
    fn stale_slot_factor_binding_covers_empty_inline_and_overflow_counts_bit_exact() {
        let cold_ctrl = SplitDepthController::new();
        let mut warm_ctrl = SplitDepthController::new();
        let confs: Vec<[f32; 7]> = (0..16)
            .map(|i| {
                std::array::from_fn(|d| {
                    (0.93 - 0.07 * d as f32 - 0.02 * (i % 5) as f32).clamp(0.1, 0.99)
                })
            })
            .collect();
        let init_outcomes: Vec<SplitLaneOutcome<'_>> = (0..16)
            .map(|s| SplitLaneOutcome {
                slot: s,
                generation: 1,
                offered: 7,
                accepted: (s % 7) + 1,
                confidence: &confs[s],
                survival: None,
            })
            .collect();
        warm_ctrl.observe_round(16, 64, 1_000, 50, 12_000, true, 48, &init_outcomes);
        // Advance `pop_epoch` on slot 0 only so slots `1..16` are stale.
        for round in 0..8usize {
            warm_ctrl.observe_round(
                1,
                8,
                800,
                40,
                5_000,
                true,
                4,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted: (round % 7) + 1,
                    confidence: &confs[0],
                    survival: None,
                }],
            );
        }

        // Exercise 0 stale (cold `slots_empty`), 1 stale, exact inline cap (8),
        // and overflow past `INLINE_STALE_SLOTS` (12 stale slots).
        let stale_cases: [(&SplitDepthController, usize); 4] = [
            (&cold_ctrl, 0),
            (&warm_ctrl, 1),
            (&warm_ctrl, INLINE_STALE_SLOTS),
            (&warm_ctrl, INLINE_STALE_SLOTS + 4),
        ];
        for (ctrl, stale_n) in stale_cases {
            let n = (stale_n + 2).max(4);
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: if i < stale_n { i + 1 } else { 0 },
                    generation: 1,
                    ceiling: 8,
                    confidence: &confs[i % confs.len()],
                })
                .collect();
            let total_ceiling: usize = lanes.iter().map(|l| l.ceiling).sum();
            let graphs: Vec<NamedSpecGraph> = [n, n * 2, n * 4, total_ceiling]
                .into_iter()
                .map(|p| make_graph(n, p, 5, 8))
                .collect();
            let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
            let packeds: Vec<usize> = refs.iter().map(|g| g.graph.packed).collect();
            let cand_us = [10_000.0, 14_000.0, 21_000.0, 32_000.0];

            for &sa_start in &[usize::MAX, 5usize] {
                let (got_e, got_m) =
                    causal_rung_matrix_fast(ctrl, &lanes, &packeds, Some(0), sa_start).unwrap();
                let (exact_e, exact_m) =
                    causal_rung_matrix_exact::<16, 32>(ctrl, &lanes, &packeds, Some(0), sa_start)
                        .unwrap();
                let (ref_e, ref_m) =
                    ctrl.causal_rung_matrix_general(&lanes, &packeds, Some(0), sa_start);
                for u in 0..packeds.len() {
                    assert_eq!(got_e[u].to_bits(), ref_e[u].to_bits());
                    assert_eq!(exact_e[u].to_bits(), ref_e[u].to_bits());
                    for v in (u + 1)..packeds.len() {
                        assert_eq!(
                            got_m[pair_index(u, v)].to_bits(),
                            ref_m[pair_index(u, v)].to_bits()
                        );
                        assert_eq!(
                            exact_m[pair_index(u, v)].to_bits(),
                            ref_m[pair_index(u, v)].to_bits()
                        );
                    }
                }
                for &lambda in &[0.000_2f64, 0.002, 0.02] {
                    let fast = walk_rungs_fast(
                        ctrl,
                        &lanes,
                        &refs,
                        &cand_us,
                        total_ceiling,
                        lambda,
                        sa_start,
                    )
                    .unwrap();
                    let exact = walk_rungs_exact::<16, 32>(
                        ctrl,
                        &lanes,
                        &refs,
                        &cand_us,
                        total_ceiling,
                        lambda,
                        sa_start,
                    )
                    .unwrap();
                    let general = ctrl.walk_rungs_general(
                        &lanes,
                        &refs,
                        &cand_us,
                        total_ceiling,
                        lambda,
                        sa_start,
                    );
                    assert_eq!(fast.0, general.0);
                    assert_eq!(fast.1.to_bits(), general.1.to_bits());
                    assert_eq!(exact.0, general.0);
                    assert_eq!(exact.1.to_bits(), general.1.to_bits());
                }
            }
        }
    }

    #[test]
    fn certified_u64_catches_sub_2_pow_41_near_ties_and_tiny_subnormals_bit_for_bit() {
        let mut ctrl = SplitDepthController::new();
        // Seed slightly different slot calibration factors so swapping two
        // near-tied lanes measurably changes `expected_at` and `delta_e`.
        let c_hi = [0.9f32; 7];
        let c_lo = [0.9f32; 7];
        for _ in 0..16 {
            ctrl.observe_round(
                2,
                16,
                1_000,
                50,
                8_000,
                true,
                8,
                &[
                    SplitLaneOutcome {
                        slot: 0,
                        generation: 1,
                        offered: 7,
                        accepted: 7,
                        confidence: &c_hi,
                        survival: None,
                    },
                    SplitLaneOutcome {
                        slot: 1,
                        generation: 1,
                        offered: 7,
                        accepted: 1,
                        confidence: &c_lo,
                        survival: None,
                    },
                ],
            );
        }

        // Construct a depth-1 near-tie differing only in the bottom 11 f64
        // mantissa bits without crossing a power-of-two exponent boundary:
        //   lane 0 (better slot=0): `c0 = 0.6 + eps`, `c1 = 0.6 - eps` (`eps = 1 ULP of 0.6f32`)
        //     => `c0 * c1 = 0.36 - eps^2` (64 ULPs below `0.36`, SAME top-51 bits!)
        //   lane 1 (worse slot=1):  `c0 = 0.6`, `c1 = 0.6`
        //     => `c0 * c1 = 0.36` (STRICTLY LARGER!)
        // At `d=1`, `key51(p0) == key51(p1)` on the top 51 bits, so the u64
        // tree pops lane 0 before lane 1 and MUST trigger `NearTie` (both
        // mid-stream AND when a rung boundary sits right between them!).
        let a = 0.6f32;
        let eps = f32::from_bits(a.to_bits() + 1) - a;
        let c0_lane0 = [a + eps, a - eps, 0.5, 0.5, 0.5, 0.5, 0.5];
        let c0_lane1 = [a, a, 0.5, 0.5, 0.5, 0.5, 0.5];
        let p0 = f64::from(c0_lane0[0]) * f64::from(c0_lane0[1]);
        let p1 = f64::from(c0_lane1[0]) * f64::from(c0_lane1[1]);
        assert!(p0 < p1);
        assert_eq!(
            (p0.to_bits() << 2) & BAND_MASK,
            (p1.to_bits() << 2) & BAND_MASK,
            "test precondition: p0 and p1 must collide on top-51 bits"
        );

        let lanes = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &c0_lane0,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 8,
                confidence: &c0_lane1,
            },
        ];
        // Boundary `P=5` sits strictly between the first depth-1 pop (lane 1)
        // and the second depth-1 pop (lane 0), testing boundary leaf detection.
        let packeds = [2usize, 3, 4, 5, 6, 8, 16];
        let cert = causal_rung_matrix_certified_u64::<8, 16, true, false>(
            &ctrl,
            &lanes,
            &packeds,
            Some(0),
            usize::MAX,
        );
        assert!(
            matches!(cert, CertResult::NearTie),
            "certified_u64 must detect sub-2^-41 near-tie inversion"
        );

        let (got_e, got_m) =
            causal_rung_matrix_fast(&ctrl, &lanes, &packeds, Some(0), usize::MAX).unwrap();
        let (ref_e, ref_m) = ctrl.causal_rung_matrix_general(&lanes, &packeds, Some(0), usize::MAX);
        for u in 0..packeds.len() {
            assert_eq!(got_e[u].to_bits(), ref_e[u].to_bits(), "near-tie u={u}");
            for v in (u + 1)..packeds.len() {
                let idx = pair_index(u, v);
                assert_eq!(
                    got_m[idx].to_bits(),
                    ref_m[idx].to_bits(),
                    "near-tie u={u} v={v}"
                );
            }
        }

        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| make_graph(2, p, 7, 8)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let cand_us = [1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2200.0, 3500.0];
        for &lambda in &[1e-5, 5e-4, 5e-3] {
            let got =
                walk_rungs_fast(&ctrl, &lanes, &refs, &cand_us, 16, lambda, usize::MAX).unwrap();
            let exp = ctrl.walk_rungs_general(&lanes, &refs, &cand_us, 16, lambda, usize::MAX);
            assert_eq!(got.0, exp.0);
            assert_eq!(got.1.to_bits(), exp.1.to_bits());
        }

        // Tiny subnormals (`prob < 2^-1063`, where `key51` clamps `hi = 0x2000`):
        let tiny_a = [f32::MIN_POSITIVE; 7];
        let tiny_b = [f32::from_bits(1); 7];
        let sub_lanes = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &tiny_b,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 8,
                confidence: &tiny_a,
            },
        ];
        let (sub_e, sub_m) =
            causal_rung_matrix_fast(&ctrl, &sub_lanes, &packeds, Some(0), usize::MAX).unwrap();
        let (sub_ref_e, sub_ref_m) =
            ctrl.causal_rung_matrix_general(&sub_lanes, &packeds, Some(0), usize::MAX);
        for u in 0..packeds.len() {
            assert_eq!(sub_e[u].to_bits(), sub_ref_e[u].to_bits());
            for v in (u + 1)..packeds.len() {
                assert_eq!(
                    sub_m[pair_index(u, v)].to_bits(),
                    sub_ref_m[pair_index(u, v)].to_bits()
                );
            }
        }
    }
}
