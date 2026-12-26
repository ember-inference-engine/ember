//! Multi-budget uniform (`K = 1/2/4/8/16`) and elastic per-layer waterfill
//! (`K_l ∈ [0, 16]`, `K_avg = 1/2/4/8`) hindsight oracle deflection curves for
//! shadow-expert EPLB (`david/ember#2516`, `c141324`, `c141804`).
//!
//! Computed strictly off the GPU hot path (on quiescent `/health` snapshots and
//! `/metrics` drains) directly from cumulative per-`(layer, rank)` routing
//! histograms (`L × W × E` counters). Because every rank's top-`K` remote
//! expert counts are non-increasing, each layer's marginal deflection gain
//! `delta(l, k) = sum_{r=0..W} top_{l,r}[k]` is discrete-concave in `k`, so
//! global greedy waterfill over `(l, k) ∈ [0..L) × [0..16)` achieves the exact
//! integer global optimum for every average VRAM budget `K_avg * L`.

use std::cmp::Reverse;

use ember_core::EpExpertLayout;
use serde_json::Value;

/// Uniform per-layer shadow slot counts (`K`) evaluated in the hindsight oracle curve.
pub(crate) const SHADOW_ORACLE_UNIFORM_KS: [usize; 5] = [1, 2, 4, 8, 16];

/// Average per-layer budgets (`K_avg`) evaluated for elastic per-layer waterfill
/// (`K_l ∈ [0, SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER]`, `sum_l K_l <= K_avg * L`).
pub(crate) const SHADOW_ORACLE_ELASTIC_K_AVGS: [usize; 4] = [1, 2, 4, 8];

/// Hard per-layer shadow slot ceiling (`K_l <= 16`) for elastic waterfill curves.
pub(crate) const SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER: usize = 16;

/// Compact inline `Copy` hindsight oracle deflection curve (`0..=10_000` bps)
/// across uniform `K ∈ {1, 2, 4, 8, 16}` and elastic per-layer waterfill
/// `K_avg ∈ {1, 2, 4, 8}` (`K_l ∈ [0, 16]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShadowOracleCurve {
    /// Uniform top-`K` remote deflection bps for `K = [1, 2, 4, 8, 16]`.
    pub(crate) uniform_bps: [u32; SHADOW_ORACLE_UNIFORM_KS.len()],
    /// Elastic per-layer waterfill (`K_l ∈ [0, 16]`) remote deflection bps for
    /// `K_avg = [1, 2, 4, 8]`.
    pub(crate) elastic_bps: [u32; SHADOW_ORACLE_ELASTIC_K_AVGS.len()],
}

impl ShadowOracleCurve {
    /// Format `/health` JSON for `shadow_eplb.routing.oracle_curve`, optionally
    /// attaching the optimal per-layer `K_l` allocation at the package's active
    /// `shadow_slots_per_rank`.
    #[must_use]
    pub(crate) fn to_json(self, elastic_active_k_layer_alloc: &[u8]) -> Value {
        serde_json::json!({
            "uniform_bps": {
                "k1": self.uniform_bps[0],
                "k2": self.uniform_bps[1],
                "k4": self.uniform_bps[2],
                "k8": self.uniform_bps[3],
                "k16": self.uniform_bps[4],
            },
            "elastic_max_k_per_layer": SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER,
            "elastic_bps": {
                "k1": self.elastic_bps[0],
                "k2": self.elastic_bps[1],
                "k4": self.elastic_bps[2],
                "k8": self.elastic_bps[3],
            },
            "elastic_active_k_layer_alloc": elastic_active_k_layer_alloc,
        })
    }
}

/// Complete hindsight oracle evaluation from one pass over cumulative
/// `(layer, rank)` routing histograms.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ShadowOracleReport {
    /// Exact hindsight oracle top-`K` remote deflection bps for the package's
    /// active `shadow_slots_per_rank` (`K = active_k`).
    pub(crate) active_topk_bps: u32,
    /// Multi-budget uniform + elastic waterfill deflection curves.
    pub(crate) curve: ShadowOracleCurve,
    /// Exact optimal per-layer slot allocation `K_l ∈ [0, 16]` for total budget
    /// `sum(min(K_l, 16))` (empty without remote traffic or active slots;
    /// zero-gain slots are omitted so `sum <= budget`).
    pub(crate) elastic_active_k_layer_alloc: Vec<u8>,
}

/// Memoizes the last computed [`ShadowOracleReport`] for one cumulative
/// routing-histogram table so repeated `/health` and `/metrics` snapshots
/// between histogram updates do not re-sort every `(layer, rank)` bank.
///
/// Callers must call [`Self::invalidate`] whenever any input histogram (or the
/// per-layer slot schedule) changes; otherwise the cached report is returned
/// unchanged.
#[derive(Debug, Clone, Default)]
pub(crate) struct ShadowOracleCache {
    cached: Option<ShadowOracleReport>,
    #[cfg(test)]
    compute_count: usize,
}

impl ShadowOracleCache {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn compute_count(&self) -> usize {
        self.compute_count
    }

    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.cached = None;
    }

    /// Return the cached report, computing it exactly once after construction
    /// or the most recent [`Self::invalidate`].
    pub(crate) fn get_or_compute<'a>(
        &mut self,
        banks: impl IntoIterator<Item = (usize, usize, &'a [u64])>,
        num_layers: usize,
        world_size: usize,
        local_experts: usize,
        slots_for_layer: impl Fn(usize) -> usize,
        layout: EpExpertLayout,
    ) -> &ShadowOracleReport {
        if self.cached.is_none() {
            #[cfg(test)]
            {
                self.compute_count += 1;
            }
            self.cached = Some(compute_shadow_oracle_report(
                banks,
                num_layers,
                world_size,
                local_experts,
                slots_for_layer,
                layout,
            ));
        }
        self.cached
            .as_ref()
            .expect("oracle report just materialized")
    }
}

#[inline]
fn scaled_bps_u128(hits: u128, total_remote: u128) -> u32 {
    if total_remote == 0 {
        0
    } else {
        u32::try_from((hits.saturating_mul(10_000) / total_remote).min(10_000)).unwrap_or(10_000)
    }
}

/// Compute exact hindsight oracle deflection for the package's active `K`,
/// uniform `K ∈ {1, 2, 4, 8, 16}`, and elastic per-layer waterfill
/// `K_l ∈ [0, 16]` (`K_avg ∈ {1, 2, 4, 8}`) in one pass over cumulative
/// `(layer, rank, counts)` histograms.
///
/// Works identically for both `AdaptiveReady` (`ShadowEplbController`) and
/// `StaticOnly` (`FallbackOracleTracker`) routing histograms.
#[must_use]
pub(crate) fn compute_shadow_oracle_report<'a>(
    banks: impl IntoIterator<Item = (usize, usize, &'a [u64])>,
    num_layers: usize,
    world_size: usize,
    local_experts: usize,
    slots_for_layer: impl Fn(usize) -> usize,
    layout: EpExpertLayout,
) -> ShadowOracleReport {
    if num_layers == 0 || world_size <= 1 || local_experts == 0 {
        return ShadowOracleReport::default();
    }
    let Some(total_experts) = world_size.checked_mul(local_experts) else {
        return ShadowOracleReport::default();
    };
    let max_remote = total_experts.saturating_sub(local_experts);
    if max_remote == 0 {
        return ShadowOracleReport::default();
    }

    let elastic_cap = SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER.min(max_remote);
    let max_uniform_k = *SHADOW_ORACLE_UNIFORM_KS.last().unwrap_or(&16);
    let active_budget = (0..num_layers).fold(0usize, |sum, layer| {
        sum.saturating_add(slots_for_layer(layer).min(elastic_cap))
    });

    let mut scratch: Vec<u64> = Vec::with_capacity(max_remote);
    let mut layer_marginal: Vec<[u128; SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER]> =
        vec![[0u128; SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER]; num_layers];
    let mut total_remote: u128 = 0;
    let mut active_hits: u128 = 0;
    let mut uniform_hits = [0u128; SHADOW_ORACLE_UNIFORM_KS.len()];

    for (layer, rank, counts) in banks {
        if layer >= num_layers || rank >= world_size || counts.len() < total_experts {
            continue;
        }
        scratch.clear();
        match layout {
            EpExpertLayout::Interleaved => {
                for (ge, &c) in counts[..total_experts].iter().enumerate() {
                    if ge % world_size == rank {
                        continue;
                    }
                    total_remote = total_remote.saturating_add(u128::from(c));
                    if c > 0 {
                        scratch.push(c);
                    }
                }
            }
            EpExpertLayout::Contiguous => {
                let lo = rank * local_experts;
                let hi = lo + local_experts;
                for &c in counts[..lo].iter().chain(&counts[hi..total_experts]) {
                    total_remote = total_remote.saturating_add(u128::from(c));
                    if c > 0 {
                        scratch.push(c);
                    }
                }
            }
        }
        if scratch.is_empty() {
            continue;
        }
        let active_k = slots_for_layer(layer);
        let track_cap = max_uniform_k.max(elastic_cap).max(active_k).min(max_remote);
        let top_len = scratch.len().min(track_cap);
        if scratch.len() > top_len {
            scratch.select_nth_unstable_by(top_len - 1, |a, b| b.cmp(a));
            scratch.truncate(top_len);
        }
        scratch.sort_unstable_by(|a, b| b.cmp(a));

        // Exact active-K hits.
        let active_take = active_k.min(top_len);
        for &v in &scratch[..active_take] {
            active_hits = active_hits.saturating_add(u128::from(v));
        }

        // Exact uniform-K hits for K = [1, 2, 4, 8, 16] via running prefix sum.
        let mut prefix: u128 = 0;
        let mut ui = 0usize;
        for (j, &v) in scratch.iter().enumerate() {
            prefix = prefix.saturating_add(u128::from(v));
            let count = j + 1;
            while ui < SHADOW_ORACLE_UNIFORM_KS.len() && SHADOW_ORACLE_UNIFORM_KS[ui] == count {
                uniform_hits[ui] = uniform_hits[ui].saturating_add(prefix);
                ui += 1;
            }
        }
        while ui < SHADOW_ORACLE_UNIFORM_KS.len() {
            uniform_hits[ui] = uniform_hits[ui].saturating_add(prefix);
            ui += 1;
        }

        // Accumulate per-layer marginal gain for elastic waterfill:
        // delta(l, j) = sum_r top_{l,r}[j].
        let lm = &mut layer_marginal[layer];
        let elastic_take = elastic_cap.min(top_len);
        for (j, &v) in scratch[..elastic_take].iter().enumerate() {
            lm[j] = lm[j].saturating_add(u128::from(v));
        }
    }

    if total_remote == 0 {
        return ShadowOracleReport::default();
    }

    let active_topk_bps = scaled_bps_u128(active_hits, total_remote);
    let mut uniform_bps = [0u32; SHADOW_ORACLE_UNIFORM_KS.len()];
    for (dst, &hits) in uniform_bps.iter_mut().zip(uniform_hits.iter()) {
        *dst = scaled_bps_u128(hits, total_remote);
    }

    // Global greedy waterfill across all `(layer, k)` slots `0..elastic_cap`.
    // Because `layer_marginal[l][0] >= layer_marginal[l][1] >= ...` is
    // monotonically non-increasing for every layer `l`, sorting descending by
    // `(gain, Reverse(layer), Reverse(k))` produces the exact integer global
    // optimum for every total slot budget `B <= num_layers * elastic_cap` and
    // always selects a contiguous prefix `0..K_l` on every layer.
    let total_items = num_layers.saturating_mul(elastic_cap);
    let mut items: Vec<(u128, usize, usize)> = Vec::with_capacity(total_items);
    for (layer, lm) in layer_marginal.iter().enumerate() {
        for (k, &gain) in lm[..elastic_cap].iter().enumerate() {
            items.push((gain, layer, k));
        }
    }
    items.sort_unstable_by_key(|&(gain, layer, k)| (Reverse(gain), layer, k));

    let mut elastic_bps = [0u32; SHADOW_ORACLE_ELASTIC_K_AVGS.len()];
    let mut running: u128 = 0;
    let mut ei = 0usize;
    let mut budgets = [0usize; SHADOW_ORACLE_ELASTIC_K_AVGS.len()];
    for (dst, &k_avg) in budgets.iter_mut().zip(SHADOW_ORACLE_ELASTIC_K_AVGS.iter()) {
        *dst = k_avg.saturating_mul(num_layers).min(items.len());
    }
    while ei < budgets.len() && budgets[ei] == 0 {
        elastic_bps[ei] = 0;
        ei += 1;
    }
    for (idx, &(gain, _, _)) in items.iter().enumerate() {
        running = running.saturating_add(gain);
        let picked = idx + 1;
        while ei < budgets.len() && budgets[ei] == picked {
            elastic_bps[ei] = scaled_bps_u128(running, total_remote);
            ei += 1;
        }
    }
    while ei < budgets.len() {
        elastic_bps[ei] = scaled_bps_u128(running, total_remote);
        ei += 1;
    }

    let elastic_active_k_layer_alloc = if active_budget > 0 {
        let active_budget = active_budget.min(items.len());
        let mut alloc = vec![0u8; num_layers];
        for &(gain, layer, _) in &items[..active_budget] {
            if gain > 0 {
                alloc[layer] = alloc[layer].saturating_add(1);
            }
        }
        alloc
    } else {
        Vec::new()
    };

    ShadowOracleReport {
        active_topk_bps,
        curve: ShadowOracleCurve {
            uniform_bps,
            elastic_bps,
        },
        elastic_active_k_layer_alloc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::shadow_eplb::compute_oracle_topk_remote_deflected_bps;

    #[test]
    fn uniform_curve_matches_existing_oracle_exactly_for_both_layouts() {
        let num_layers = 4;
        let world_size = 4;
        let local_experts = 16;
        let total = world_size * local_experts;

        let mut banks = Vec::new();
        for layer in 0..num_layers {
            for rank in 0..world_size {
                let mut counts = vec![0u64; total];
                for (ge, slot) in counts.iter_mut().enumerate() {
                    // Skewed deterministic weights across all experts.
                    let key = (layer * 31 + rank * 17 + ge * 13) % 61;
                    *slot = if key < 6 {
                        500 - (key as u64) * 60
                    } else {
                        ((key as u64) % 7) + 1
                    };
                }
                banks.push((layer, rank, counts));
            }
        }

        for layout in [EpExpertLayout::Interleaved, EpExpertLayout::Contiguous] {
            for &k in &SHADOW_ORACLE_UNIFORM_KS {
                let expected = compute_oracle_topk_remote_deflected_bps(
                    banks.iter().map(|(_, r, c)| (*r, c.as_slice())),
                    world_size,
                    local_experts,
                    k,
                    layout,
                );
                let report = compute_shadow_oracle_report(
                    banks.iter().map(|(l, r, c)| (*l, *r, c.as_slice())),
                    num_layers,
                    world_size,
                    local_experts,
                    |_| k,
                    layout,
                );
                assert_eq!(
                    report.active_topk_bps, expected,
                    "active_topk_bps mismatch at layout={layout:?} k={k}"
                );
                let idx = SHADOW_ORACLE_UNIFORM_KS
                    .iter()
                    .position(|&x| x == k)
                    .unwrap();
                assert_eq!(
                    report.curve.uniform_bps[idx], expected,
                    "uniform_bps[{idx}] mismatch at layout={layout:?} k={k}"
                );
            }
        }
    }

    #[test]
    fn elastic_waterfill_dominates_uniform_and_matches_exact_dp_optimum() {
        // 4 layers x 4 ranks x 64 experts: layers 0..1 are heavily skewed across
        // 4 hot remote experts, while layers 2..3 are completely flat across all
        // 48 remote experts.
        let num_layers = 4;
        let world_size = 4;
        let local_experts = 16;
        let total = world_size * local_experts;

        let mut banks = Vec::new();
        for layer in 0..num_layers {
            for rank in 0..world_size {
                let mut counts = vec![10u64; total];
                if layer < 2 {
                    let mut placed = 0usize;
                    let mut ge = 0usize;
                    while placed < 4 && ge < total {
                        if ge % world_size != rank {
                            counts[ge] = 1_000 - (placed as u64) * 50;
                            placed += 1;
                        }
                        ge += 1;
                    }
                }
                banks.push((layer, rank, counts));
            }
        }

        let report = compute_shadow_oracle_report(
            banks.iter().map(|(l, r, c)| (*l, *r, c.as_slice())),
            num_layers,
            world_size,
            local_experts,
            |_| 2,
            EpExpertLayout::Interleaved,
        );

        // Monotonicity of uniform and elastic curves.
        for w in report.curve.uniform_bps.windows(2) {
            assert!(
                w[0] <= w[1],
                "uniform curve not monotone: {:?}",
                report.curve.uniform_bps
            );
        }
        for w in report.curve.elastic_bps.windows(2) {
            assert!(
                w[0] <= w[1],
                "elastic curve not monotone: {:?}",
                report.curve.elastic_bps
            );
        }
        // Elastic dominates uniform at every shared budget K_avg = 1, 2, 4, 8.
        for i in 0..SHADOW_ORACLE_ELASTIC_K_AVGS.len() {
            assert!(
                report.curve.elastic_bps[i] >= report.curve.uniform_bps[i],
                "elastic[{}] ({}) < uniform[{}] ({})",
                i,
                report.curve.elastic_bps[i],
                i,
                report.curve.uniform_bps[i]
            );
        }
        assert!(
            report.curve.elastic_bps[3] <= report.curve.uniform_bps[4],
            "elastic K_avg=8 cannot exceed uniform K=16"
        );

        // At K_avg=2 (total budget 8 slots across 4 layers), waterfill must give
        // 4 slots to each skewed layer (0, 1) and 0 slots to flat layers (2, 3),
        // strictly beating uniform K=2 (2 slots/layer).
        assert_eq!(report.elastic_active_k_layer_alloc, vec![4, 4, 0, 0]);
        assert!(
            report.curve.elastic_bps[1] > report.curve.uniform_bps[1] + 2_000,
            "expected >20pp elastic gain over uniform K=2, got elastic={} vs uniform={}",
            report.curve.elastic_bps[1],
            report.curve.uniform_bps[1]
        );
        // Even half-VRAM elastic K_avg=1 (budget 4: [2, 2, 0, 0]) matches almost
        // all of uniform K=2 (8 slots)!
        assert!(
            report.curve.elastic_bps[0] + 150 >= report.curve.uniform_bps[1],
            "expected elastic K_avg=1 ({}) close to uniform K=2 ({})",
            report.curve.elastic_bps[0],
            report.curve.uniform_bps[1]
        );

        // Brute-force DP oracle verification for exact global optimality across
        // every K_avg in [1, 2, 4, 8].
        let mut layer_prefix =
            vec![vec![0u128; SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER + 1]; num_layers];
        let mut total_remote = 0u128;
        for (layer, rank, counts) in &banks {
            let mut rem: Vec<u64> = counts
                .iter()
                .enumerate()
                .filter(|(ge, _)| ge % world_size != *rank)
                .map(|(_, &c)| c)
                .collect();
            total_remote += rem.iter().map(|&c| u128::from(c)).sum::<u128>();
            rem.sort_unstable_by(|a, b| b.cmp(a));
            let mut acc = 0u128;
            for k in 1..=SHADOW_ORACLE_ELASTIC_MAX_K_PER_LAYER {
                if k <= rem.len() {
                    acc += u128::from(rem[k - 1]);
                }
                layer_prefix[*layer][k] += acc;
            }
        }
        let max_b = 8 * num_layers;
        let mut dp = vec![0u128; max_b + 1];
        for lp in &layer_prefix {
            let mut next = vec![0u128; max_b + 1];
            for (b, &cur) in dp.iter().enumerate() {
                for (k, &val) in lp.iter().enumerate() {
                    if b + k <= max_b {
                        next[b + k] = next[b + k].max(cur + val);
                    }
                }
            }
            dp = next;
        }
        for (i, &k_avg) in SHADOW_ORACLE_ELASTIC_K_AVGS.iter().enumerate() {
            let dp_bps = scaled_bps_u128(dp[k_avg * num_layers], total_remote);
            assert_eq!(
                report.curve.elastic_bps[i], dp_bps,
                "waterfill diverged from exact DP at K_avg={k_avg}"
            );
        }
    }

    #[test]
    fn signed_banks_use_their_own_k_and_waterfill_only_their_sum() {
        let counts = [0, 40, 0, 30, 0, 20, 0, 10];
        let report = compute_shadow_oracle_report(
            [(0, 0, &counts[..]), (1, 0, &counts[..])],
            2,
            2,
            4,
            |layer| [1, 3][layer],
            EpExpertLayout::Interleaved,
        );
        assert_eq!(report.active_topk_bps, 6500);
        assert_eq!(report.curve.uniform_bps[1], 7000);
        assert_eq!(report.elastic_active_k_layer_alloc, vec![2, 2]);
    }

    #[test]
    fn handles_empty_small_remote_space_and_large_counts_without_overflow() {
        // Zero traffic returns all zeros and empty layer allocation.
        let empty = compute_shadow_oracle_report(
            std::iter::empty::<(usize, usize, &[u64])>(),
            40,
            4,
            96,
            |_| 2,
            EpExpertLayout::Interleaved,
        );
        assert_eq!(empty, ShadowOracleReport::default());

        // Small remote expert space (W=2, L=4 -> only 4 remote experts < 16):
        // K=4, K=8, K=16 all saturate cleanly at 10,000 bps (100%).
        let c0 = vec![0u64, 100, 0, 50, 0, 30, 0, 20];
        let c1 = vec![80u64, 0, 60, 0, 40, 0, 20, 0];
        let small = compute_shadow_oracle_report(
            [(0, 0, c0.as_slice()), (0, 1, c1.as_slice())],
            1,
            2,
            4,
            |_| 2,
            EpExpertLayout::Interleaved,
        );
        assert_eq!(small.active_topk_bps, 7250); // (150 + 140) / 400 = 72.50%
        assert_eq!(
            small.curve.uniform_bps,
            [4500, 7250, 10_000, 10_000, 10_000]
        );
        assert_eq!(small.curve.elastic_bps, [4500, 7250, 10_000, 10_000]);
        assert_eq!(small.elastic_active_k_layer_alloc, vec![2]);

        // Huge u64::MAX counts never overflow u128 scaling.
        let huge = vec![u64::MAX; 8];
        let rep = compute_shadow_oracle_report(
            [(0, 0, huge.as_slice()), (0, 1, huge.as_slice())],
            1,
            2,
            4,
            |_| 1,
            EpExpertLayout::Contiguous,
        );
        assert_eq!(rep.active_topk_bps, 2500);
        assert_eq!(rep.curve.uniform_bps[0], 2500);
        assert_eq!(rep.curve.uniform_bps[2], 10_000);
    }

    #[test]
    fn cache_reuses_report_until_invalidated_then_matches_direct_computation() {
        let mut counts = vec![0u64; 8];
        counts[1] = 80;
        counts[3] = 120;
        let mut cache = ShadowOracleCache::default();
        let first = cache
            .get_or_compute(
                [(0, 0, counts.as_slice())],
                1,
                2,
                4,
                |_| 1,
                EpExpertLayout::Interleaved,
            )
            .clone();
        let direct = compute_shadow_oracle_report(
            [(0, 0, counts.as_slice())],
            1,
            2,
            4,
            |_| 1,
            EpExpertLayout::Interleaved,
        );
        assert_eq!(first, direct);

        // A histogram mutation without invalidation still serves the memoized
        // report, which is exactly why every observer must invalidate.
        counts[5] = 10_000;
        let cached = cache
            .get_or_compute(
                [(0, 0, counts.as_slice())],
                1,
                2,
                4,
                |_| 1,
                EpExpertLayout::Interleaved,
            )
            .clone();
        assert_eq!(cached, first);

        cache.invalidate();
        let refreshed = cache
            .get_or_compute(
                [(0, 0, counts.as_slice())],
                1,
                2,
                4,
                |_| 1,
                EpExpertLayout::Interleaved,
            )
            .clone();
        assert_ne!(refreshed, first);
        let direct_refreshed = compute_shadow_oracle_report(
            [(0, 0, counts.as_slice())],
            1,
            2,
            4,
            |_| 1,
            EpExpertLayout::Interleaved,
        );
        assert_eq!(refreshed, direct_refreshed);
    }

    #[test]
    fn json_format_exposes_expected_uniform_and_elastic_keys() {
        let curve = ShadowOracleCurve {
            uniform_bps: [500, 1000, 1900, 3200, 5100],
            elastic_bps: [700, 1300, 2300, 3700],
        };
        let json = curve.to_json(&[4, 2, 0, 2]);
        assert_eq!(json["uniform_bps"]["k1"], 500);
        assert_eq!(json["uniform_bps"]["k2"], 1000);
        assert_eq!(json["uniform_bps"]["k4"], 1900);
        assert_eq!(json["uniform_bps"]["k8"], 3200);
        assert_eq!(json["uniform_bps"]["k16"], 5100);
        assert_eq!(json["elastic_max_k_per_layer"], 16);
        assert_eq!(json["elastic_bps"]["k1"], 700);
        assert_eq!(json["elastic_bps"]["k2"], 1300);
        assert_eq!(json["elastic_bps"]["k4"], 2300);
        assert_eq!(json["elastic_bps"]["k8"], 3700);
        assert_eq!(
            json["elastic_active_k_layer_alloc"],
            serde_json::json!([4, 2, 0, 2])
        );
    }
}
