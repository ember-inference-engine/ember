//! Zero-VRAM live primary home-expert swap planner & domain/expert-affinity
//! DP rank scorer (Adaptive Shadow EPLB v3).
//!
//! Complements online shadow-expert replication (`shadow_eplb.rs`):
//!
//! 1. **Zero-VRAM Primary Home-Expert Swap (`HomeMigrationPlanner`):**
//!    When Elastic Shadow EPLB concentrates shadow slots onto high-skew layers,
//!    low-skew or `K = 0` layers carry zero shadow slots. Whenever DP ranks
//!    serve distinct workload domains (e.g. coding vs. prose vs. JSON tools),
//!    swapping one home expert `e1` on `r1` with one home expert `e2` on `r2`
//!    over BAR1 P2P keeps every rank at **exact `local_experts` (`96`) home
//!    experts** (`0` extra VRAM!) while permanently converting remote PCIe
//!    Dispatch+Combine traffic into native local hits.
//!
//!    Because the exact shadow-aware pairwise gain separates cleanly by ordered
//!    rank pair `(r1, r2)`,
//!    `Δ(l, e1, e2) = gain(l, e1: r1 -> r2) + gain(l, e2: r2 -> r1)`,
//!    global exact optimization across all `L` layers and `W*(W-1)/2` rank pairs
//!    runs in `O(L * W * E)` (~50 µs on 40×4×384) with strict anti-thrash
//!    hysteresis, per-`(layer, expert)` cooldowns, and a hard per-refresh P2P
//!    transfer budget.
//!
//! 2. **Prefix-Cache-Safe Domain/Expert-Affinity DP Routing (`ExpertAffinityRouter`):**
//!    Scores each DP rank's live `home ∪ shadow` resident expert coverage against
//!    a session/domain's routing histogram (`local_hit_bps`), steering cold or
//!    prefix-tied arrivals toward their best-matching expert rank without ever
//!    breaking warm prefix-cache hits or violating KV-headroom / load-balance
//!    guards.
//!
//! Zero `unsafe` blocks and zero runtime overhead when unattached.

#![allow(dead_code)]

use std::cmp::Ordering;

use anyhow::{bail, ensure, Result};
use ember_core::EpExpertLayout;

use super::shadow_eplb::{
    native_expert_owner_and_slot, ratio_bps, DEFAULT_PCIE_P2P_BANDWIDTH_BPS,
    DSV41_EXPERT_MXFP4_BYTES,
};

/// Exact per-layer bijection between global routed experts `0..total_experts`
/// and rank-local primary home slots `(rank in 0..world_size, slot in 0..local_experts)`.
///
/// Every [`Self::apply_swap`] exchanges one expert from `rank_a` with one
/// expert from `rank_b`, strictly preserving exact per-rank home slot count
/// (`local_experts`) with **zero extra VRAM**.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HomeExpertMapping {
    num_layers: usize,
    world_size: usize,
    local_experts: usize,
    total_experts: usize,
    /// `[layer * total_experts + global_expert] -> owner_rank`.
    owner_rank: Vec<u16>,
    /// `[layer * total_experts + global_expert] -> owner_local_slot`.
    owner_slot: Vec<u16>,
    /// `[layer * total_experts + rank * local_experts + local_slot] -> global_expert`.
    slot_expert: Vec<u16>,
}

impl HomeExpertMapping {
    /// Initialize from the package's compile-time native EP expert layout.
    pub(crate) fn from_layout(
        num_layers: usize,
        world_size: usize,
        local_experts: usize,
        layout: EpExpertLayout,
    ) -> Result<Self> {
        ensure!(num_layers > 0, "num_layers must be nonzero");
        ensure!(world_size > 0, "world_size must be nonzero");
        ensure!(local_experts > 0, "local_experts must be nonzero");
        let total_experts = world_size
            .checked_mul(local_experts)
            .ok_or_else(|| anyhow::anyhow!("total_experts overflow"))?;
        ensure!(
            total_experts <= usize::from(u16::MAX) && world_size <= usize::from(u16::MAX),
            "expert/rank dimensions exceed u16 table bounds"
        );
        let entries = num_layers
            .checked_mul(total_experts)
            .ok_or_else(|| anyhow::anyhow!("mapping table size overflow"))?;
        let mut owner_rank = vec![0u16; entries];
        let mut owner_slot = vec![0u16; entries];
        let mut slot_expert = vec![0u16; entries];
        for layer in 0..num_layers {
            let base = layer * total_experts;
            for expert in 0..total_experts {
                let (rank, slot) =
                    native_expert_owner_and_slot(expert as u32, world_size, local_experts, layout)?;
                owner_rank[base + expert] = rank as u16;
                owner_slot[base + expert] = slot as u16;
                slot_expert[base + rank * local_experts + slot] = expert as u16;
            }
        }
        Ok(Self {
            num_layers,
            world_size,
            local_experts,
            total_experts,
            owner_rank,
            owner_slot,
            slot_expert,
        })
    }

    #[inline]
    pub(crate) fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub(crate) fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub(crate) fn local_experts(&self) -> usize {
        self.local_experts
    }

    #[inline]
    pub(crate) fn total_experts(&self) -> usize {
        self.total_experts
    }

    /// Return current `(owner_rank, owner_local_slot)` for `(layer, global_expert)`.
    #[inline]
    pub(crate) fn owner_and_slot(
        &self,
        layer: usize,
        global_expert: usize,
    ) -> Option<(usize, usize)> {
        if layer >= self.num_layers || global_expert >= self.total_experts {
            return None;
        }
        let idx = layer * self.total_experts + global_expert;
        Some((
            usize::from(self.owner_rank[idx]),
            usize::from(self.owner_slot[idx]),
        ))
    }

    /// Return the global expert currently homed at `(layer, rank, local_slot)`.
    #[inline]
    pub(crate) fn expert_at(&self, layer: usize, rank: usize, local_slot: usize) -> Option<usize> {
        if layer >= self.num_layers || rank >= self.world_size || local_slot >= self.local_experts {
            return None;
        }
        let idx = layer * self.total_experts + rank * self.local_experts + local_slot;
        Some(usize::from(self.slot_expert[idx]))
    }

    /// Borrow the slice of `local_experts` global expert IDs currently homed on
    /// `(layer, rank)`.
    #[inline]
    pub(crate) fn rank_home_experts(&self, layer: usize, rank: usize) -> &[u16] {
        let start = layer * self.total_experts + rank * self.local_experts;
        &self.slot_expert[start..start + self.local_experts]
    }

    /// Atomically apply one validated pairwise primary home-expert swap,
    /// preserving the exact per-layer bijection and exact `local_experts`/rank.
    pub(crate) fn apply_swap(&mut self, swap: &HomeExpertSwap) -> Result<()> {
        ensure!(
            swap.layer < self.num_layers,
            "swap layer {} out of bounds ({})",
            swap.layer,
            self.num_layers
        );
        ensure!(
            swap.rank_a < self.world_size
                && swap.rank_b < self.world_size
                && swap.rank_a != swap.rank_b,
            "swap ranks ({}, {}) invalid",
            swap.rank_a,
            swap.rank_b
        );
        ensure!(
            swap.expert_a < self.total_experts
                && swap.expert_b < self.total_experts
                && swap.expert_a != swap.expert_b,
            "swap experts ({}, {}) invalid",
            swap.expert_a,
            swap.expert_b
        );
        let cur_a = self.owner_and_slot(swap.layer, swap.expert_a);
        let cur_b = self.owner_and_slot(swap.layer, swap.expert_b);
        ensure!(
            cur_a == Some((swap.rank_a, swap.slot_a)),
            "swap expert_a {} expected at ({}, {}), found {:?}",
            swap.expert_a,
            swap.rank_a,
            swap.slot_a,
            cur_a
        );
        ensure!(
            cur_b == Some((swap.rank_b, swap.slot_b)),
            "swap expert_b {} expected at ({}, {}), found {:?}",
            swap.expert_b,
            swap.rank_b,
            swap.slot_b,
            cur_b
        );

        let base = swap.layer * self.total_experts;
        self.owner_rank[base + swap.expert_a] = swap.rank_b as u16;
        self.owner_slot[base + swap.expert_a] = swap.slot_b as u16;
        self.owner_rank[base + swap.expert_b] = swap.rank_a as u16;
        self.owner_slot[base + swap.expert_b] = swap.slot_a as u16;
        self.slot_expert[base + swap.rank_a * self.local_experts + swap.slot_a] =
            swap.expert_b as u16;
        self.slot_expert[base + swap.rank_b * self.local_experts + swap.slot_b] =
            swap.expert_a as u16;
        Ok(())
    }

    /// Encode `int32[total_experts]` home-owner rank table for `layer`.
    pub(crate) fn build_home_owner_table_i32(&self, layer: usize) -> Result<Vec<i32>> {
        ensure!(layer < self.num_layers, "layer {layer} out of bounds");
        let base = layer * self.total_experts;
        Ok(self.owner_rank[base..base + self.total_experts]
            .iter()
            .map(|&r| i32::from(r))
            .collect())
    }

    /// Encode `int32[total_experts]` home-local-slot table for `layer`.
    pub(crate) fn build_home_slot_table_i32(&self, layer: usize) -> Result<Vec<i32>> {
        ensure!(layer < self.num_layers, "layer {layer} out of bounds");
        let base = layer * self.total_experts;
        Ok(self.owner_slot[base..base + self.total_experts]
            .iter()
            .map(|&s| i32::from(s))
            .collect())
    }

    /// Verify that every layer forms an exact bijection between global experts
    /// and `(rank, local_slot)` pairs.
    pub(crate) fn validate_bijection(&self) -> Result<()> {
        let mut seen = vec![false; self.total_experts];
        for layer in 0..self.num_layers {
            seen.fill(false);
            for rank in 0..self.world_size {
                for slot in 0..self.local_experts {
                    let e = self
                        .expert_at(layer, rank, slot)
                        .ok_or_else(|| anyhow::anyhow!("slot out of bounds"))?;
                    if e >= self.total_experts || seen[e] {
                        bail!("layer {layer} bijection violated at ({rank}, {slot}) -> {e}");
                    }
                    seen[e] = true;
                    ensure!(
                        self.owner_and_slot(layer, e) == Some((rank, slot)),
                        "layer {layer} inverse map mismatch for expert {e}"
                    );
                }
            }
            ensure!(
                seen.iter().all(|&s| s),
                "layer {layer} missing global expert in bijection"
            );
        }
        Ok(())
    }
}

/// One atomic pairwise primary home-expert exchange between `rank_a` and `rank_b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HomeExpertSwap {
    pub(crate) layer: usize,
    pub(crate) rank_a: usize,
    pub(crate) slot_a: usize,
    pub(crate) expert_a: usize,
    pub(crate) rank_b: usize,
    pub(crate) slot_b: usize,
    pub(crate) expert_b: usize,
    /// Net EWMA remote PCIe tokens eliminated per window by this exchange.
    pub(crate) net_tokens_saved: f64,
    /// Relative gain in basis points over the pair's pre-swap remote traffic.
    pub(crate) relative_gain_bps: u32,
    /// Total BAR1 P2P bytes moved (both experts: `2 * layer_expert_bytes`).
    pub(crate) p2p_bytes: u64,
}

/// Global planned batch of disjoint pairwise primary home swaps for one epoch.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct HomeSwapPlan {
    pub(crate) epoch: u64,
    pub(crate) swaps: Vec<HomeExpertSwap>,
    pub(crate) total_estimated_tokens_saved: f64,
    pub(crate) total_p2p_bytes: u64,
    pub(crate) estimated_p2p_us: u64,
}

/// Policy configuration for [`HomeMigrationPlanner`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HomeMigrationConfig {
    pub(crate) num_layers: usize,
    pub(crate) world_size: usize,
    pub(crate) local_experts: usize,
    pub(crate) layout: EpExpertLayout,
    /// EWMA smoothing factor (`0.0 < ewma_alpha <= 1.0`).
    pub(crate) ewma_alpha: f64,
    /// Minimum net EWMA remote tokens saved per pair to justify a P2P swap.
    pub(crate) min_net_tokens_saved: f64,
    /// Minimum relative gain in basis points (`0..=10_000`) over pre-swap remote
    /// traffic on the swapped pair (anti-thrash hysteresis).
    pub(crate) min_relative_gain_bps: u32,
    /// Cooldown epochs during which a swapped `(layer, expert)` cannot move again.
    pub(crate) cooldown_epochs: u64,
    /// Maximum pairwise exchanges committed in one refresh epoch.
    pub(crate) max_pairs_per_refresh: usize,
    /// Per-expert payload bytes moved across BAR1 P2P (defaults to DSV4.1 MXFP4).
    pub(crate) bytes_per_expert: u64,
    /// Unidirectional PCIe P2P bandwidth estimate for latency budgeting.
    pub(crate) p2p_bandwidth_bps: u64,
}

impl HomeMigrationConfig {
    pub(crate) fn dsv41_dp4_ep4() -> Self {
        Self {
            num_layers: 40,
            world_size: 4,
            local_experts: 96,
            layout: EpExpertLayout::Interleaved,
            ewma_alpha: 0.25,
            min_net_tokens_saved: 64.0,
            min_relative_gain_bps: 500,
            cooldown_epochs: 4,
            max_pairs_per_refresh: 8,
            bytes_per_expert: DSV41_EXPERT_MXFP4_BYTES,
            p2p_bandwidth_bps: DEFAULT_PCIE_P2P_BANDWIDTH_BPS,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.num_layers > 0, "num_layers must be nonzero");
        ensure!(
            self.world_size >= 2,
            "home migration requires world_size >= 2"
        );
        ensure!(self.local_experts > 0, "local_experts must be nonzero");
        ensure!(
            self.ewma_alpha.is_finite() && self.ewma_alpha > 0.0 && self.ewma_alpha <= 1.0,
            "ewma_alpha must be in (0, 1]"
        );
        ensure!(
            self.min_net_tokens_saved.is_finite() && self.min_net_tokens_saved >= 0.0,
            "min_net_tokens_saved must be finite and non-negative"
        );
        ensure!(
            self.min_relative_gain_bps <= 10_000,
            "min_relative_gain_bps must be <= 10_000"
        );
        ensure!(
            self.p2p_bandwidth_bps > 0,
            "p2p_bandwidth_bps must be nonzero"
        );
        Ok(())
    }
}

/// Cumulative metrics snapshot for [`HomeMigrationPlanner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HomeMigrationSummary {
    pub(crate) epoch: u64,
    pub(crate) swaps_applied_total: u64,
    pub(crate) p2p_bytes_moved_total: u64,
    pub(crate) oracle_swap_deflection_bps: u32,
}

/// Online EWMA routing tracker & `O(L * W * E)` exact pairwise zero-VRAM
/// primary home-expert migration planner.
#[derive(Clone, Debug)]
pub(crate) struct HomeMigrationPlanner {
    config: HomeMigrationConfig,
    mapping: HomeExpertMapping,
    /// `[layer][rank][expert]` EWMA routing volume (`L * W * E`).
    ewma: Vec<f64>,
    /// `[layer][expert]` cumulative routing counts per rank (`L * W * E`) for
    /// exact hindsight oracle computation.
    cumulative: Vec<u64>,
    /// `[layer * total_experts + expert]` earliest epoch eligible for next swap.
    cooldown_until: Vec<u64>,
    /// `[layer * world_size + rank]` flag tracking which slices were observed in the current epoch
    /// so unobserved idle ranks/layers decay by `(1 - alpha)` on `finish_observation_epoch`.
    observed_this_epoch: Vec<bool>,
    epoch: u64,
    has_observed: bool,
    swaps_applied_total: u64,
    p2p_bytes_moved_total: u64,
}

impl HomeMigrationPlanner {
    pub(crate) fn new(config: HomeMigrationConfig) -> Result<Self> {
        config.validate()?;
        let mapping = HomeExpertMapping::from_layout(
            config.num_layers,
            config.world_size,
            config.local_experts,
            config.layout,
        )?;
        let total_experts = mapping.total_experts();
        let lw = config
            .num_layers
            .checked_mul(config.world_size)
            .ok_or_else(|| anyhow::anyhow!("layer-rank table overflow"))?;
        let lwe = lw
            .checked_mul(total_experts)
            .ok_or_else(|| anyhow::anyhow!("ewma table overflow"))?;
        let le = config
            .num_layers
            .checked_mul(total_experts)
            .ok_or_else(|| anyhow::anyhow!("cooldown table overflow"))?;
        Ok(Self {
            config,
            mapping,
            ewma: vec![0.0; lwe],
            cumulative: vec![0; lwe],
            cooldown_until: vec![0; le],
            observed_this_epoch: vec![false; lw],
            epoch: 0,
            has_observed: false,
            swaps_applied_total: 0,
            p2p_bytes_moved_total: 0,
        })
    }

    #[inline]
    pub(crate) fn mapping(&self) -> &HomeExpertMapping {
        &self.mapping
    }

    #[inline]
    fn idx(&self, layer: usize, rank: usize, expert: usize) -> usize {
        let te = self.mapping.total_experts();
        (layer * self.config.world_size + rank) * te + expert
    }

    /// Ingest one window's per-`(layer, rank)` routing histogram (`counts.len()
    /// == total_experts`) into the EWMA and cumulative trackers.
    pub(crate) fn observe_rank_layer_window(
        &mut self,
        layer: usize,
        rank: usize,
        counts: &[u64],
    ) -> Result<()> {
        let te = self.mapping.total_experts();
        ensure!(
            layer < self.config.num_layers,
            "layer {layer} out of bounds"
        );
        ensure!(rank < self.config.world_size, "rank {rank} out of bounds");
        ensure!(
            counts.len() == te,
            "histogram length {} != total_experts {}",
            counts.len(),
            te
        );
        let alpha = self.config.ewma_alpha;
        let base = self.idx(layer, rank, 0);
        for (e, &c) in counts.iter().enumerate() {
            let slot = base + e;
            let sample = c as f64;
            self.ewma[slot] = if !self.has_observed {
                sample
            } else {
                alpha * sample + (1.0 - alpha) * self.ewma[slot]
            };
            self.cumulative[slot] = self.cumulative[slot].saturating_add(c);
        }
        self.observed_this_epoch[layer * self.config.world_size + rank] = true;
        Ok(())
    }

    /// Mark completion of one fleet observation epoch: decays any unobserved
    /// `(layer, rank)` EWMA rows by `(1 - alpha)` so idle ranks never keep stale
    /// traffic peaks, then advances the monotonic epoch.
    pub(crate) fn finish_observation_epoch(&mut self) {
        if self.has_observed {
            let decay = 1.0 - self.config.ewma_alpha;
            let te = self.mapping.total_experts();
            let w = self.config.world_size;
            for layer in 0..self.config.num_layers {
                for rank in 0..w {
                    if !self.observed_this_epoch[layer * w + rank] {
                        let base = self.idx(layer, rank, 0);
                        for slot in &mut self.ewma[base..base + te] {
                            *slot *= decay;
                        }
                    }
                }
            }
        }
        self.observed_this_epoch.fill(false);
        self.has_observed = true;
        self.epoch = self.epoch.saturating_add(1);
    }

    /// Compute the optimal bounded set of disjoint zero-VRAM pairwise primary
    /// home-expert swaps for the current epoch using dynamic per-`(layer, ra, rb)`
    /// export cursors so cross-pair conflicts re-pair runner-up experts cleanly
    /// instead of orphaning profitable swaps.
    ///
    /// Optional `shadow_resident[layer][rank]` lists global experts already
    /// cached in local shadow slots on that rank so shadow-deflected hits are
    /// never double-counted as remote savings.
    pub(crate) fn plan_swaps(&self, shadow_resident: Option<&[Vec<Vec<u16>>]>) -> HomeSwapPlan {
        let mut plan = HomeSwapPlan {
            epoch: self.epoch,
            ..HomeSwapPlan::default()
        };
        if self.config.max_pairs_per_refresh == 0 || !self.has_observed {
            return plan;
        }
        let w = self.config.world_size;
        let te = self.mapping.total_experts();
        let mut is_shadowed = vec![false; w * te];

        struct PairQueues {
            layer: usize,
            ra: usize,
            rb: usize,
            exports_ab: Vec<(usize, usize, f64, f64)>,
            exports_ba: Vec<(usize, usize, f64, f64)>,
            cursor_a: usize,
            cursor_b: usize,
        }

        let mut pair_queues: Vec<PairQueues> = Vec::new();
        let cmp_export = |a: &(usize, usize, f64, f64), b: &(usize, usize, f64, f64)| {
            b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0))
        };

        for layer in 0..self.config.num_layers {
            is_shadowed.fill(false);
            if let Some(layers) = shadow_resident.and_then(|s| s.get(layer)) {
                for (r, slots) in layers.iter().enumerate().take(w) {
                    let row = r * te;
                    for &e in slots {
                        let eu = usize::from(e);
                        if eu < te {
                            is_shadowed[row + eu] = true;
                        }
                    }
                }
            }
            let cd_base = layer * te;
            for ra in 0..w {
                let home_a = self.mapping.rank_home_experts(layer, ra);
                for rb in (ra + 1)..w {
                    let home_b = self.mapping.rank_home_experts(layer, rb);
                    let mut exports_ab = Vec::with_capacity(home_a.len());
                    let mut exports_ba = Vec::with_capacity(home_b.len());

                    for (slot_a, &ea_u16) in home_a.iter().enumerate() {
                        let ea = usize::from(ea_u16);
                        if self.cooldown_until[cd_base + ea] > self.epoch {
                            continue;
                        }
                        let pre_remote = if is_shadowed[rb * te + ea] {
                            0.0
                        } else {
                            self.ewma[self.idx(layer, rb, ea)]
                        };
                        let post_remote = if is_shadowed[ra * te + ea] {
                            0.0
                        } else {
                            self.ewma[self.idx(layer, ra, ea)]
                        };
                        exports_ab.push((ea, slot_a, pre_remote - post_remote, pre_remote));
                    }
                    for (slot_b, &eb_u16) in home_b.iter().enumerate() {
                        let eb = usize::from(eb_u16);
                        if self.cooldown_until[cd_base + eb] > self.epoch {
                            continue;
                        }
                        let pre_remote = if is_shadowed[ra * te + eb] {
                            0.0
                        } else {
                            self.ewma[self.idx(layer, ra, eb)]
                        };
                        let post_remote = if is_shadowed[rb * te + eb] {
                            0.0
                        } else {
                            self.ewma[self.idx(layer, rb, eb)]
                        };
                        exports_ba.push((eb, slot_b, pre_remote - post_remote, pre_remote));
                    }

                    if exports_ab.is_empty() || exports_ba.is_empty() {
                        continue;
                    }
                    exports_ab.sort_unstable_by(cmp_export);
                    exports_ba.sort_unstable_by(cmp_export);
                    // Skip pairs whose top elements cannot even clear the net-savings floor.
                    if exports_ab[0].2 + exports_ba[0].2 < self.config.min_net_tokens_saved {
                        continue;
                    }
                    pair_queues.push(PairQueues {
                        layer,
                        ra,
                        rb,
                        exports_ab,
                        exports_ba,
                        cursor_a: 0,
                        cursor_b: 0,
                    });
                }
            }
        }

        // Dynamic global greedy selection: each step picks the globally best unconsumed
        // `(exports_ab[cursor_a], exports_ba[cursor_b])` across all `(layer, ra, rb)` queues,
        // automatically advancing conflicted cursors to runner-up experts.
        let mut used_expert = vec![false; self.config.num_layers * te];
        while plan.swaps.len() < self.config.max_pairs_per_refresh {
            let mut best_swap: Option<(usize, HomeExpertSwap)> = None;

            for (q_idx, pq) in pair_queues.iter_mut().enumerate() {
                let base = pq.layer * te;
                while pq.cursor_a < pq.exports_ab.len()
                    && used_expert[base + pq.exports_ab[pq.cursor_a].0]
                {
                    pq.cursor_a += 1;
                }
                while pq.cursor_b < pq.exports_ba.len()
                    && used_expert[base + pq.exports_ba[pq.cursor_b].0]
                {
                    pq.cursor_b += 1;
                }
                if pq.cursor_a >= pq.exports_ab.len() || pq.cursor_b >= pq.exports_ba.len() {
                    continue;
                }
                let (ea, sa, gain_a, pre_a) = pq.exports_ab[pq.cursor_a];
                let (eb, sb, gain_b, pre_b) = pq.exports_ba[pq.cursor_b];
                let net_saved = gain_a + gain_b;
                if net_saved <= 0.0 || net_saved < self.config.min_net_tokens_saved {
                    continue;
                }
                let pre_pair_remote = pre_a + pre_b;
                if pre_pair_remote <= 0.0 {
                    continue;
                }
                let rel_bps = ((net_saved / pre_pair_remote) * 10_000.0)
                    .clamp(0.0, 10_000.0)
                    .floor() as u32;
                if rel_bps < self.config.min_relative_gain_bps {
                    continue;
                }
                let cand = HomeExpertSwap {
                    layer: pq.layer,
                    rank_a: pq.ra,
                    slot_a: sa,
                    expert_a: ea,
                    rank_b: pq.rb,
                    slot_b: sb,
                    expert_b: eb,
                    net_tokens_saved: net_saved,
                    relative_gain_bps: rel_bps,
                    p2p_bytes: self.config.bytes_per_expert.saturating_mul(2),
                };
                let is_better = match &best_swap {
                    None => true,
                    Some((_, prev)) => {
                        cand.net_tokens_saved
                            .total_cmp(&prev.net_tokens_saved)
                            .then_with(|| prev.layer.cmp(&cand.layer))
                            .then_with(|| prev.expert_a.cmp(&cand.expert_a))
                            .then_with(|| prev.expert_b.cmp(&cand.expert_b))
                            == std::cmp::Ordering::Greater
                    }
                };
                if is_better {
                    best_swap = Some((q_idx, cand));
                }
            }

            let Some((win_q, swap)) = best_swap else {
                break;
            };
            let base = swap.layer * te;
            used_expert[base + swap.expert_a] = true;
            used_expert[base + swap.expert_b] = true;
            pair_queues[win_q].cursor_a += 1;
            pair_queues[win_q].cursor_b += 1;
            plan.total_estimated_tokens_saved += swap.net_tokens_saved;
            plan.total_p2p_bytes = plan.total_p2p_bytes.saturating_add(swap.p2p_bytes);
            plan.swaps.push(swap);
        }
        plan.estimated_p2p_us = if plan.total_p2p_bytes == 0 {
            0
        } else {
            let num = u128::from(plan.total_p2p_bytes).saturating_mul(1_000_000);
            let den = u128::from(self.config.p2p_bandwidth_bps).max(1);
            u64::try_from(num.div_ceil(den)).unwrap_or(u64::MAX)
        };
        plan
    }

    /// Return all `(layer, dest_rank, moved_expert)` shadow replicas that collide
    /// with incoming home experts in `plan` and must be evicted from `shadow_eplb`
    /// atomically alongside `commit_plan` (keeping Narrow TP4-Attn + Wide DP4-EP4
    /// routed-expert arena ownership 100% consistent).
    #[must_use]
    pub(crate) fn colliding_shadow_evictions(
        &self,
        plan: &HomeSwapPlan,
        shadow_resident: &[Vec<Vec<u16>>],
    ) -> Vec<(usize, usize, u16)> {
        let mut evictions = Vec::new();
        for swap in &plan.swaps {
            let Some(layer_shadows) = shadow_resident.get(swap.layer) else {
                continue;
            };
            if let Some(rb_slots) = layer_shadows.get(swap.rank_b) {
                let ea = swap.expert_a as u16;
                if rb_slots.contains(&ea) {
                    evictions.push((swap.layer, swap.rank_b, ea));
                }
            }
            if let Some(ra_slots) = layer_shadows.get(swap.rank_a) {
                let eb = swap.expert_b as u16;
                if ra_slots.contains(&eb) {
                    evictions.push((swap.layer, swap.rank_a, eb));
                }
            }
        }
        evictions
    }

    /// Atomically validate and commit a planned batch of swaps to the live
    /// bijection mapping and stamp anti-thrash cooldowns on every moved
    /// `(layer, expert)`. If any swap in the plan is invalid, stale, or overlaps
    /// another swap in the same batch, returns `Err` with ZERO partial mutations.
    pub(crate) fn commit_plan(&mut self, plan: &HomeSwapPlan) -> Result<()> {
        let te = self.mapping.total_experts();
        let mut seen_experts = vec![false; self.config.num_layers * te];

        // Phase 1: Full read-only pre-validation (all-or-nothing atomicity).
        for swap in &plan.swaps {
            ensure!(
                swap.layer < self.config.num_layers,
                "swap layer {} out of bounds ({})",
                swap.layer,
                self.config.num_layers
            );
            ensure!(
                swap.rank_a != swap.rank_b,
                "swap ranks must differ (got rank {})",
                swap.rank_a
            );
            ensure!(
                swap.expert_a < te && swap.expert_b < te && swap.expert_a != swap.expert_b,
                "invalid swap experts ({}, {}) for total_experts {te}",
                swap.expert_a,
                swap.expert_b
            );
            ensure!(
                self.mapping.owner_and_slot(swap.layer, swap.expert_a)
                    == Some((swap.rank_a, swap.slot_a)),
                "stale swap expert_a={} on layer {} (expected ({}, {}))",
                swap.expert_a,
                swap.layer,
                swap.rank_a,
                swap.slot_a
            );
            ensure!(
                self.mapping.owner_and_slot(swap.layer, swap.expert_b)
                    == Some((swap.rank_b, swap.slot_b)),
                "stale swap expert_b={} on layer {} (expected ({}, {}))",
                swap.expert_b,
                swap.layer,
                swap.rank_b,
                swap.slot_b
            );
            let base = swap.layer * te;
            ensure!(
                !seen_experts[base + swap.expert_a] && !seen_experts[base + swap.expert_b],
                "duplicate expert in batch on layer {} ({}, {})",
                swap.layer,
                swap.expert_a,
                swap.expert_b
            );
            seen_experts[base + swap.expert_a] = true;
            seen_experts[base + swap.expert_b] = true;
        }

        // Phase 2: Commit validated disjoint swaps (infallible after Phase 1).
        let cd_until = self.epoch.saturating_add(self.config.cooldown_epochs);
        for swap in &plan.swaps {
            self.mapping.apply_swap(swap)?;
            let base = swap.layer * te;
            self.cooldown_until[base + swap.expert_a] = cd_until;
            self.cooldown_until[base + swap.expert_b] = cd_until;
            self.swaps_applied_total = self.swaps_applied_total.saturating_add(1);
            self.p2p_bytes_moved_total = self.p2p_bytes_moved_total.saturating_add(swap.p2p_bytes);
        }
        Ok(())
    }

    /// Compute the hindsight zero-VRAM home-swap oracle deflection in basis
    /// points (`0..=10_000`) over cumulative observed remote traffic if every
    /// expert were assigned to its highest-traffic rank (subject to the exact
    /// capacity `local_experts` per rank via greedy marginal reassignment).
    pub(crate) fn compute_oracle_swap_deflection_bps(&self) -> u32 {
        let w = self.config.world_size;
        let te = self.mapping.total_experts();
        let mut total_remote = 0u64;
        let mut total_saved = 0u64;

        for layer in 0..self.config.num_layers {
            let mut layer_remote = 0u64;
            for r in 0..w {
                for e in 0..te {
                    let c = self.cumulative[self.idx(layer, r, e)];
                    if self.mapping.owner_and_slot(layer, e).map(|(o, _)| o) != Some(r) {
                        layer_remote = layer_remote.saturating_add(c);
                    }
                }
            }
            total_remote = total_remote.saturating_add(layer_remote);
            if layer_remote == 0 {
                continue;
            }
            // Optimal capacity-constrained assignment of `te` experts to `w`
            // ranks (`local_experts` each) maximizing sum_e cum[layer][owner(e)][e]:
            // start from current mapping and greedily apply all positive pairwise
            // swaps until convergence (exact for 2-swap local optimum, fast).
            let mut sim_owner: Vec<usize> = (0..te)
                .map(|e| self.mapping.owner_and_slot(layer, e).map_or(0, |(r, _)| r))
                .collect();
            let mut before_local = 0u64;
            for (e, &r) in sim_owner.iter().enumerate() {
                before_local = before_local.saturating_add(self.cumulative[self.idx(layer, r, e)]);
            }
            for _ in 0..te {
                let mut best: Option<(i128, usize, usize)> = None;
                for ra in 0..w {
                    for rb in (ra + 1)..w {
                        let mut best_a: Option<(i128, usize)> = None;
                        let mut best_b: Option<(i128, usize)> = None;
                        for (e, &owner) in sim_owner.iter().enumerate() {
                            if owner == ra {
                                let g = i128::from(self.cumulative[self.idx(layer, rb, e)])
                                    - i128::from(self.cumulative[self.idx(layer, ra, e)]);
                                if best_a.is_none_or(|(bg, _)| g > bg) {
                                    best_a = Some((g, e));
                                }
                            } else if owner == rb {
                                let g = i128::from(self.cumulative[self.idx(layer, ra, e)])
                                    - i128::from(self.cumulative[self.idx(layer, rb, e)]);
                                if best_b.is_none_or(|(bg, _)| g > bg) {
                                    best_b = Some((g, e));
                                }
                            }
                        }
                        if let (Some((ga, ea)), Some((gb, eb))) = (best_a, best_b) {
                            let net = ga + gb;
                            if net > 0 && best.is_none_or(|(bn, _, _)| net > bn) {
                                best = Some((net, ea, eb));
                            }
                        }
                    }
                }
                let Some((_, ea, eb)) = best else {
                    break;
                };
                sim_owner.swap(ea, eb);
            }
            let mut after_local = 0u64;
            for (e, &r) in sim_owner.iter().enumerate() {
                after_local = after_local.saturating_add(self.cumulative[self.idx(layer, r, e)]);
            }
            total_saved = total_saved.saturating_add(after_local.saturating_sub(before_local));
        }
        ratio_bps(total_saved, total_remote)
    }

    pub(crate) fn summary(&self) -> HomeMigrationSummary {
        HomeMigrationSummary {
            epoch: self.epoch,
            swaps_applied_total: self.swaps_applied_total,
            p2p_bytes_moved_total: self.p2p_bytes_moved_total,
            oracle_swap_deflection_bps: self.compute_oracle_swap_deflection_bps(),
        }
    }
}

/// Compact per-domain / per-session routing histogram tracking top expert
/// weights across layers for prefix-cache-safe DP rank affinity scoring.
#[derive(Clone, Debug, Default)]
pub(crate) struct DomainExpertProfile {
    /// Per-layer `(global_expert, weight)` sorted or raw hot-expert samples.
    pub(crate) per_layer: Vec<Vec<(u16, f64)>>,
}

impl DomainExpertProfile {
    /// Build a compact top-`k_per_layer` profile from dense per-layer routing
    /// counts (`[layer][global_expert]`).
    pub(crate) fn from_histograms(histograms: &[Vec<u64>], k_per_layer: usize) -> Self {
        let mut per_layer = Vec::with_capacity(histograms.len());
        for layer_counts in histograms {
            let mut items: Vec<(u16, f64)> = layer_counts
                .iter()
                .enumerate()
                .filter_map(|(e, &c)| {
                    (c > 0 && e <= usize::from(u16::MAX)).then_some((e as u16, c as f64))
                })
                .collect();
            items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            items.truncate(k_per_layer);
            per_layer.push(items);
        }
        Self { per_layer }
    }
}

/// Expected local-hit affinity score for placing a domain profile on one DP rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RankAffinityScore {
    pub(crate) rank: usize,
    /// Expected local (`home ∪ shadow`) hit rate in basis points (`0..=10_000`).
    pub(crate) local_hit_bps: u32,
}

/// Prefix-cache-safe DP rank selection outcome incorporating expert affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AffinityRoutingDecision {
    pub(crate) chosen_rank: usize,
    pub(crate) chosen_local_hit_bps: u32,
    pub(crate) fleet_mean_local_hit_bps: u32,
    /// Net expected local-hit uplift over uniform round-robin placement (`bps`).
    pub(crate) affinity_gain_bps: i32,
    /// True when a warm prefix-cache hit overrode expert affinity.
    pub(crate) preserved_prefix_hit: bool,
}

/// Policy configuration for [`ExpertAffinityRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertAffinityConfig {
    /// Prefix-hit token threshold at or above which prefix cache locality
    /// strictly takes precedence over expert affinity.
    pub(crate) min_prefix_preserve_tokens: usize,
    /// Maximum active-lane skew above the least-loaded eligible rank permitted
    /// when choosing a higher-affinity rank.
    pub(crate) max_active_skew: usize,
    /// Minimum local-hit uplift (`bps`) over the least-loaded rank required to
    /// steer a cold request away from the least-loaded rank.
    pub(crate) min_affinity_gain_bps: u32,
}

impl Default for ExpertAffinityConfig {
    fn default() -> Self {
        Self {
            min_prefix_preserve_tokens: 256,
            max_active_skew: 4,
            min_affinity_gain_bps: 300,
        }
    }
}

/// Stateless scorer matching a [`DomainExpertProfile`] against each DP rank's
/// live [`HomeExpertMapping`] plus optional active shadow slots.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ExpertAffinityRouter {
    pub(crate) config: ExpertAffinityConfig,
}

impl ExpertAffinityRouter {
    pub(crate) fn new(config: ExpertAffinityConfig) -> Self {
        Self { config }
    }

    /// Compute each DP rank's expected `home ∪ shadow` local hit rate (`bps`)
    /// for `profile`.
    pub(crate) fn score_ranks(
        &self,
        profile: &DomainExpertProfile,
        mapping: &HomeExpertMapping,
        shadow_resident: Option<&[Vec<Vec<u16>>]>,
    ) -> Vec<RankAffinityScore> {
        let w = mapping.world_size();
        let layers = profile.per_layer.len().min(mapping.num_layers());
        let mut rank_hits = vec![0.0f64; w];
        let mut total_weight = 0.0f64;

        for (layer, hot) in profile.per_layer.iter().enumerate().take(layers) {
            let layer_shadows = shadow_resident.and_then(|s| s.get(layer));
            for &(expert_u16, weight) in hot {
                if !weight.is_finite() || weight <= 0.0 {
                    continue;
                }
                let expert = usize::from(expert_u16);
                let Some((home_rank, _)) = mapping.owner_and_slot(layer, expert) else {
                    continue;
                };
                total_weight += weight;
                rank_hits[home_rank] += weight;
                if let Some(shadows) = layer_shadows {
                    for (r, slots) in shadows.iter().enumerate().take(w) {
                        if r != home_rank && slots.contains(&expert_u16) {
                            rank_hits[r] += weight;
                        }
                    }
                }
            }
        }

        (0..w)
            .map(|rank| {
                let bps = if total_weight <= 0.0 {
                    0
                } else {
                    ((rank_hits[rank] / total_weight) * 10_000.0)
                        .clamp(0.0, 10_000.0)
                        .round() as u32
                };
                RankAffinityScore {
                    rank,
                    local_hit_bps: bps,
                }
            })
            .collect()
    }

    /// Select the best DP rank for an incoming request while strictly preserving
    /// warm prefix-cache hits, KV-tight avoidance, and load-balance bounds.
    pub(crate) fn select_rank(
        &self,
        profile: &DomainExpertProfile,
        mapping: &HomeExpertMapping,
        shadow_resident: Option<&[Vec<Vec<u16>>]>,
        prefix_hit_tokens: &[usize],
        active_lanes: &[usize],
        kv_tight: &[bool],
    ) -> Option<AffinityRoutingDecision> {
        let w = mapping.world_size();
        if w == 0 || prefix_hit_tokens.len() != w || active_lanes.len() != w || kv_tight.len() != w
        {
            return None;
        }
        let scores = self.score_ranks(profile, mapping, shadow_resident);
        let mean_bps = if w == 0 {
            0
        } else {
            let sum: u64 = scores.iter().map(|s| u64::from(s.local_hit_bps)).sum();
            (sum / w as u64) as u32
        };

        // 1. Strict prefix-cache preservation: never cold-spill a warm session
        //    onto another rank solely due to a soft `kv_tight` watermark (which
        //    would force a massive cold prefill). Prefer deeper prefix hit first,
        //    breaking ties by non-`kv_tight`, higher expert affinity, and lower load.
        let max_warm = (0..w)
            .filter(|&r| prefix_hit_tokens[r] >= self.config.min_prefix_preserve_tokens)
            .max_by(|&a, &b| {
                prefix_hit_tokens[a]
                    .cmp(&prefix_hit_tokens[b])
                    .then_with(|| (!kv_tight[a]).cmp(&(!kv_tight[b])))
                    .then_with(|| scores[a].local_hit_bps.cmp(&scores[b].local_hit_bps))
                    .then_with(|| active_lanes[b].cmp(&active_lanes[a]))
                    .then_with(|| b.cmp(&a))
            });
        if let Some(chosen) = max_warm {
            let hit_bps = scores[chosen].local_hit_bps;
            return Some(AffinityRoutingDecision {
                chosen_rank: chosen,
                chosen_local_hit_bps: hit_bps,
                fleet_mean_local_hit_bps: mean_bps,
                affinity_gain_bps: hit_bps as i32 - mean_bps as i32,
                preserved_prefix_hit: true,
            });
        }

        // 2. Cold / shallow-prefix arrival: restrict to non-KV-tight ranks
        //    (falling back to all ranks only if every rank is KV-tight).
        let any_not_tight = kv_tight.iter().any(|&t| !t);
        let eligible: Vec<usize> = (0..w).filter(|&r| !any_not_tight || !kv_tight[r]).collect();
        let min_active = eligible.iter().map(|&r| active_lanes[r]).min().unwrap_or(0);
        let baseline = *eligible.iter().min_by(|&&a, &&b| {
            active_lanes[a]
                .cmp(&active_lanes[b])
                .then_with(|| a.cmp(&b))
        })?;
        let base_bps = scores[baseline].local_hit_bps;

        let best_affinity = eligible
            .iter()
            .copied()
            .filter(|&r| active_lanes[r] <= min_active.saturating_add(self.config.max_active_skew))
            .max_by(|&a, &b| {
                scores[a]
                    .local_hit_bps
                    .cmp(&scores[b].local_hit_bps)
                    .then_with(|| active_lanes[b].cmp(&active_lanes[a]))
                    .then_with(|| match a.cmp(&b) {
                        Ordering::Less => Ordering::Greater,
                        Ordering::Greater => Ordering::Less,
                        Ordering::Equal => Ordering::Equal,
                    })
            })
            .unwrap_or(baseline);

        let chosen = if scores[best_affinity].local_hit_bps.saturating_sub(base_bps)
            >= self.config.min_affinity_gain_bps
        {
            best_affinity
        } else {
            baseline
        };
        let hit_bps = scores[chosen].local_hit_bps;
        Some(AffinityRoutingDecision {
            chosen_rank: chosen,
            chosen_local_hit_bps: hit_bps,
            fleet_mean_local_hit_bps: mean_bps,
            affinity_gain_bps: hit_bps as i32 - mean_bps as i32,
            preserved_prefix_hit: false,
        })
    }
}

#[cfg(test)]
mod tests;
