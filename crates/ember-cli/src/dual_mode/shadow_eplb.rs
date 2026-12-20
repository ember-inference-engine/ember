//! DeepEP V2.6-inspired online adaptive hot-expert shadow replication (EPLB)
//! control plane for DP4-EP4 PCIe serving (`david/ember#2334`).
//!
//! Packages exported with `--ep-shadow-experts K` (`up-flashinfer-lil#321` +
//! `up-hyperflare-recipes#198/#200`) materialize `K` extra local MXFP4 routed
//! expert slots `[local_experts .. local_experts + K)` per decoder layer and a
//! per-layer `int32[total_experts]` device table `shadow_local_expert_id` that
//! `_EpShadowRoutePlanLaunch` loads dynamically on every wave.
//!
//! Rather than leaving those `K` shadow slots frozen to a compile-time static
//! profile (`gate.bias`), this controller turns them into workload-adaptive
//! online EPLB over PCIe P2P with **zero CUDA-graph recapture** and **zero
//! repackage**:
//!
//! 1. **EWMA routing tracker** — ingests per-layer, per-rank global expert
//!    routing histograms with zero per-step heap allocations and measures live
//!    remote traffic share, shadow-local hit rate, and hot-rank skew.
//! 2. **Hysteresis + swap-budget planner** — globally ranks remote expert swap
//!    candidates across all decoder layers by marginal PCIe tokens saved,
//!    enforcing anti-thrash hysteresis (`min_relative_gain`), per-`(layer,
//!    rank)` cooldowns, and a strict per-refresh PCIe transfer budget
//!    (`max_swaps_per_refresh`).
//! 3. **Two-phase atomic P2P commit** — at a quiescent wave boundary, Phase 1
//!    copies swapped MXFP4 expert payloads (`18.80 MiB/expert` ≈ `0.70 ms` on
//!    27 GB/s PCIe Gen4 P2P) from each expert's native EP owner into the
//!    destination shadow slot, Phase 2 synchronizes all ranks so every weight
//!    byte is HBM-visible, and Phase 3 uploads the updated `int32[total_experts]`
//!    redirect table (`1.5 KiB`). A Phase-1/2 failure aborts cleanly without
//!    updating device redirect tables or controller state.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use anyhow::{bail, ensure, Result};
use ember_core::rank::plan::{RankTensorView, TensorStorage};
use ember_core::{
    EpExpertLayout, EpShadowContract, EpShadowSelection, LoadPlan, ParallelismContract,
};
use ember_cuda::Cuda;
use serde_json::Value;

/// Resident MXFP4 payload size of one DeepSeek-V4.1 routed expert across
/// `w13` + `w2` FP4 weights, `128x4` E8M0 block scales, and 4 FP32 global
/// scales (matches `hyperflare_recipes/recipes/deepseek41/config.py`).
pub(crate) const DSV41_EXPERT_MXFP4_BYTES: u64 = 18_800_656;

/// Conservative unidirectional PCIe Gen4 P2P bandwidth floor on 4× RTX PRO
/// 6000 Blackwell (`docs/runbooks/super-hardware.md`, 27.0 GB/s).
pub(crate) const DEFAULT_PCIE_P2P_BANDWIDTH_BPS: u64 = 27_000_000_000;

/// Byte width of each `int32` entry in `shadow_local_expert_id`.
pub(crate) const SHADOW_TABLE_ENTRY_BYTES: usize = 4;

/// Runtime control mode for package-declared `--ep-shadow-experts` (`david/ember#2479`, `#2516`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EpShadowMode {
    /// Default: run online adaptive hot-expert P2P shadow EPLB on `AdaptiveReady`
    /// packages with a zero-critical-path duty-cycled parallel observer (falls
    /// back safely to static export-time slots on `StaticOnly` or `--deterministic`).
    #[default]
    Auto,
    /// Run online adaptive shadow EPLB (when `AdaptiveReady`) with 100% continuous
    /// per-wave routing observation (no duty-cycling) for full `/health` and `/metrics`
    /// deflection and oracle headroom telemetry.
    Probe,
    /// Keep frozen export-time shadow tables active with zero observer nodes,
    /// zero extra VRAM, and zero runtime P2P swaps (static baseline for A/B).
    Static,
    /// Zero every per-layer `shadow_local_expert_id` device table to `-1` at boot so
    /// shadow deflection is disabled on the exact same package, graphs, and KV pool
    /// for causal A/B throughput benchmarking.
    Off,
}

impl EpShadowMode {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Probe => "probe",
            Self::Static => "static",
            Self::Off => "off",
        }
    }

    /// Numeric gauge code emitted by `ember_shadow_mode`
    /// (`0 = off`, `1 = auto`, `2 = probe`, `3 = static`).
    #[must_use]
    pub(crate) const fn as_metric_code(self) -> u64 {
        match self {
            Self::Off => 0,
            Self::Auto => 1,
            Self::Probe => 2,
            Self::Static => 3,
        }
    }

    /// Whether this mode allows online adaptive P2P shadow-expert swaps.
    #[must_use]
    pub(crate) const fn allows_adaptive_refresh(self) -> bool {
        matches!(self, Self::Auto | Self::Probe)
    }
}

/// One rank-local `shadow_local_expert_id` device table location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShadowTableLocation {
    pub(crate) model_layer: usize,
    pub(crate) dense_layer: usize,
    pub(crate) table_va: u64,
    pub(crate) table_bytes: usize,
}

/// Fleet-wide cumulative routing telemetry collected by `--ep-shadow=probe`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShadowRoutingSummary {
    pub(crate) probe_active: bool,
    pub(crate) graphs_patched: u64,
    pub(crate) nodes_patched: u64,
    pub(crate) route_launches: u64,
    pub(crate) total_routed_tokens: u64,
    pub(crate) native_local_tokens: u64,
    pub(crate) remote_routed_tokens: u64,
    pub(crate) shadow_hit_tokens: u64,
    pub(crate) baseline_remote_sends: u64,
    pub(crate) actual_remote_sends: u64,
    pub(crate) eliminated_remote_sends: u64,
    /// Upper-bound `remote_deflected_bps` achievable with the exact same `K`
    /// slots/rank/layer had a hindsight oracle picked the hottest `K` remote
    /// experts per `(layer, rank)` across all observed routing histograms.
    pub(crate) oracle_topk_remote_deflected_bps: u32,
    /// Multi-budget hindsight oracle deflection curves (`K = 1/2/4/8/16` uniform
    /// and `K_avg = 1/2/4/8` elastic per-layer waterfill `K_l ∈ [0, 16]`).
    pub(crate) oracle_curve: super::shadow_oracle::ShadowOracleCurve,
}

impl ShadowRoutingSummary {
    /// Basis points (`0..=10_000`) of remote `(token, k)` assignments deflected
    /// onto local shadow slots.
    #[must_use]
    pub(crate) fn remote_deflected_bps(&self) -> u32 {
        ratio_bps(self.shadow_hit_tokens, self.remote_routed_tokens)
    }

    /// Basis points (`0..=10_000`) of deduplicated remote PCIe Dispatch+Combine
    /// `(token, peer)` sends eliminated because *all* of a token's experts on
    /// that peer hit local shadow slots.
    #[must_use]
    pub(crate) fn wire_sends_eliminated_bps(&self) -> u32 {
        ratio_bps(self.eliminated_remote_sends, self.baseline_remote_sends)
    }

    #[must_use]
    pub(crate) fn to_json_with_alloc(self, elastic_active_k_layer_alloc: &[u8]) -> Value {
        serde_json::json!({
            "probe_active": self.probe_active,
            "graphs_patched": self.graphs_patched,
            "nodes_patched": self.nodes_patched,
            "route_launches": self.route_launches,
            "total_routed_tokens": self.total_routed_tokens,
            "native_local_tokens": self.native_local_tokens,
            "remote_routed_tokens": self.remote_routed_tokens,
            "shadow_hit_tokens": self.shadow_hit_tokens,
            "remote_deflected_bps": self.remote_deflected_bps(),
            "baseline_remote_sends": self.baseline_remote_sends,
            "actual_remote_sends": self.actual_remote_sends,
            "eliminated_remote_sends": self.eliminated_remote_sends,
            "wire_sends_eliminated_bps": self.wire_sends_eliminated_bps(),
            "oracle_topk_remote_deflected_bps": self.oracle_topk_remote_deflected_bps,
            "oracle_curve": self.oracle_curve.to_json(elastic_active_k_layer_alloc),
        })
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn to_json(self) -> Value {
        self.to_json_with_alloc(&[])
    }
}

#[inline]
pub(crate) fn ratio_bps(num: u64, denom: u64) -> u32 {
    if denom == 0 {
        0
    } else {
        let scaled = u128::from(num).saturating_mul(10_000);
        u32::try_from((scaled / u128::from(denom)).min(10_000)).unwrap_or(10_000)
    }
}

/// Exact resident per-rank VRAM bytes consumed by shadow expert weight slots
/// plus `shadow_local_expert_id` tables across all discovered MoE layers.
///
/// Returns `0` when per-expert weight plane sizes are unknown
/// (`bytes_per_expert_layer == 0`, e.g., stripped/CSF static-only fallback)
/// rather than under-reporting just the ~60 KiB redirect tables.
#[must_use]
pub(crate) fn compute_shadow_vram_bytes_per_rank(
    num_layers: usize,
    world_size: usize,
    local_experts: usize,
    shadow_slots_per_rank: usize,
    bytes_per_expert_layer: u64,
) -> u64 {
    if bytes_per_expert_layer == 0 {
        return 0;
    }
    let table_bytes = (world_size as u64)
        .saturating_mul(local_experts as u64)
        .saturating_mul(SHADOW_TABLE_ENTRY_BYTES as u64);
    let slot_bytes = (shadow_slots_per_rank as u64).saturating_mul(bytes_per_expert_layer);
    (num_layers as u64).saturating_mul(slot_bytes.saturating_add(table_bytes))
}

/// Resolve `(owner_rank, native_local_slot)` for `global_expert_id` with exact
/// parity against `b12x.comm.pcie._ep_shadow.native_expert_owner_and_slot`.
pub(crate) fn native_expert_owner_and_slot(
    global_expert_id: u32,
    world_size: usize,
    local_experts: usize,
    expert_layout: EpExpertLayout,
) -> Result<(usize, usize)> {
    ensure!(world_size >= 1, "world_size must be >= 1, got {world_size}");
    ensure!(
        local_experts >= 1,
        "local_experts must be >= 1, got {local_experts}"
    );
    let total_experts = world_size
        .checked_mul(local_experts)
        .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))?;
    let ge = global_expert_id as usize;
    ensure!(
        ge < total_experts,
        "global_expert_id {ge} out of range [0, {total_experts})"
    );
    match expert_layout {
        EpExpertLayout::Interleaved => Ok((ge % world_size, ge / world_size)),
        EpExpertLayout::Contiguous => {
            let owner = ge / local_experts;
            Ok((owner, ge - owner * local_experts))
        }
    }
}

/// Build the `int32[total_experts]` redirect table for one `(layer, rank)`
/// bank matching `b12x.comm.pcie._ep_shadow.build_shadow_expert_map`.
///
/// Entries equal `-1` for unshadowed experts and `(local_experts + slot_idx)`
/// for each shadowed strictly-remote global expert.
pub(crate) fn build_shadow_expert_table(
    slots: &[Option<u32>],
    rank: usize,
    world_size: usize,
    local_experts: usize,
    expert_layout: EpExpertLayout,
) -> Result<Vec<i32>> {
    ensure!(
        rank < world_size,
        "rank {rank} out of range for world_size {world_size}"
    );
    let total_experts = world_size
        .checked_mul(local_experts)
        .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))?;
    let mut table = vec![-1i32; total_experts];
    for (slot_idx, slot) in slots.iter().enumerate() {
        let Some(ge) = *slot else {
            continue;
        };
        let (owner, _) =
            native_expert_owner_and_slot(ge, world_size, local_experts, expert_layout)?;
        ensure!(
            owner != rank,
            "shadow slot {slot_idx} on rank {rank} cannot duplicate native expert {ge}"
        );
        let ge_idx = ge as usize;
        ensure!(
            table[ge_idx] == -1,
            "duplicate global expert {ge} in shadow bank on rank {rank}"
        );
        let mapped = i32::try_from(local_experts + slot_idx)
            .map_err(|_| anyhow::anyhow!("shadow local slot index exceeds i32::MAX"))?;
        table[ge_idx] = mapped;
    }
    Ok(table)
}

/// Inverse of [`build_shadow_expert_table`]: decode an `int32[total_experts]`
/// device `shadow_local_expert_id` table into the `shadow_slots`-length slot
/// assignment vector, failing closed on native-expert overrides, out-of-range
/// local slots, or duplicate slot mappings.
pub(crate) fn decode_shadow_expert_slots(
    table: &[i32],
    rank: usize,
    world_size: usize,
    local_experts: usize,
    shadow_slots: usize,
    expert_layout: EpExpertLayout,
) -> Result<Vec<Option<u32>>> {
    ensure!(world_size >= 1, "world_size must be >= 1, got {world_size}");
    ensure!(
        rank < world_size,
        "rank {rank} out of bounds for world_size {world_size}"
    );
    ensure!(
        local_experts >= 1,
        "local_experts must be >= 1, got {local_experts}"
    );
    ensure!(
        shadow_slots >= 1,
        "shadow_slots must be >= 1, got {shadow_slots}"
    );
    let total_experts = world_size
        .checked_mul(local_experts)
        .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))?;
    ensure!(
        table.len() == total_experts,
        "shadow_local_expert_id len {} != total_experts {total_experts}",
        table.len()
    );
    let mut slots = vec![None; shadow_slots];
    for (ge_idx, &mapped) in table.iter().enumerate() {
        if mapped == -1 {
            continue;
        }
        ensure!(
            mapped >= 0,
            "shadow_local_expert_id[{ge_idx}] on rank {rank} has invalid negative value {mapped}"
        );
        let mapped_usize = mapped as usize;
        let max_slot = local_experts
            .checked_add(shadow_slots)
            .ok_or_else(|| anyhow::anyhow!("local_experts + shadow_slots overflow"))?;
        ensure!(
            mapped_usize >= local_experts && mapped_usize < max_slot,
            "shadow_local_expert_id[{ge_idx}] = {mapped_usize} outside shadow range \
             [{local_experts}..{max_slot}) on rank {rank}"
        );
        let ge = u32::try_from(ge_idx)
            .map_err(|_| anyhow::anyhow!("global expert index {ge_idx} exceeds u32::MAX"))?;
        let (owner, _) =
            native_expert_owner_and_slot(ge, world_size, local_experts, expert_layout)?;
        ensure!(
            owner != rank,
            "shadow_local_expert_id[{ge}] on rank {rank} cannot shadow native expert"
        );
        let slot_idx = mapped_usize - local_experts;
        ensure!(
            slots[slot_idx].is_none(),
            "duplicate shadow slot {slot_idx} mapping on rank {rank} (experts {:?} and {ge})",
            slots[slot_idx]
        );
        slots[slot_idx] = Some(ge);
    }
    Ok(slots)
}

/// Configuration for [`ShadowEplbController`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShadowEplbConfig {
    pub(crate) num_layers: usize,
    pub(crate) world_size: usize,
    pub(crate) local_experts: usize,
    pub(crate) shadow_slots_per_rank: usize,
    pub(crate) expert_layout: EpExpertLayout,
    /// Exponential moving average weight in `(0.0, 1.0]` applied to each newly
    /// observed routing window.
    pub(crate) ewma_alpha: f64,
    /// Minimum relative EWMA traffic advantage a candidate remote expert must
    /// hold over the evicted resident shadow slot (`0.15` = +15% hysteresis).
    pub(crate) min_relative_gain: f64,
    /// Minimum fraction of a rank's remote routed tokens a candidate must draw
    /// to justify occupying an empty or resident shadow slot.
    pub(crate) min_remote_share: f64,
    /// Minimum observed windows after a swap before the same `(layer, rank)`
    /// bank may swap again.
    pub(crate) cooldown_windows: u64,
    /// Global cap on total expert P2P swaps emitted in one refresh wave.
    pub(crate) max_swaps_per_refresh: usize,
    /// Minimum cumulative remote routed tokens observed on a `(layer, rank)`
    /// bank before that bank is eligible to propose swaps (prevents tiny-wave
    /// startup noise from thrashing slots).
    pub(crate) min_bank_remote_tokens: u64,
    /// Bytes transferred per expert swap over PCIe P2P.
    pub(crate) expert_bytes: u64,
    /// Estimated unidirectional PCIe P2P bandwidth in bytes/sec.
    pub(crate) pcie_p2p_bandwidth_bps: u64,
}

impl ShadowEplbConfig {
    /// Default DeepSeek-V4.1 4-GPU DP4-EP4 configuration (`40` decoder layers,
    /// `384` routed experts = `96`/rank, `K` shadow slots/rank).
    #[must_use]
    pub(crate) fn dsv41_dp4_ep4(shadow_slots_per_rank: usize) -> Self {
        Self {
            num_layers: 40,
            world_size: 4,
            local_experts: 96,
            shadow_slots_per_rank,
            expert_layout: EpExpertLayout::Interleaved,
            ewma_alpha: 0.30,
            min_relative_gain: 0.15,
            min_remote_share: 0.005,
            cooldown_windows: 2,
            max_swaps_per_refresh: 4,
            min_bank_remote_tokens: 0,
            expert_bytes: DSV41_EXPERT_MXFP4_BYTES,
            pcie_p2p_bandwidth_bps: DEFAULT_PCIE_P2P_BANDWIDTH_BPS,
        }
    }

    /// Tune swap-budget and minimum-observation guards for live online serving
    /// (`david/ember#2516`): parallel multi-rank PCIe copies sustain up to `8`
    /// experts/rank (~9 ms/refresh) so all `320` DSV4.1 slots converge within
    /// ~10 refreshes while never thrashing on low-token warmup banks.
    pub(crate) fn apply_online_adaptive_defaults(&mut self) {
        self.max_swaps_per_refresh = self.world_size.saturating_mul(8).clamp(8, 32);
        self.min_bank_remote_tokens = 512;
    }

    pub(crate) fn total_experts(&self) -> Result<usize> {
        self.world_size
            .checked_mul(self.local_experts)
            .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.num_layers >= 1, "num_layers must be >= 1");
        ensure!(self.world_size >= 2, "shadow EPLB requires world_size >= 2");
        ensure!(self.local_experts >= 1, "local_experts must be >= 1");
        let total = self.total_experts()?;
        let max_remote = total - self.local_experts;
        ensure!(
            self.shadow_slots_per_rank <= max_remote,
            "shadow_slots_per_rank ({}) exceeds remote experts ({max_remote})",
            self.shadow_slots_per_rank
        );
        ensure!(
            self.ewma_alpha.is_finite() && self.ewma_alpha > 0.0 && self.ewma_alpha <= 1.0,
            "ewma_alpha must be in (0.0, 1.0], got {}",
            self.ewma_alpha
        );
        ensure!(
            self.min_relative_gain.is_finite() && self.min_relative_gain >= 0.0,
            "min_relative_gain must be >= 0.0, got {}",
            self.min_relative_gain
        );
        ensure!(
            self.min_remote_share.is_finite()
                && self.min_remote_share >= 0.0
                && self.min_remote_share <= 1.0,
            "min_remote_share must be in [0.0, 1.0], got {}",
            self.min_remote_share
        );
        ensure!(self.expert_bytes > 0, "expert_bytes must be > 0");
        ensure!(
            self.pcie_p2p_bandwidth_bps > 0,
            "pcie_p2p_bandwidth_bps must be > 0"
        );
        Ok(())
    }

    /// Build a shadow EPLB configuration directly from a package's signed
    /// [`ParallelismContract`], returning `Ok(None)` when `--ep-shadow-experts`
    /// is disabled or the package is not DP-EP.
    pub(crate) fn from_parallelism(
        parallelism: &ParallelismContract,
        num_layers: usize,
        local_experts: usize,
    ) -> Result<Option<Self>> {
        let Some(shadow) = parallelism.ep_shadow else {
            return Ok(None);
        };
        if !parallelism.is_dp_ep() {
            return Ok(None);
        }
        let cfg = Self {
            world_size: parallelism.ep_world_size,
            num_layers,
            local_experts,
            shadow_slots_per_rank: shadow.experts_per_rank,
            expert_layout: parallelism.ep_expert_layout,
            ..Self::dsv41_dp4_ep4(shadow.experts_per_rank)
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Estimated PCIe P2P transfer duration in microseconds for one expert.
    #[must_use]
    pub(crate) fn estimated_swap_us(&self) -> u64 {
        let num = u128::from(self.expert_bytes).saturating_mul(1_000_000);
        let den = u128::from(self.pcie_p2p_bandwidth_bps.max(1));
        u64::try_from(num.div_ceil(den)).unwrap_or(u64::MAX)
    }
}

/// Device VA span for one contiguous per-expert weight/scale plane (e.g.
/// `w13_weight`, `w13_scale`, `w2_weight`, `w2_scale`, or global scales).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShadowExpertPlaneSpan {
    pub(crate) base_va: u64,
    pub(crate) expert_stride_bytes: usize,
    /// Total addressable expert rows in this plane (`>= local_experts + K`).
    pub(crate) num_slots: usize,
}

impl ShadowExpertPlaneSpan {
    /// Resolve the device VA of `expert_slot`, failing closed on overflow or OOB.
    pub(crate) fn slot_va(&self, expert_slot: usize) -> Result<u64> {
        ensure!(
            self.base_va != 0,
            "shadow expert plane base_va must be non-zero"
        );
        ensure!(
            self.expert_stride_bytes > 0,
            "shadow expert plane stride must be > 0"
        );
        ensure!(
            expert_slot < self.num_slots,
            "expert_slot {expert_slot} out of bounds for plane num_slots={}",
            self.num_slots
        );
        let off = (expert_slot as u64)
            .checked_mul(self.expert_stride_bytes as u64)
            .ok_or_else(|| anyhow::anyhow!("shadow plane slot offset overflow"))?;
        let va = self
            .base_va
            .checked_add(off)
            .ok_or_else(|| anyhow::anyhow!("shadow plane VA overflow"))?;
        ensure!(
            va.checked_add(self.expert_stride_bytes as u64).is_some(),
            "shadow plane slot end VA overflow"
        );
        Ok(va)
    }
}

/// Per-`(layer, rank)` CUDA device binding for online shadow weight P2P copies
/// and `int32[total_experts]` redirect-table uploads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowLayerRankBinding {
    pub(crate) layer: usize,
    pub(crate) rank: usize,
    pub(crate) ctx: u64,
    pub(crate) stream: u64,
    pub(crate) planes: Vec<ShadowExpertPlaneSpan>,
    pub(crate) shadow_table_va: u64,
    pub(crate) shadow_table_bytes: usize,
}

/// Validated `(layer, rank)` device memory registry backing [`CudaShadowP2pBackend`].
#[derive(Debug, Clone)]
pub(crate) struct ShadowRankMemoryTable {
    world_size: usize,
    num_layers: usize,
    total_experts: usize,
    min_slots: usize,
    /// Flat `[layer * world_size + rank]` bindings.
    bindings: Vec<ShadowLayerRankBinding>,
}

impl ShadowRankMemoryTable {
    /// Construct and validate a complete `(num_layers × world_size)` binding table.
    pub(crate) fn new(
        cfg: &ShadowEplbConfig,
        mut entries: Vec<ShadowLayerRankBinding>,
    ) -> Result<Self> {
        cfg.validate()?;
        let total_experts = cfg.total_experts()?;
        let min_slots = cfg
            .local_experts
            .checked_add(cfg.shadow_slots_per_rank)
            .ok_or_else(|| anyhow::anyhow!("local_experts + shadow_slots_per_rank overflow"))?;
        let min_table_bytes = total_experts
            .checked_mul(SHADOW_TABLE_ENTRY_BYTES)
            .ok_or_else(|| anyhow::anyhow!("shadow table byte size overflow"))?;
        let expected = cfg
            .num_layers
            .checked_mul(cfg.world_size)
            .ok_or_else(|| anyhow::anyhow!("num_layers * world_size overflow"))?;
        ensure!(
            entries.len() == expected,
            "ShadowRankMemoryTable expected {expected} bindings ({} layers × {} ranks), got {}",
            cfg.num_layers,
            cfg.world_size,
            entries.len()
        );
        entries.sort_by_key(|b| (b.layer, b.rank));

        let mut expected_strides: Vec<Option<Vec<usize>>> = vec![None; cfg.num_layers];
        for (flat_idx, binding) in entries.iter().enumerate() {
            let exp_layer = flat_idx / cfg.world_size;
            let exp_rank = flat_idx % cfg.world_size;
            ensure!(
                binding.layer == exp_layer && binding.rank == exp_rank,
                "ShadowRankMemoryTable missing or duplicate binding at (layer={exp_layer}, rank={exp_rank}); found ({}, {})",
                binding.layer,
                binding.rank
            );
            ensure!(
                !binding.planes.is_empty(),
                "binding ({}, {}) must declare at least one expert weight plane",
                binding.layer,
                binding.rank
            );
            ensure!(
                binding.shadow_table_va != 0,
                "binding ({}, {}) shadow_table_va must be non-zero",
                binding.layer,
                binding.rank
            );
            ensure!(
                binding.shadow_table_bytes >= min_table_bytes,
                "binding ({}, {}) shadow_table_bytes {} < required {min_table_bytes}",
                binding.layer,
                binding.rank,
                binding.shadow_table_bytes
            );
            ensure!(
                binding
                    .shadow_table_va
                    .checked_add(binding.shadow_table_bytes as u64)
                    .is_some(),
                "binding ({}, {}) shadow_table_va + bytes overflows u64",
                binding.layer,
                binding.rank
            );
            let mut strides = Vec::with_capacity(binding.planes.len());
            for plane in &binding.planes {
                ensure!(
                    plane.num_slots >= min_slots,
                    "binding ({}, {}) plane num_slots {} < required {min_slots}",
                    binding.layer,
                    binding.rank,
                    plane.num_slots
                );
                // Validate extremal slot VAs at registration time.
                let _ = plane.slot_va(0)?;
                let _ = plane.slot_va(plane.num_slots - 1)?;
                strides.push(plane.expert_stride_bytes);
            }
            if let Some(ref exp) = expected_strides[binding.layer] {
                ensure!(
                    exp == &strides,
                    "layer {} plane stride mismatch on rank {}: expected {exp:?}, got {strides:?}",
                    binding.layer,
                    binding.rank
                );
            } else {
                expected_strides[binding.layer] = Some(strides);
            }
        }

        Ok(Self {
            world_size: cfg.world_size,
            num_layers: cfg.num_layers,
            total_experts,
            min_slots,
            bindings: entries,
        })
    }

    pub(crate) fn binding(&self, layer: usize, rank: usize) -> Result<&ShadowLayerRankBinding> {
        ensure!(
            layer < self.num_layers,
            "layer {layer} out of bounds (num_layers={})",
            self.num_layers
        );
        ensure!(
            rank < self.world_size,
            "rank {rank} out of bounds (world_size={})",
            self.world_size
        );
        Ok(&self.bindings[layer * self.world_size + rank])
    }

    /// Resolve every `(dst_va, dst_ctx, src_va, src_ctx, bytes)` plane transfer
    /// required to copy `swap` across PCIe P2P.
    pub(crate) fn resolve_swap_planes(
        &self,
        swap: &ShadowExpertSwap,
    ) -> Result<Vec<(u64, u64, u64, u64, usize)>> {
        ensure!(
            swap.src_rank != swap.dst_rank,
            "self-copy swap on rank {} is invalid",
            swap.src_rank
        );
        let src = self.binding(swap.layer, swap.src_rank)?;
        let dst = self.binding(swap.layer, swap.dst_rank)?;
        ensure!(
            src.planes.len() == dst.planes.len(),
            "plane count mismatch between rank {} and rank {} on layer {}",
            swap.src_rank,
            swap.dst_rank,
            swap.layer
        );
        let mut ops = Vec::with_capacity(src.planes.len());
        for (sp, dp) in src.planes.iter().zip(dst.planes.iter()) {
            ensure!(
                sp.expert_stride_bytes == dp.expert_stride_bytes,
                "plane stride mismatch ({} vs {}) on layer {}",
                sp.expert_stride_bytes,
                dp.expert_stride_bytes,
                swap.layer
            );
            let src_va = sp.slot_va(swap.src_native_slot)?;
            let dst_va = dp.slot_va(swap.dst_local_moe_slot)?;
            ops.push((dst_va, dst.ctx, src_va, src.ctx, sp.expert_stride_bytes));
        }
        Ok(ops)
    }

    #[must_use]
    pub(crate) const fn min_slots(&self) -> usize {
        self.min_slots
    }

    #[must_use]
    pub(crate) const fn total_experts(&self) -> usize {
        self.total_experts
    }

    #[must_use]
    pub(crate) const fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[must_use]
    pub(crate) const fn world_size(&self) -> usize {
        self.world_size
    }

    #[must_use]
    pub(crate) fn planes_per_layer(&self) -> usize {
        self.bindings.first().map_or(0, |b| b.planes.len())
    }

    #[must_use]
    pub(crate) fn bytes_per_expert_layer(&self) -> u64 {
        self.bindings.first().map_or(0, |b| {
            b.planes.iter().fold(0u64, |acc, p| {
                acc.saturating_add(p.expert_stride_bytes as u64)
            })
        })
    }
}

/// Outcome of scanning one rank's signed [`LoadPlan::allocations`] for
/// `--ep-shadow-experts` per-layer redirect tables and fixed-stride expert
/// weight planes (`up-hyperflare-recipes#200`, `Refs #2334`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ShadowRankDiscovery {
    /// All discovered MoE layers expose both `shadow_local_expert_id` and
    /// uniform-stride per-expert planes (`bytes % (local_experts + K) == 0`),
    /// ready for online P2P adaptive shadow EPLB.
    AdaptiveReady(ShadowRankRegistration),
    /// The package declares `ep_shadow` (static export-time shadow slots remain
    /// active inside captured CUDA graphs), but online P2P swapping is safely
    /// disabled for a concrete structural reason (e.g., variable-stride CSF
    /// payloads or unnamed allocations).
    StaticOnly(String),
}

/// One rank's discovered shadow-expert device memory bindings and optional
/// export-time initial slot residency decoded from device memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowRankRegistration {
    pub(crate) rank: usize,
    pub(crate) world_size: usize,
    pub(crate) total_experts: usize,
    pub(crate) local_experts: usize,
    pub(crate) shadow_slots_per_rank: usize,
    /// Original model layer indices corresponding to dense MoE indices `0..bindings.len()`.
    pub(crate) model_layer_ids: Vec<usize>,
    pub(crate) planes_per_layer: usize,
    pub(crate) bytes_per_expert_layer: u64,
    pub(crate) bindings: Vec<ShadowLayerRankBinding>,
    /// Optional per-MoE-layer initial resident shadow slots read from device
    /// `shadow_local_expert_id` tables at boot (`len == bindings.len()`).
    pub(crate) initial_slots: Option<Vec<Vec<Option<u32>>>>,
}

/// Point-in-time shadow EPLB status snapshot surfaced in boot logs and `/health`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowEplbHealthSnapshot {
    pub(crate) mode: EpShadowMode,
    pub(crate) selection: Option<EpShadowSelection>,
    pub(crate) adaptive_ready: bool,
    pub(crate) num_layers: usize,
    pub(crate) world_size: usize,
    pub(crate) local_experts: usize,
    pub(crate) shadow_slots_per_rank: usize,
    pub(crate) planes_per_layer: usize,
    pub(crate) bytes_per_expert_layer: u64,
    pub(crate) shadow_vram_bytes_per_rank: u64,
    pub(crate) populated_slots: usize,
    pub(crate) total_slots: usize,
    pub(crate) refresh_epoch: u64,
    pub(crate) total_swaps_applied: u64,
    pub(crate) total_swap_p2p_bytes: u64,
    pub(crate) static_only_reason: Option<String>,
    pub(crate) routing: ShadowRoutingSummary,
    /// Optimal elastic per-layer slot allocation `K_l ∈ [0, 16]` for the
    /// package's active `shadow_slots_per_rank` budget (empty before traffic).
    pub(crate) elastic_active_k_layer_alloc: Vec<u8>,
}

impl ShadowEplbHealthSnapshot {
    #[must_use]
    pub(crate) fn to_json(&self) -> Value {
        serde_json::json!({
            "mode": self.mode.as_str(),
            "selection": self.selection.map(EpShadowSelection::as_str),
            "adaptive_ready": self.adaptive_ready,
            "num_layers": self.num_layers,
            "world_size": self.world_size,
            "local_experts": self.local_experts,
            "shadow_slots_per_rank": self.shadow_slots_per_rank,
            "planes_per_layer": self.planes_per_layer,
            "bytes_per_expert_layer": self.bytes_per_expert_layer,
            "shadow_vram_bytes_per_rank": self.shadow_vram_bytes_per_rank,
            "populated_slots": self.populated_slots,
            "total_slots": self.total_slots,
            "refresh_epoch": self.refresh_epoch,
            "total_swaps_applied": self.total_swaps_applied,
            "total_swap_p2p_bytes": self.total_swap_p2p_bytes,
            "static_only_reason": self.static_only_reason,
            "routing": self.routing.to_json_with_alloc(&self.elastic_active_k_layer_alloc),
        })
    }
}

/// Parse a `declare_weights` allocation name matching
/// `weights.layers[{L}].experts.<suffix>`.
fn parse_shadow_layer_allocation_name(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("weights.layers[")?;
    let close = rest.find("].experts.")?;
    let layer = rest[..close].parse::<usize>().ok()?;
    let suffix = &rest[close + "].experts.".len()..];
    Some((layer, suffix))
}

/// Extract `(model_layer -> (va, size))` tables and `(model_layer -> Vec<(field, va, size)>)`
/// expert weight/scale planes from either named `LoadPlan::allocations` (legacy formats 4/6)
/// or Payload-2 `RankTensorView` prepared-weight entries resolved against `LoadPlan::allocations`.
fn collect_named_shadow_tensors<'a>(
    plan: &'a LoadPlan,
    tensors: Option<&'a [RankTensorView]>,
) -> Result<(
    BTreeMap<usize, (u64, usize)>,
    BTreeMap<usize, Vec<(&'a str, u64, usize)>>,
    Option<String>,
)> {
    let mut tables_by_layer: BTreeMap<usize, (u64, usize)> = BTreeMap::new();
    let mut planes_by_layer: BTreeMap<usize, Vec<(&'a str, u64, usize)>> = BTreeMap::new();

    for alloc in &plan.allocations {
        if alloc.memory != ember_core::manifest::Memory::Device {
            continue;
        }
        let Some((model_layer, suffix)) = parse_shadow_layer_allocation_name(&alloc.name) else {
            continue;
        };
        if suffix == "shadow_local_expert_id" {
            let size = usize::try_from(alloc.size).map_err(|_| {
                anyhow::anyhow!(
                    "shadow_local_expert_id size {} overflows usize on layer {model_layer}",
                    alloc.size
                )
            })?;
            ensure!(
                alloc.va != 0
                    && size >= SHADOW_TABLE_ENTRY_BYTES
                    && size.is_multiple_of(SHADOW_TABLE_ENTRY_BYTES),
                "invalid shadow_local_expert_id allocation on layer {model_layer} (va={:#x}, size={size})",
                alloc.va
            );
            ensure!(
                tables_by_layer
                    .insert(model_layer, (alloc.va, size))
                    .is_none(),
                "duplicate shadow_local_expert_id allocation for layer {model_layer}"
            );
            continue;
        }
        let Some(field) = suffix.strip_prefix("experts.") else {
            continue;
        };
        if super::shadow_probe::is_unsupported_variable_stride_plane(field) {
            return Ok((
                tables_by_layer,
                planes_by_layer,
                Some(format!(
                    "variable-stride/compressed expert payload '{field}' on layer {model_layer}"
                )),
            ));
        }
        if field.ends_with("_stream") || field.ends_with("_dummy") {
            continue;
        }
        if alloc.va == 0 || alloc.size == 0 {
            return Ok((
                tables_by_layer,
                planes_by_layer,
                Some(format!(
                    "layer {model_layer} expert plane '{field}' is unmapped or empty (va={:#x}, size={})",
                    alloc.va, alloc.size
                )),
            ));
        }
        let size = usize::try_from(alloc.size).map_err(|_| {
            anyhow::anyhow!(
                "expert plane '{field}' size {} overflows usize on layer {model_layer}",
                alloc.size
            )
        })?;
        planes_by_layer
            .entry(model_layer)
            .or_default()
            .push((field, alloc.va, size));
    }

    // Payload-2 packages map opaque VMM slabs (`device-0001`, ...) in `LoadPlan::allocations`
    // and carry semantic tensor paths in `RankPlan.tensors` (`PreparedWeightCatalog`).
    if tables_by_layer.is_empty() {
        if let Some(views) = tensors {
            let mut dev_allocs: HashMap<&str, (u64, u64)> =
                HashMap::with_capacity(plan.allocations.len());
            for alloc in &plan.allocations {
                if alloc.memory == ember_core::manifest::Memory::Device && alloc.va != 0 {
                    dev_allocs.insert(alloc.name.as_str(), (alloc.va, alloc.size));
                }
            }
            for view in views {
                let Some((model_layer, suffix)) = parse_shadow_layer_allocation_name(&view.name)
                else {
                    continue;
                };
                let TensorStorage::Allocation { allocation, offset } = &view.storage else {
                    continue;
                };
                let Some(&(alloc_va, alloc_size)) = dev_allocs.get(allocation.as_str()) else {
                    continue;
                };
                let Some(end_off) = offset.checked_add(view.bytes) else {
                    continue;
                };
                if end_off > alloc_size {
                    continue;
                }
                let Some(va) = alloc_va.checked_add(*offset) else {
                    continue;
                };
                if suffix == "shadow_local_expert_id" {
                    let size = usize::try_from(view.bytes).map_err(|_| {
                        anyhow::anyhow!(
                            "shadow_local_expert_id size {} overflows usize on layer {model_layer}",
                            view.bytes
                        )
                    })?;
                    ensure!(
                        va != 0
                            && size >= SHADOW_TABLE_ENTRY_BYTES
                            && size.is_multiple_of(SHADOW_TABLE_ENTRY_BYTES),
                        "invalid shadow_local_expert_id tensor view on layer {model_layer} (va={va:#x}, size={size})"
                    );
                    ensure!(
                        tables_by_layer.insert(model_layer, (va, size)).is_none(),
                        "duplicate shadow_local_expert_id tensor view for layer {model_layer}"
                    );
                    continue;
                }
                let Some(field) = suffix.strip_prefix("experts.") else {
                    continue;
                };
                if field.contains("csf_payload") || field.contains("expert_base") {
                    return Ok((
                        tables_by_layer,
                        planes_by_layer,
                        Some(format!(
                            "variable-stride CSF expert payload '{field}' on layer {model_layer}"
                        )),
                    ));
                }
                if field.ends_with("_stream") || field.ends_with("_dummy") {
                    continue;
                }
                if va == 0 || view.bytes == 0 {
                    return Ok((
                        tables_by_layer,
                        planes_by_layer,
                        Some(format!(
                            "layer {model_layer} expert plane '{field}' is unmapped or empty (va={va:#x}, size={})",
                            view.bytes
                        )),
                    ));
                }
                let size = usize::try_from(view.bytes).map_err(|_| {
                    anyhow::anyhow!(
                        "expert plane '{field}' size {} overflows usize on layer {model_layer}",
                        view.bytes
                    )
                })?;
                planes_by_layer
                    .entry(model_layer)
                    .or_default()
                    .push((field, va, size));
            }
        }
    }

    Ok((tables_by_layer, planes_by_layer, None))
}

/// Extract per-layer [`ShadowTableLocation`] descriptors from a [`ShadowRankRegistration`].
#[must_use]
pub(crate) fn shadow_tables_from_registration(
    reg: &ShadowRankRegistration,
) -> Vec<ShadowTableLocation> {
    reg.bindings
        .iter()
        .zip(&reg.model_layer_ids)
        .map(|(b, &model_layer)| ShadowTableLocation {
            model_layer,
            dense_layer: b.layer,
            table_va: b.shadow_table_va,
            table_bytes: b.shadow_table_bytes,
        })
        .collect()
}

/// Discover only the `shadow_local_expert_id` device tables from named `LoadPlan`
/// allocations or Payload-2 `RankTensorView`s, even if per-expert weight planes
/// are variable-stride CSF or omitted.
pub(crate) fn discover_shadow_tables_named(
    plan: &LoadPlan,
    tensors: Option<&[RankTensorView]>,
) -> Result<Vec<ShadowTableLocation>> {
    let (tables_by_layer, _, _) = collect_named_shadow_tensors(plan, tensors)?;
    let Some(&(_, first_bytes)) = tables_by_layer.values().next() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(tables_by_layer.len());
    for (dense_layer, (&model_layer, &(table_va, table_bytes))) in
        tables_by_layer.iter().enumerate()
    {
        ensure!(
            table_bytes == first_bytes,
            "layer {model_layer} shadow_local_expert_id size ({table_bytes} B) differs from earlier layer ({first_bytes} B)"
        );
        out.push(ShadowTableLocation {
            model_layer,
            dense_layer,
            table_va,
            table_bytes,
        });
    }
    Ok(out)
}

/// Zero every discovered `shadow_local_expert_id` table on device to `-1i32`
/// (`0xFF` bytes) for `--ep-shadow=off` causal A/B runs, then synchronize stream 0
/// so all writes are HBM-visible before any graph runs.
pub(crate) fn disable_shadow_tables_on_device(
    cuda: &Cuda,
    tables: &[ShadowTableLocation],
) -> Result<usize> {
    ensure!(
        !tables.is_empty(),
        "cannot disable shadow experts: zero shadow_local_expert_id device tables discovered"
    );
    for t in tables {
        ensure!(
            t.table_va != 0
                && t.table_bytes >= SHADOW_TABLE_ENTRY_BYTES
                && t.table_bytes.is_multiple_of(SHADOW_TABLE_ENTRY_BYTES),
            "invalid shadow table on layer {} (va={:#x}, size={})",
            t.model_layer,
            t.table_va,
            t.table_bytes
        );
        // Two's-complement `-1i32` is `0xFFFF_FFFF` -> every byte is `0xFF`.
        cuda.memset_d8(t.table_va, 0xFF, t.table_bytes)?;
    }
    cuda.stream_sync(0)?;
    Ok(tables.len())
}

/// Discover rank-local `shadow_local_expert_id` tables and uniform-stride
/// per-expert weight/scale/alpha planes from one rank's signed [`LoadPlan`]
/// and optional Payload-2 [`RankTensorView`] catalog.
///
/// Fails closed to [`ShadowRankDiscovery::StaticOnly`] whenever the package
/// lacks named shadow allocations/views or uses variable-stride CSF payloads
/// (`*_csf_payload` / `*_expert_base*`), leaving static export-time shadow
/// slots untouched inside captured graphs.
pub(crate) fn discover_shadow_rank_bindings(
    plan: &LoadPlan,
    tensors: Option<&[RankTensorView]>,
    rank: usize,
    world_size: usize,
    ctx: u64,
    stream: u64,
    ep_shadow: EpShadowContract,
) -> Result<ShadowRankDiscovery> {
    ensure!(world_size >= 1, "world_size must be >= 1, got {world_size}");
    ensure!(
        rank < world_size,
        "rank {rank} out of bounds for world_size {world_size}"
    );
    let shadow_k = ep_shadow.experts_per_rank;
    ensure!(shadow_k >= 1, "ep_shadow.experts_per_rank must be >= 1");

    let (tables_by_layer, mut planes_by_layer, early_static_reason) =
        collect_named_shadow_tensors(plan, tensors)?;
    if let Some(reason) = early_static_reason {
        return Ok(ShadowRankDiscovery::StaticOnly(reason));
    }

    if tables_by_layer.is_empty() {
        return Ok(ShadowRankDiscovery::StaticOnly(
            if tensors.is_some() {
                "no named shadow_local_expert_id entries in LoadPlan or PreparedWeightCatalog"
            } else {
                "no named shadow_local_expert_id allocations in LoadPlan"
            }
            .into(),
        ));
    }

    let first_table_bytes = tables_by_layer
        .values()
        .next()
        .expect("non-empty checked above")
        .1;
    let total_experts = first_table_bytes / SHADOW_TABLE_ENTRY_BYTES;
    if total_experts == 0 || !total_experts.is_multiple_of(world_size) {
        return Ok(ShadowRankDiscovery::StaticOnly(format!(
            "shadow_local_expert_id total_experts ({total_experts}) not divisible by world_size ({world_size})"
        )));
    }
    let local_experts = total_experts / world_size;
    let total_local_slots = local_experts
        .checked_add(shadow_k)
        .ok_or_else(|| anyhow::anyhow!("local_experts + shadow_k overflow"))?;

    let mut model_layer_ids = Vec::with_capacity(tables_by_layer.len());
    let mut bindings = Vec::with_capacity(tables_by_layer.len());
    let mut expected_planes: Option<(usize, u64, Vec<(&str, usize)>)> = None;
    let mut all_va_ranges: Vec<(u64, u64, usize, &str)> = Vec::new();

    for (dense_layer, (&model_layer, &(table_va, table_bytes))) in
        tables_by_layer.iter().enumerate()
    {
        if table_bytes != first_table_bytes {
            return Ok(ShadowRankDiscovery::StaticOnly(format!(
                "layer {model_layer} shadow_local_expert_id size ({table_bytes} B) differs from layer 0 ({first_table_bytes} B)"
            )));
        }
        let Some(table_end) = table_va.checked_add(table_bytes as u64) else {
            return Ok(ShadowRankDiscovery::StaticOnly(format!(
                "layer {model_layer} shadow_local_expert_id VA range overflows u64"
            )));
        };
        all_va_ranges.push((table_va, table_end, model_layer, "shadow_local_expert_id"));
        let Some(mut raw_planes) = planes_by_layer.remove(&model_layer) else {
            return Ok(ShadowRankDiscovery::StaticOnly(format!(
                "layer {model_layer} has shadow_local_expert_id but no fixed-stride expert planes"
            )));
        };
        raw_planes.sort_unstable_by_key(|(field, _, _)| *field);

        let mut seen_va_size: Vec<(u64, usize)> = Vec::with_capacity(raw_planes.len());
        let mut spans = Vec::with_capacity(raw_planes.len());
        let mut leaf_strides: Vec<(&str, usize)> = Vec::with_capacity(raw_planes.len());
        let mut layer_expert_bytes = 0u64;
        for (field, va, size) in raw_planes {
            // `b12x` aliases `a2_gscale = a1_gscale` to the exact same storage slice;
            // deduplicate exact `(va, size)` aliases so VRAM is not double-counted
            // and P2P swaps copy each distinct device plane once.
            if seen_va_size.contains(&(va, size)) {
                continue;
            }
            seen_va_size.push((va, size));
            // Shared scalar `*_gscale` (4 B f32 shared across all experts) has no
            // expert dimension and requires no per-expert P2P copy.
            if size == 4 && total_local_slots > 1 && field.ends_with("gscale") {
                continue;
            }
            if !size.is_multiple_of(total_local_slots) {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} plane '{field}' ({size} B) not divisible by local+shadow slots ({total_local_slots})"
                )));
            }
            let stride = size / total_local_slots;
            if stride == 0 {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} plane '{field}' has zero stride"
                )));
            }
            let Some(plane_end) = va.checked_add(size as u64) else {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} plane '{field}' VA range overflows u64"
                )));
            };
            all_va_ranges.push((va, plane_end, model_layer, field));
            leaf_strides.push((super::shadow_probe::plane_leaf_name(field), stride));
            layer_expert_bytes = layer_expert_bytes.saturating_add(stride as u64);
            spans.push(ShadowExpertPlaneSpan {
                base_va: va,
                expert_stride_bytes: stride,
                num_slots: total_local_slots,
            });
        }
        if spans.is_empty() {
            return Ok(ShadowRankDiscovery::StaticOnly(format!(
                "layer {model_layer} has zero discovered expert weight planes"
            )));
        }
        if let Some(reason) =
            super::shadow_probe::validate_shadow_layer_planes(model_layer, &leaf_strides)
        {
            return Ok(ShadowRankDiscovery::StaticOnly(reason));
        }
        leaf_strides.sort_unstable();
        match &expected_planes {
            None => expected_planes = Some((spans.len(), layer_expert_bytes, leaf_strides)),
            Some((n, bytes, sig))
                if *n != spans.len() || *bytes != layer_expert_bytes || *sig != leaf_strides =>
            {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} expert plane geometry ({} planes, {layer_expert_bytes} B) differs from earlier layer ({n} planes, {bytes} B)",
                    spans.len()
                )));
            }
            Some(_) => {}
        }
        model_layer_ids.push(model_layer);
        bindings.push(ShadowLayerRankBinding {
            layer: dense_layer,
            rank,
            ctx,
            stream,
            planes: spans,
            shadow_table_va: table_va,
            shadow_table_bytes: table_bytes,
        });
    }

    if let Some(reason) =
        super::shadow_probe::validate_disjoint_shadow_va_ranges(&mut all_va_ranges)
    {
        return Ok(ShadowRankDiscovery::StaticOnly(reason));
    }

    let (planes_per_layer, bytes_per_expert_layer, _) =
        expected_planes.unwrap_or((0, 0, Vec::new()));
    Ok(ShadowRankDiscovery::AdaptiveReady(ShadowRankRegistration {
        rank,
        world_size,
        total_experts,
        local_experts,
        shadow_slots_per_rank: shadow_k,
        model_layer_ids,
        planes_per_layer,
        bytes_per_expert_layer,
        bindings,
        initial_slots: None,
    }))
}

/// Convenience wrapper for legacy `LoadPlan`-only shadow binding discovery.
pub(crate) fn discover_shadow_rank_bindings_from_plan(
    plan: &LoadPlan,
    rank: usize,
    world_size: usize,
    ctx: u64,
    stream: u64,
    ep_shadow: EpShadowContract,
) -> Result<ShadowRankDiscovery> {
    discover_shadow_rank_bindings(plan, None, rank, world_size, ctx, stream, ep_shadow)
}

/// Read and decode boot-time `shadow_local_expert_id` tables from device memory
/// through [`crate::session::readback::Device`] for an arbitrary list of
/// [`ShadowTableLocation`] descriptors (used by both `AdaptiveReady` and
/// graph-derived fallback table discovery).
pub(crate) fn read_shadow_slots_from_tables(
    readback: crate::session::readback::Device<'_>,
    tables: &[ShadowTableLocation],
    rank: usize,
    world_size: usize,
    local_experts: usize,
    shadow_slots: usize,
    expert_layout: EpExpertLayout,
) -> Result<Vec<Vec<Option<u32>>>> {
    let total_experts = world_size
        .checked_mul(local_experts)
        .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))?;
    let table_bytes = total_experts
        .checked_mul(SHADOW_TABLE_ENTRY_BYTES)
        .ok_or_else(|| anyhow::anyhow!("shadow_local_expert_id byte length overflow"))?;
    let mut raw = vec![0u8; table_bytes];
    let mut table = Vec::with_capacity(total_experts);
    let mut per_layer = Vec::with_capacity(tables.len());
    for loc in tables {
        ensure!(
            loc.table_bytes == table_bytes,
            "layer {} shadow_local_expert_id size ({} B) != expected {table_bytes} B",
            loc.model_layer,
            loc.table_bytes
        );
        readback.read(
            crate::session::readback::Site::SchedulerBytes,
            &mut raw,
            loc.table_va,
        )?;
        table.clear();
        for chunk in raw.chunks_exact(SHADOW_TABLE_ENTRY_BYTES) {
            table.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let slots = decode_shadow_expert_slots(
            &table,
            rank,
            world_size,
            local_experts,
            shadow_slots,
            expert_layout,
        )?;
        per_layer.push(slots);
    }
    Ok(per_layer)
}

/// Read this rank's boot-time `shadow_local_expert_id` tables from device
/// memory through [`crate::session::readback::Device`] (`Witness::Agree`
/// settled copy) and decode them into per-MoE-layer initial slot vectors so
/// [`ShadowEplbController`] starts in exact parity with export-time VRAM
/// residency.
pub(crate) fn read_initial_shadow_slots_from_readback(
    readback: crate::session::readback::Device<'_>,
    reg: &ShadowRankRegistration,
    expert_layout: EpExpertLayout,
) -> Result<Vec<Vec<Option<u32>>>> {
    let table_bytes = reg
        .total_experts
        .checked_mul(SHADOW_TABLE_ENTRY_BYTES)
        .ok_or_else(|| anyhow::anyhow!("shadow_local_expert_id byte length overflow"))?;
    let mut raw = vec![0u8; table_bytes];
    let mut table = Vec::with_capacity(reg.total_experts);
    let mut per_layer = Vec::with_capacity(reg.bindings.len());
    for binding in &reg.bindings {
        readback.read(
            crate::session::readback::Site::SchedulerBytes,
            &mut raw,
            binding.shadow_table_va,
        )?;
        table.clear();
        for chunk in raw.chunks_exact(SHADOW_TABLE_ENTRY_BYTES) {
            table.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let slots = decode_shadow_expert_slots(
            &table,
            reg.rank,
            reg.world_size,
            reg.local_experts,
            reg.shadow_slots_per_rank,
            expert_layout,
        )?;
        per_layer.push(slots);
    }
    Ok(per_layer)
}

/// Production zero-`unsafe` [`ShadowP2pBackend`] delegating through
/// [`ember_cuda::Cuda`] (`copy_peer_async`, `copy_htod_async`, `stream_sync`).
pub(crate) struct CudaShadowP2pBackend<'a> {
    memory: &'a ShadowRankMemoryTable,
    /// Per-rank CUDA driver handles (`len == world_size`).
    ranks: Vec<&'a Cuda>,
    /// Tracks `(rank, stream)` pairs with in-flight async P2P copies awaiting sync.
    dirty_streams: Vec<(usize, u64)>,
}

fn validate_cuda_rank_contexts(
    memory: &ShadowRankMemoryTable,
    rank_contexts: &[u64],
) -> Result<()> {
    ensure!(
        rank_contexts.len() == memory.world_size,
        "CudaShadowP2pBackend expected {} rank handles, got {}",
        memory.world_size,
        rank_contexts.len()
    );
    for (rank, &ctx) in rank_contexts.iter().enumerate() {
        if ctx != 0 {
            for layer in 0..memory.num_layers {
                let binding = memory.binding(layer, rank)?;
                ensure!(
                    binding.ctx == ctx,
                    "CudaShadowP2pBackend rank {rank} layer {layer} context {:#x} != handle {ctx:#x}",
                    binding.ctx
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn encode_shadow_table_upload(
    memory: &ShadowRankMemoryTable,
    layer: usize,
    rank: usize,
    shadow_local_expert_id: &[i32],
) -> Result<(u64, u64, Vec<u8>)> {
    ensure!(
        shadow_local_expert_id.len() == memory.total_experts,
        "shadow_local_expert_id len {} != total_experts {}",
        shadow_local_expert_id.len(),
        memory.total_experts
    );
    let binding = memory.binding(layer, rank)?;
    let mut bytes = Vec::with_capacity(shadow_local_expert_id.len() * SHADOW_TABLE_ENTRY_BYTES);
    for &id in shadow_local_expert_id {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    ensure!(
        bytes.len() <= binding.shadow_table_bytes,
        "encoded shadow table ({} B) exceeds device allocation ({} B)",
        bytes.len(),
        binding.shadow_table_bytes
    );
    Ok((binding.stream, binding.shadow_table_va, bytes))
}

impl<'a> CudaShadowP2pBackend<'a> {
    pub(crate) fn new(memory: &'a ShadowRankMemoryTable, ranks: Vec<&'a Cuda>) -> Result<Self> {
        let rank_contexts: Vec<u64> = ranks.iter().map(|cuda| cuda.context_handle()).collect();
        validate_cuda_rank_contexts(memory, &rank_contexts)?;
        Ok(Self {
            memory,
            ranks,
            dirty_streams: Vec::new(),
        })
    }
}

impl ShadowP2pBackend for CudaShadowP2pBackend<'_> {
    fn copy_expert_peer_async(&mut self, swap: &ShadowExpertSwap) -> Result<()> {
        let dst_binding = self.memory.binding(swap.layer, swap.dst_rank)?;
        let plane_ops = self.memory.resolve_swap_planes(swap)?;
        let dst_cuda = self.ranks[swap.dst_rank];
        // Record the destination stream before enqueuing any plane copy so a
        // partial multi-plane failure still synchronizes already-queued planes
        // during error drain (`#2379 rev 9363` NOTE 1).
        let key = (swap.dst_rank, dst_binding.stream);
        if !self.dirty_streams.contains(&key) {
            self.dirty_streams.push(key);
        }
        for (dst_va, dst_ctx, src_va, src_ctx, bytes) in plane_ops {
            dst_cuda.copy_peer_async(
                dst_binding.stream,
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes,
            )?;
        }
        Ok(())
    }

    fn sync_all_ranks(&mut self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, stream) in self.dirty_streams.drain(..) {
            if let Err(err) = self.ranks[rank].stream_sync(stream) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn upload_shadow_table(
        &mut self,
        layer: usize,
        rank: usize,
        shadow_local_expert_id: &[i32],
    ) -> Result<()> {
        let (stream, shadow_table_va, bytes) =
            encode_shadow_table_upload(self.memory, layer, rank, shadow_local_expert_id)?;
        let cuda = self.ranks[rank];
        // Synchronize prior stream work first, issue synchronous host-staging
        // `copy_htod` for the 1.5 KiB redirect table so host `bytes` can never
        // be dropped while an H2D copy reads it, and then fence legacy stream 0
        // (plus `stream` if distinct) so device DMA completion in HBM is
        // strictly visible before Phase-3/rollback returns (`#2393 rev 9394` NOTE 3).
        cuda.stream_sync(stream)?;
        cuda.copy_htod(shadow_table_va, &bytes)?;
        cuda.stream_sync(0)?;
        if stream != 0 {
            cuda.stream_sync(stream)?;
        }
        Ok(())
    }
}

/// Live telemetry snapshot for one `(layer, rank)` routing window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ShadowWindowMetrics {
    pub(crate) total_routed_tokens: u64,
    pub(crate) native_local_tokens: u64,
    pub(crate) remote_routed_tokens: u64,
    pub(crate) shadow_hit_tokens: u64,
    pub(crate) wire_remote_tokens: u64,
    /// Basis points (`0..=10_000`) of remote routed tokens deflected onto local
    /// shadow slots (avoiding both EP Dispatch and Combine PCIe transfers).
    pub(crate) remote_deflected_bps: u32,
}

/// One concrete PCIe P2P expert-weight swap targeting a local shadow slot.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShadowExpertSwap {
    pub(crate) layer: usize,
    pub(crate) dst_rank: usize,
    pub(crate) src_rank: usize,
    pub(crate) src_native_slot: usize,
    pub(crate) dst_shadow_slot: usize,
    /// Local MoE weight index (`local_experts + dst_shadow_slot`).
    pub(crate) dst_local_moe_slot: usize,
    pub(crate) global_expert_id: u32,
    pub(crate) evicted_global_expert_id: Option<u32>,
    pub(crate) candidate_ewma: f64,
    pub(crate) evicted_ewma: f64,
    pub(crate) marginal_ewma_gain: f64,
    pub(crate) transfer_bytes: u64,
    pub(crate) estimated_transfer_us: u64,
}

/// Phase-0b quiesce patch clearing only overwritten occupied shadow slots to `-1`
/// before Phase-1 P2P weight writes begin, plus exact pre-quiesce state for
/// clean rollback on any Phase-0b upload error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowQuiescePatch {
    pub(crate) layer: usize,
    pub(crate) rank: usize,
    pub(crate) prev_slots: Vec<Option<u32>>,
    pub(crate) prev_table: Vec<i32>,
    pub(crate) quiesced_slots: Vec<Option<u32>>,
    pub(crate) quiesced_table: Vec<i32>,
}

/// Updated `int32[total_experts]` device redirect table for one `(layer, rank)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowTablePatch {
    pub(crate) layer: usize,
    pub(crate) rank: usize,
    pub(crate) slots: Vec<Option<u32>>,
    pub(crate) shadow_local_expert_id: Vec<i32>,
}

/// Deterministic, wave-boundary refresh plan produced by
/// [`ShadowEplbController::plan_refresh`].
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ShadowRefreshPlan {
    pub(crate) epoch: u64,
    pub(crate) swaps: Vec<ShadowExpertSwap>,
    pub(crate) table_patches: Vec<ShadowTablePatch>,
    pub(crate) total_transfer_bytes: u64,
    pub(crate) total_estimated_transfer_us: u64,
}

impl ShadowRefreshPlan {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.swaps.is_empty()
    }
}

/// Telemetry receipt returned after [`ShadowEplbController::apply_refresh_plan`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShadowRefreshReceipt {
    pub(crate) epoch: u64,
    pub(crate) swaps_applied: usize,
    pub(crate) tables_uploaded: usize,
    pub(crate) total_transfer_bytes: u64,
    pub(crate) total_estimated_transfer_us: u64,
}

/// Transport abstraction for two-phase atomic shadow-expert weight refresh
/// (zero `unsafe` in the control plane; GPU implementations wrap
/// `cuMemcpyPeerAsync` + rank barrier + `cuMemcpyHtoDAsync`).
pub(crate) trait ShadowP2pBackend {
    /// Phase 1: copy one MXFP4 expert payload (`w13`, `w2`, block scales, and
    /// global scales) from `(swap.src_rank, swap.src_native_slot)` into
    /// `(swap.dst_rank, swap.dst_local_moe_slot)`.
    fn copy_expert_peer_async(&mut self, swap: &ShadowExpertSwap) -> Result<()>;

    /// Phase 2: synchronize all participating ranks so every Phase-1 P2P weight
    /// copy is HBM-visible before any redirect table points to it.
    fn sync_all_ranks(&mut self) -> Result<()>;

    /// Phase 3: upload the updated `int32[total_experts]` redirect table for
    /// `(layer, rank)`.
    fn upload_shadow_table(
        &mut self,
        layer: usize,
        rank: usize,
        shadow_local_expert_id: &[i32],
    ) -> Result<()>;
}

/// Bounded top-K unshadowed candidate ordered so `BinaryHeap::peek()` holds the
/// **worst** retained candidate (lowest EWMA, tie-break highest global expert ID).
#[derive(Clone, Copy)]
struct TopCandidate {
    score: f64,
    ge: u32,
}

impl PartialEq for TopCandidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.ge == other.ge
    }
}

impl Eq for TopCandidate {}

impl Ord for TopCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.ge.cmp(&other.ge))
    }
}

impl PartialOrd for TopCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Bounded global top-`max_swaps` proposal wrapper ordered so
/// `BinaryHeap::peek()` holds the **worst** retained swap (lowest marginal EWMA
/// gain, tie-break highest `(layer, dst_rank, dst_shadow_slot, global_expert_id)`).
struct ProposalHeapEntry {
    swap: ShadowExpertSwap,
}

impl PartialEq for ProposalHeapEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ProposalHeapEntry {}

impl Ord for ProposalHeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .swap
            .marginal_ewma_gain
            .total_cmp(&self.swap.marginal_ewma_gain)
            .then_with(|| self.swap.layer.cmp(&other.swap.layer))
            .then_with(|| self.swap.dst_rank.cmp(&other.swap.dst_rank))
            .then_with(|| self.swap.dst_shadow_slot.cmp(&other.swap.dst_shadow_slot))
            .then_with(|| self.swap.global_expert_id.cmp(&other.swap.global_expert_id))
    }
}

impl PartialOrd for ProposalHeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const EPLB_SCRATCH_RETAIN_CAP: usize = 256;

/// Reusable per-thread scratch eliminating per-bank heap allocations and full
/// sorts in [`ShadowEplbController::plan_refresh`].
struct ShadowPlanScratch {
    top_cands: BinaryHeap<TopCandidate>,
    unshadowed: Vec<(f64, u32)>,
    resident_order: Vec<(f64, usize, Option<u32>)>,
    proposal_heap: BinaryHeap<ProposalHeapEntry>,
}

impl ShadowPlanScratch {
    const fn new() -> Self {
        Self {
            top_cands: BinaryHeap::new(),
            unshadowed: Vec::new(),
            resident_order: Vec::new(),
            proposal_heap: BinaryHeap::new(),
        }
    }

    #[inline]
    fn trim(&mut self) {
        self.top_cands.clear();
        if self.top_cands.capacity() > EPLB_SCRATCH_RETAIN_CAP {
            self.top_cands.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
        }
        self.unshadowed.clear();
        if self.unshadowed.capacity() > EPLB_SCRATCH_RETAIN_CAP {
            self.unshadowed.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
        }
        self.resident_order.clear();
        if self.resident_order.capacity() > EPLB_SCRATCH_RETAIN_CAP {
            self.resident_order.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
        }
        self.proposal_heap.clear();
        if self.proposal_heap.capacity() > EPLB_SCRATCH_RETAIN_CAP {
            self.proposal_heap.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
        }
    }
}

thread_local! {
    static SHADOW_PLAN_SCRATCH: RefCell<ShadowPlanScratch> =
        const { RefCell::new(ShadowPlanScratch::new()) };
}

#[inline]
fn with_shadow_plan_scratch<R>(f: impl FnOnce(&mut ShadowPlanScratch) -> R) -> R {
    SHADOW_PLAN_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = ShadowPlanScratch::new();
            f(&mut fallback)
        }
    })
}

#[inline(always)]
fn push_top_k_candidate(heap: &mut BinaryHeap<TopCandidate>, k: usize, cand: TopCandidate) {
    if heap.len() < k {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek() {
        // `cand < worst` means `cand` is strictly better than the worst kept item.
        if cand < worst {
            let _ = heap.pop();
            heap.push(cand);
        }
    }
}

#[derive(Debug, Clone)]
struct RankLayerBank {
    /// Resident remote global expert ID in each shadow slot `0..K`.
    slots: Vec<Option<u32>>,
    /// Dense bitset (`1 bit/expert`) mirroring `slots` for O(1) shadowed-expert
    /// membership queries in `observe_routing_window` and `plan_refresh`.
    shadow_mask: Vec<u64>,
    /// Per-global-expert EWMA activation counts observed on this `(layer, rank)`.
    ewma: Vec<f64>,
    /// Cumulative per-global-expert activation counts observed since boot for
    /// exact hindsight oracle top-K deflection upper-bound computation.
    cumulative_counts: Vec<u64>,
    /// Cumulative remote routed tokens observed on this `(layer, rank)` bank.
    cumulative_remote_tokens: u64,
    /// Number of routing windows observed on this `(layer, rank)`.
    windows_observed: u64,
    /// `windows_observed` value at the most recent applied swap (`0` = never).
    last_swap_window: Option<u64>,
    /// Latest window telemetry.
    last_metrics: ShadowWindowMetrics,
}

impl RankLayerBank {
    fn new(slots: Vec<Option<u32>>, total_experts: usize) -> Self {
        let mask_words = total_experts.div_ceil(64).max(1);
        let mut bank = Self {
            slots,
            shadow_mask: vec![0u64; mask_words],
            ewma: vec![0.0; total_experts],
            cumulative_counts: vec![0u64; total_experts],
            cumulative_remote_tokens: 0,
            windows_observed: 0,
            last_swap_window: None,
            last_metrics: ShadowWindowMetrics::default(),
        };
        bank.rebuild_shadow_mask();
        bank
    }

    #[inline]
    fn rebuild_shadow_mask(&mut self) {
        self.shadow_mask.fill(0);
        let total = self.ewma.len();
        for ge in self.slots.iter().flatten().copied() {
            let idx = ge as usize;
            if idx < total {
                self.shadow_mask[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    #[inline]
    fn replace_slots(&mut self, slots: Vec<Option<u32>>) {
        self.slots = slots;
        self.rebuild_shadow_mask();
    }

    #[inline]
    fn clone_slots_from(&mut self, slots: &[Option<u32>]) {
        self.slots.clear();
        self.slots.extend_from_slice(slots);
        self.rebuild_shadow_mask();
    }

    #[cfg(test)]
    #[inline]
    fn contains_expert(&self, global_expert_id: u32) -> bool {
        let idx = global_expert_id as usize;
        let word = idx >> 6;
        word < self.shadow_mask.len() && ((self.shadow_mask[word] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    fn in_cooldown(&self, cooldown_windows: u64) -> bool {
        let Some(last) = self.last_swap_window else {
            return false;
        };
        self.windows_observed.saturating_sub(last) < cooldown_windows
    }
}

/// Online adaptive hot-expert shadow replication controller across all
/// `(layer, rank)` banks of a DP-EP fleet.
#[derive(Debug, Clone)]
pub(crate) struct ShadowEplbController {
    config: ShadowEplbConfig,
    total_experts: usize,
    /// Flat `[layer * world_size + rank]` storage.
    banks: Vec<RankLayerBank>,
    refresh_epoch: u64,
    total_swaps_applied: u64,
    total_swap_p2p_bytes: u64,
}

impl ShadowEplbController {
    /// Construct a controller initialized with optional per-`(layer, rank)`
    /// resident shadow assignments (e.g., from a package's compile-time
    /// `--ep-shadow-experts` table). Passing `None` starts every shadow slot
    /// empty (`-1`).
    pub(crate) fn new(
        config: ShadowEplbConfig,
        initial_slots: Option<&[Vec<Vec<Option<u32>>>]>,
    ) -> Result<Self> {
        config.validate()?;
        let total_experts = config.total_experts()?;
        let k = config.shadow_slots_per_rank;
        let mut banks = Vec::with_capacity(config.num_layers * config.world_size);

        if let Some(init) = initial_slots {
            ensure!(
                init.len() == config.num_layers,
                "initial_slots layer count ({}) != num_layers ({})",
                init.len(),
                config.num_layers
            );
        }

        for layer in 0..config.num_layers {
            for rank in 0..config.world_size {
                let slots = if let Some(init) = initial_slots {
                    ensure!(
                        init[layer].len() == config.world_size,
                        "initial_slots[{layer}] rank count ({}) != world_size ({})",
                        init[layer].len(),
                        config.world_size
                    );
                    let rank_slots = &init[layer][rank];
                    ensure!(
                        rank_slots.len() == k,
                        "initial_slots[{layer}][{rank}] len ({}) != shadow_slots_per_rank ({k})",
                        rank_slots.len()
                    );
                    // Validate ownership + uniqueness up front.
                    let _ = build_shadow_expert_table(
                        rank_slots,
                        rank,
                        config.world_size,
                        config.local_experts,
                        config.expert_layout,
                    )?;
                    rank_slots.clone()
                } else {
                    vec![None; k]
                };
                banks.push(RankLayerBank::new(slots, total_experts));
            }
        }

        Ok(Self {
            config,
            total_experts,
            banks,
            refresh_epoch: 0,
            total_swaps_applied: 0,
            total_swap_p2p_bytes: 0,
        })
    }

    #[inline]
    fn bank_idx(&self, layer: usize, rank: usize) -> Result<usize> {
        ensure!(
            layer < self.config.num_layers,
            "layer {layer} out of range [0, {})",
            self.config.num_layers
        );
        ensure!(
            rank < self.config.world_size,
            "rank {rank} out of range [0, {})",
            self.config.world_size
        );
        Ok(layer * self.config.world_size + rank)
    }

    #[must_use]
    pub(crate) fn config(&self) -> &ShadowEplbConfig {
        &self.config
    }

    #[must_use]
    pub(crate) fn refresh_epoch(&self) -> u64 {
        self.refresh_epoch
    }

    #[must_use]
    pub(crate) fn total_swaps_applied(&self) -> u64 {
        self.total_swaps_applied
    }

    /// Inspect current resident shadow slots for `(layer, rank)`.
    pub(crate) fn resident_slots(&self, layer: usize, rank: usize) -> Result<&[Option<u32>]> {
        let idx = self.bank_idx(layer, rank)?;
        Ok(&self.banks[idx].slots)
    }

    /// Inspect latest window telemetry for `(layer, rank)`.
    pub(crate) fn last_window_metrics(
        &self,
        layer: usize,
        rank: usize,
    ) -> Result<ShadowWindowMetrics> {
        let idx = self.bank_idx(layer, rank)?;
        Ok(self.banks[idx].last_metrics)
    }

    /// Ingest one observed global-expert routing count histogram (length
    /// `total_experts`) for `(layer, rank)`, updating EWMA state in-place with
    /// zero allocations and returning live deflection metrics.
    pub(crate) fn observe_routing_window(
        &mut self,
        layer: usize,
        rank: usize,
        global_expert_counts: &[u64],
    ) -> Result<ShadowWindowMetrics> {
        ensure!(
            global_expert_counts.len() == self.total_experts,
            "global_expert_counts len ({}) != total_experts ({})",
            global_expert_counts.len(),
            self.total_experts
        );
        let idx = self.bank_idx(layer, rank)?;
        let alpha = self.config.ewma_alpha;
        let world_size = self.config.world_size;
        let local_experts = self.config.local_experts;
        let layout = self.config.expert_layout;
        let bank = &mut self.banks[idx];

        let mut native_local: u64 = 0;
        let mut remote_routed: u64 = 0;
        let mut shadow_hit: u64 = 0;

        let total_experts = self.total_experts;
        let ewma = &mut bank.ewma[..total_experts];
        let counts = &global_expert_counts[..total_experts];

        // Pass 1: branch-free auto-vectorizable EWMA + cumulative count update
        // preserving exact IEEE-754 arithmetic order.
        if bank.windows_observed == 0 {
            for (slot_ewma, &count) in ewma.iter_mut().zip(counts.iter()) {
                *slot_ewma = count as f64;
            }
        } else {
            let one_minus_alpha = 1.0 - alpha;
            for (slot_ewma, &count) in ewma.iter_mut().zip(counts.iter()) {
                *slot_ewma = alpha * (count as f64) + one_minus_alpha * *slot_ewma;
            }
        }
        for (cum, &count) in bank.cumulative_counts[..total_experts]
            .iter_mut()
            .zip(counts.iter())
        {
            *cum = cum.saturating_add(count);
        }

        // Pass 2: division/modulo-free native vs remote accounting + O(K)
        // `trailing_zeros` bit-scan over `shadow_mask` for shadow-hit tokens.
        let total_routed: u64;
        match layout {
            EpExpertLayout::Contiguous => {
                let native_lo = rank * local_experts;
                let native_hi = native_lo + local_experts;
                for &c in &counts[..native_lo] {
                    remote_routed = remote_routed.saturating_add(c);
                }
                for &c in &counts[native_lo..native_hi] {
                    native_local = native_local.saturating_add(c);
                }
                for &c in &counts[native_hi..] {
                    remote_routed = remote_routed.saturating_add(c);
                }
                total_routed = native_local.saturating_add(remote_routed);
            }
            EpExpertLayout::Interleaved => {
                let mut sum_all = 0u64;
                for &c in counts {
                    sum_all = sum_all.saturating_add(c);
                }
                let mut ge = rank;
                while ge < total_experts {
                    native_local = native_local.saturating_add(counts[ge]);
                    ge += world_size;
                }
                if sum_all < u64::MAX {
                    remote_routed = sum_all - native_local;
                } else {
                    let mut next_native = rank;
                    for (idx_ge, &c) in counts.iter().enumerate() {
                        if idx_ge == next_native {
                            next_native += world_size;
                        } else {
                            remote_routed = remote_routed.saturating_add(c);
                        }
                    }
                }
                total_routed = sum_all;
            }
        }

        // Native experts are never present in `shadow_mask`, so scanning set
        // bits directly touches only the `<= K` shadowed remote experts.
        for (word_idx, &word_bits) in bank.shadow_mask.iter().enumerate() {
            let mut m = word_bits;
            let base = word_idx << 6;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                shadow_hit = shadow_hit.saturating_add(counts[base + bit]);
                m &= m - 1;
            }
        }

        let wire_remote = remote_routed.saturating_sub(shadow_hit);
        let remote_deflected_bps = if remote_routed == 0 {
            0
        } else {
            let num = u128::from(shadow_hit).saturating_mul(10_000);
            u32::try_from(num / u128::from(remote_routed)).unwrap_or(10_000)
        };
        let metrics = ShadowWindowMetrics {
            total_routed_tokens: total_routed,
            native_local_tokens: native_local,
            remote_routed_tokens: remote_routed,
            shadow_hit_tokens: shadow_hit,
            wire_remote_tokens: wire_remote,
            remote_deflected_bps,
        };
        bank.cumulative_remote_tokens = bank.cumulative_remote_tokens.saturating_add(remote_routed);
        bank.windows_observed = bank.windows_observed.saturating_add(1);
        bank.last_metrics = metrics;
        Ok(metrics)
    }

    /// Compute the globally highest-value set of shadow-expert P2P swaps across
    /// all `(layer, rank)` banks subject to hysteresis, cooldown, and
    /// `max_swaps_per_refresh`.
    ///
    /// Does not mutate controller state until [`Self::apply_refresh_plan`]
    /// succeeds across all ranks.
    pub(crate) fn plan_refresh(&self) -> Result<ShadowRefreshPlan> {
        let next_epoch = self.refresh_epoch.saturating_add(1);
        let k = self.config.shadow_slots_per_rank;
        if k == 0 || self.config.max_swaps_per_refresh == 0 {
            return Ok(ShadowRefreshPlan {
                epoch: next_epoch,
                ..ShadowRefreshPlan::default()
            });
        }

        let swap_us = self.config.estimated_swap_us();
        let max_swaps = self.config.max_swaps_per_refresh;
        let world_size = self.config.world_size;
        let local_experts = self.config.local_experts;
        let layout = self.config.expert_layout;
        let total_experts = self.total_experts;
        let hysteresis_mult = 1.0 + self.config.min_relative_gain;
        let min_remote_share = self.config.min_remote_share;
        let cooldown_windows = self.config.cooldown_windows;
        let expert_bytes = self.config.expert_bytes;

        let proposals: Vec<ShadowExpertSwap> =
            with_shadow_plan_scratch(|scratch| -> Result<Vec<ShadowExpertSwap>> {
                scratch.proposal_heap.clear();
                let mut global_full = false;
                let mut global_worst_gain = 0.0f64;

                for layer in 0..self.config.num_layers {
                    for rank in 0..world_size {
                        let bank = &self.banks[layer * world_size + rank];
                        if bank.windows_observed == 0
                            || bank.cumulative_remote_tokens < self.config.min_bank_remote_tokens
                            || bank.in_cooldown(cooldown_windows)
                        {
                            continue;
                        }

                        // O(K) minimum resident EWMA scan (avoids O(K log K) sort on
                        // banks where no remote candidate can beat hysteresis or the
                        // global top-`max_swaps` gain floor).
                        let mut has_empty = false;
                        let mut min_evict_ewma = f64::INFINITY;
                        for &slot_ge in &bank.slots {
                            match slot_ge {
                                None => {
                                    has_empty = true;
                                    min_evict_ewma = 0.0;
                                    break;
                                }
                                Some(id) => {
                                    let s = bank.ewma[id as usize];
                                    if s < min_evict_ewma {
                                        min_evict_ewma = s;
                                    }
                                }
                            }
                        }
                        let all_occupied = !has_empty;
                        let hysteresis_floor = if all_occupied {
                            min_evict_ewma * hysteresis_mult
                        } else {
                            0.0
                        };

                        // Conservative single-compare pre-filter (`1e-12` relative
                        // guard >> IEEE-754 1 ULP `2.2e-16`), verified by exact
                        // `score >= hysteresis_floor` and `score - min_evict_ewma >= global_worst_gain`.
                        let approx_global_floor = if global_full {
                            let sum = min_evict_ewma + global_worst_gain;
                            if sum >= 1e-100 {
                                sum * (1.0 - 1e-12)
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        let fast_floor = hysteresis_floor.max(approx_global_floor);

                        // Sum remote EWMA in exact ascending `ge` order (bit-exact
                        // IEEE-754 summation) while keeping only the top `<= k`
                        // unshadowed remote experts that pass both local hysteresis
                        // and the global top-`max_swaps` gain bound.
                        scratch.top_cands.clear();
                        let ewma = &bank.ewma[..total_experts];
                        let shadow_mask = &bank.shadow_mask;
                        let mut total_remote_ewma = 0.0f64;

                        match layout {
                            EpExpertLayout::Contiguous => {
                                let native_lo = rank * local_experts;
                                let native_hi = native_lo + local_experts;
                                for (ge, &score) in ewma[..native_lo].iter().enumerate() {
                                    total_remote_ewma += score;
                                    if score > 0.0
                                        && score >= fast_floor
                                        && (!all_occupied || score >= hysteresis_floor)
                                        && (!global_full
                                            || (score - min_evict_ewma) >= global_worst_gain)
                                        && ((shadow_mask[ge >> 6] >> (ge & 63)) & 1) == 0
                                    {
                                        push_top_k_candidate(
                                            &mut scratch.top_cands,
                                            k,
                                            TopCandidate {
                                                score,
                                                ge: ge as u32,
                                            },
                                        );
                                    }
                                }
                                for (off, &score) in ewma[native_hi..].iter().enumerate() {
                                    let ge = native_hi + off;
                                    total_remote_ewma += score;
                                    if score > 0.0
                                        && score >= fast_floor
                                        && (!all_occupied || score >= hysteresis_floor)
                                        && (!global_full
                                            || (score - min_evict_ewma) >= global_worst_gain)
                                        && ((shadow_mask[ge >> 6] >> (ge & 63)) & 1) == 0
                                    {
                                        push_top_k_candidate(
                                            &mut scratch.top_cands,
                                            k,
                                            TopCandidate {
                                                score,
                                                ge: ge as u32,
                                            },
                                        );
                                    }
                                }
                            }
                            EpExpertLayout::Interleaved => {
                                let mut next_native = rank;
                                for (ge, &score) in ewma.iter().enumerate() {
                                    if ge == next_native {
                                        next_native += world_size;
                                        continue;
                                    }
                                    total_remote_ewma += score;
                                    if score > 0.0
                                        && score >= fast_floor
                                        && (!all_occupied || score >= hysteresis_floor)
                                        && (!global_full
                                            || (score - min_evict_ewma) >= global_worst_gain)
                                        && ((shadow_mask[ge >> 6] >> (ge & 63)) & 1) == 0
                                    {
                                        push_top_k_candidate(
                                            &mut scratch.top_cands,
                                            k,
                                            TopCandidate {
                                                score,
                                                ge: ge as u32,
                                            },
                                        );
                                    }
                                }
                            }
                        }

                        if total_remote_ewma <= 0.0 || scratch.top_cands.is_empty() {
                            continue;
                        }

                        // Drain top `<= k` candidates into exact descending order
                        // (highest EWMA, tie-break lowest global expert ID).
                        scratch.unshadowed.clear();
                        while let Some(cand) = scratch.top_cands.pop() {
                            scratch.unshadowed.push((cand.score, cand.ge));
                        }
                        scratch.unshadowed.reverse();

                        let min_abs = total_remote_ewma * min_remote_share;
                        if scratch.unshadowed[0].0 < min_abs {
                            continue;
                        }

                        // Sort current shadow slots ascending by EWMA (empty slots
                        // first, deterministic tie-break by lower slot index).
                        scratch.resident_order.clear();
                        for (slot_idx, &ge) in bank.slots.iter().enumerate() {
                            let score = ge.map_or(0.0, |id| ewma[id as usize]);
                            scratch.resident_order.push((score, slot_idx, ge));
                        }
                        scratch.resident_order.sort_unstable_by(|a, b| {
                            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                        });

                        let pairs = scratch.unshadowed.len().min(scratch.resident_order.len());
                        for i in 0..pairs {
                            let (cand_ewma, cand_ge) = scratch.unshadowed[i];
                            let (evict_ewma, slot_idx, evicted_ge) = scratch.resident_order[i];
                            if cand_ewma < min_abs {
                                break;
                            }
                            let beats_hysteresis = match evicted_ge {
                                None => cand_ewma > 0.0,
                                Some(_) => cand_ewma >= evict_ewma * hysteresis_mult,
                            };
                            if !beats_hysteresis {
                                continue;
                            }
                            let marginal_gain = cand_ewma - evict_ewma;
                            if marginal_gain <= 0.0 {
                                continue;
                            }
                            if global_full {
                                if let Some(worst) = scratch.proposal_heap.peek() {
                                    let ord = worst
                                        .swap
                                        .marginal_ewma_gain
                                        .total_cmp(&marginal_gain)
                                        .then_with(|| layer.cmp(&worst.swap.layer))
                                        .then_with(|| rank.cmp(&worst.swap.dst_rank))
                                        .then_with(|| slot_idx.cmp(&worst.swap.dst_shadow_slot))
                                        .then_with(|| cand_ge.cmp(&worst.swap.global_expert_id));
                                    if ord != Ordering::Less {
                                        continue;
                                    }
                                }
                            }
                            let (src_rank, src_native_slot) = native_expert_owner_and_slot(
                                cand_ge,
                                world_size,
                                local_experts,
                                layout,
                            )?;
                            let entry = ProposalHeapEntry {
                                swap: ShadowExpertSwap {
                                    layer,
                                    dst_rank: rank,
                                    src_rank,
                                    src_native_slot,
                                    dst_shadow_slot: slot_idx,
                                    dst_local_moe_slot: local_experts + slot_idx,
                                    global_expert_id: cand_ge,
                                    evicted_global_expert_id: evicted_ge,
                                    candidate_ewma: cand_ewma,
                                    evicted_ewma: evict_ewma,
                                    marginal_ewma_gain: marginal_gain,
                                    transfer_bytes: expert_bytes,
                                    estimated_transfer_us: swap_us,
                                },
                            };
                            if global_full {
                                let _ = scratch.proposal_heap.pop();
                                scratch.proposal_heap.push(entry);
                                if let Some(worst) = scratch.proposal_heap.peek() {
                                    global_worst_gain = worst.swap.marginal_ewma_gain;
                                }
                            } else {
                                scratch.proposal_heap.push(entry);
                                if scratch.proposal_heap.len() == max_swaps {
                                    global_full = true;
                                    if let Some(worst) = scratch.proposal_heap.peek() {
                                        global_worst_gain = worst.swap.marginal_ewma_gain;
                                    }
                                }
                            }
                        }
                    }
                }

                let mut out = Vec::with_capacity(scratch.proposal_heap.len());
                while let Some(entry) = scratch.proposal_heap.pop() {
                    out.push(entry.swap);
                }
                out.reverse();
                scratch.trim();
                Ok(out)
            })?;

        if proposals.is_empty() {
            return Ok(ShadowRefreshPlan {
                epoch: next_epoch,
                ..ShadowRefreshPlan::default()
            });
        }

        // Materialize exact per-(layer, rank) shadow_local_expert_id patches
        // for every touched bank in deterministic (layer, rank) order.
        let mut touched: Vec<(usize, usize)> =
            proposals.iter().map(|s| (s.layer, s.dst_rank)).collect();
        touched.sort_unstable();
        touched.dedup();

        let mut table_patches = Vec::with_capacity(touched.len());
        for (layer, rank) in touched {
            let mut next_slots = self.banks[layer * self.config.world_size + rank]
                .slots
                .clone();
            for swap in proposals
                .iter()
                .filter(|s| s.layer == layer && s.dst_rank == rank)
            {
                next_slots[swap.dst_shadow_slot] = Some(swap.global_expert_id);
            }
            let table = build_shadow_expert_table(
                &next_slots,
                rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            table_patches.push(ShadowTablePatch {
                layer,
                rank,
                slots: next_slots,
                shadow_local_expert_id: table,
            });
        }

        let total_transfer_bytes = proposals
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.transfer_bytes));
        let total_estimated_transfer_us = proposals
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.estimated_transfer_us));

        Ok(ShadowRefreshPlan {
            epoch: next_epoch,
            swaps: proposals,
            table_patches,
            total_transfer_bytes,
            total_estimated_transfer_us,
        })
    }

    /// Validate every swap and table patch structurally before issuing any
    /// device transfer or mutating host state (`#2375 rev 9336` NOTE 3).
    fn validate_refresh_plan(&self, plan: &ShadowRefreshPlan) -> Result<()> {
        for swap in &plan.swaps {
            let _ = self.bank_idx(swap.layer, swap.dst_rank)?;
            ensure!(
                swap.dst_shadow_slot < self.config.shadow_slots_per_rank,
                "swap shadow slot {} out of bounds (K={})",
                swap.dst_shadow_slot,
                self.config.shadow_slots_per_rank
            );
            let expected_moe_slot = self.config.local_experts + swap.dst_shadow_slot;
            ensure!(
                swap.dst_local_moe_slot == expected_moe_slot,
                "swap dst_local_moe_slot {} != expected {expected_moe_slot}",
                swap.dst_local_moe_slot
            );
            let (owner_rank, native_slot) = native_expert_owner_and_slot(
                swap.global_expert_id,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            ensure!(
                owner_rank != swap.dst_rank,
                "swap cannot shadow native expert {} onto owning rank {}",
                swap.global_expert_id,
                swap.dst_rank
            );
            ensure!(
                swap.src_rank == owner_rank && swap.src_native_slot == native_slot,
                "swap source ({}, {}) disagrees with native owner ({owner_rank}, {native_slot}) for expert {}",
                swap.src_rank,
                swap.src_native_slot,
                swap.global_expert_id
            );
        }

        let mut seen_banks = std::collections::BTreeSet::new();
        for patch in &plan.table_patches {
            let idx = self.bank_idx(patch.layer, patch.rank)?;
            ensure!(
                seen_banks.insert(idx),
                "duplicate table patch for (layer={}, rank={})",
                patch.layer,
                patch.rank
            );
            ensure!(
                patch.slots.len() == self.config.shadow_slots_per_rank,
                "table patch ({}, {}) slots len {} != K={}",
                patch.layer,
                patch.rank,
                patch.slots.len(),
                self.config.shadow_slots_per_rank
            );
            ensure!(
                patch.shadow_local_expert_id.len() == self.total_experts,
                "table patch ({}, {}) len {} != total_experts {}",
                patch.layer,
                patch.rank,
                patch.shadow_local_expert_id.len(),
                self.total_experts
            );
            let expected_table = build_shadow_expert_table(
                &patch.slots,
                patch.rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            ensure!(
                patch.shadow_local_expert_id == expected_table,
                "table patch ({}, {}) shadow_local_expert_id disagrees with patch.slots",
                patch.layer,
                patch.rank
            );
        }
        Ok(())
    }

    /// Execute a [`ShadowRefreshPlan`] using the four-phase atomic protocol:
    ///
    /// 0. **Validate & quiesce occupied target slots** — validate all swaps and
    ///    table patches up front (`rev 9336` NOTE 3); if any swap overwrites an
    ///    already-occupied shadow slot, publish a quiesced redirect table
    ///    clearing only those target slots to `-1` and barrier before copying
    ///    so a mid-flight Phase-1 failure can never corrupt live weights still
    ///    referenced by `shadow_local_expert_id` (`rev 9336` NOTE 1).
    /// 1. **Async P2P copies** — copy every swapped expert's weights from
    ///    `src_rank` to `dst_rank` shadow slot (`copy_expert_peer_async`).
    /// 2. **Cross-rank sync** — synchronize all ranks (`sync_all_ranks`).
    /// 3. **Atomic table publication with rollback** — upload every updated
    ///    `int32[total_experts]` redirect table (`upload_shadow_table`); if a
    ///    later upload fails, roll back already-uploaded tables to their
    ///    pre-Phase-3 tables (`rev 9336` NOTE 2).
    pub(crate) fn apply_refresh_plan(
        &mut self,
        plan: &ShadowRefreshPlan,
        backend: &mut impl ShadowP2pBackend,
    ) -> Result<ShadowRefreshReceipt> {
        let expected_epoch = self.refresh_epoch.saturating_add(1);
        ensure!(
            plan.epoch == expected_epoch,
            "stale shadow refresh plan epoch {} (expected {expected_epoch})",
            plan.epoch
        );
        if plan.is_empty() {
            return Ok(ShadowRefreshReceipt {
                epoch: self.refresh_epoch,
                swaps_applied: 0,
                tables_uploaded: 0,
                total_transfer_bytes: 0,
                total_estimated_transfer_us: 0,
            });
        }

        // Phase 0a: Full fail-closed structural validation before any GPU op.
        self.validate_refresh_plan(plan)?;

        // Phase 0b: Identify any occupied shadow slots being overwritten and
        // quiesce them in `shadow_local_expert_id` before any P2P weight write.
        // Because no weights have been modified yet, any partial Phase-0b
        // failure explicitly rolls back already-quiesced banks to their exact
        // pre-quiesce tables (`#2379 rev 9363` NOTE 3).
        let mut occupied_by_bank: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for swap in &plan.swaps {
            let idx = self.bank_idx(swap.layer, swap.dst_rank)?;
            if self.banks[idx].slots[swap.dst_shadow_slot].is_some() {
                occupied_by_bank
                    .entry((swap.layer, swap.dst_rank))
                    .or_default()
                    .push(swap.dst_shadow_slot);
            }
        }
        if !occupied_by_bank.is_empty() {
            let mut quiesced_prev: Vec<(usize, usize, usize, Vec<Option<u32>>, Vec<i32>)> =
                Vec::with_capacity(occupied_by_bank.len());
            let mut quiesce_err: Option<anyhow::Error> = None;
            for ((layer, rank), target_slots) in occupied_by_bank {
                let idx = self.bank_idx(layer, rank)?;
                let prev_slots = self.banks[idx].slots.clone();
                let prev_table = build_shadow_expert_table(
                    &prev_slots,
                    rank,
                    self.config.world_size,
                    self.config.local_experts,
                    self.config.expert_layout,
                )?;
                let mut quiesced_slots = prev_slots.clone();
                for slot in target_slots {
                    quiesced_slots[slot] = None;
                }
                let quiesced_table = build_shadow_expert_table(
                    &quiesced_slots,
                    rank,
                    self.config.world_size,
                    self.config.local_experts,
                    self.config.expert_layout,
                )?;
                // Record the bank before the device write: `upload_shadow_table`
                // may copy the quiesced table and then fail its fence, so the
                // failing bank must be included in rollback to its pre-quiesce
                // table even though its host slots were never mutated.
                quiesced_prev.push((idx, layer, rank, prev_slots, prev_table));
                if let Err(err) = backend.upload_shadow_table(layer, rank, &quiesced_table) {
                    quiesce_err = Some(err);
                    break;
                }
                self.banks[idx].clone_slots_from(&quiesced_slots);
            }
            if quiesce_err.is_none() {
                if let Err(err) = backend.sync_all_ranks() {
                    quiesce_err = Some(err);
                }
            }
            if let Some(err) = quiesce_err {
                let mut rollback_errors = 0usize;
                for (idx, rb_layer, rb_rank, rb_slots, rb_table) in quiesced_prev.into_iter().rev()
                {
                    if backend
                        .upload_shadow_table(rb_layer, rb_rank, &rb_table)
                        .is_ok()
                    {
                        self.banks[idx].replace_slots(rb_slots);
                    } else {
                        rollback_errors += 1;
                    }
                }
                let _ = backend.sync_all_ranks();
                if rollback_errors > 0 {
                    bail!(
                        "shadow Phase-0 quiesce failed: {err:#} \
                         (and {rollback_errors} quiesce rollback upload(s) failed)"
                    );
                }
                return Err(err);
            }
        }

        // Snapshot each patched bank's live pre-Phase-3 redirect table so
        // Phase 3 can roll back cleanly if a later table upload fails.
        let mut pre_phase3_tables: Vec<(usize, usize, Vec<i32>)> =
            Vec::with_capacity(plan.table_patches.len());
        for patch in &plan.table_patches {
            let idx = self.bank_idx(patch.layer, patch.rank)?;
            let table = build_shadow_expert_table(
                &self.banks[idx].slots,
                patch.rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            pre_phase3_tables.push((patch.layer, patch.rank, table));
        }

        // Phase 1: asynchronous P2P expert weight copies.
        for swap in &plan.swaps {
            if let Err(err) = backend.copy_expert_peer_async(swap) {
                // Drain any already-enqueued async copies before returning so
                // no background DMA remains in flight past this boundary.
                let _ = backend.sync_all_ranks();
                return Err(err);
            }
        }

        // Phase 2: cross-rank visibility barrier before publishing tables.
        backend.sync_all_ranks()?;

        // Phase 3: publish updated shadow_local_expert_id redirect tables with
        // best-effort rollback of already-uploaded tables on partial failure.
        for (uploaded, patch) in plan.table_patches.iter().enumerate() {
            if let Err(err) =
                backend.upload_shadow_table(patch.layer, patch.rank, &patch.shadow_local_expert_id)
            {
                let mut rollback_errors = 0usize;
                for (rb_layer, rb_rank, rb_table) in
                    pre_phase3_tables.iter().take(uploaded + 1).rev()
                {
                    if backend
                        .upload_shadow_table(*rb_layer, *rb_rank, rb_table)
                        .is_err()
                    {
                        rollback_errors += 1;
                    }
                }
                if rollback_errors > 0 {
                    bail!(
                        "shadow table upload failed at ({}, {}): {err:#} \
                         (and {rollback_errors} rollback upload(s) failed)",
                        patch.layer,
                        patch.rank
                    );
                }
                return Err(err);
            }
        }

        // Commit resident shadow slots & cooldowns atomically on host.
        for patch in &plan.table_patches {
            let idx = self.bank_idx(patch.layer, patch.rank)?;
            let bank = &mut self.banks[idx];
            bank.clone_slots_from(&patch.slots);
            bank.last_swap_window = Some(bank.windows_observed);
        }
        self.refresh_epoch = plan.epoch;
        self.total_swaps_applied = self
            .total_swaps_applied
            .saturating_add(plan.swaps.len() as u64);
        self.total_swap_p2p_bytes = self
            .total_swap_p2p_bytes
            .saturating_add(plan.total_transfer_bytes);

        Ok(ShadowRefreshReceipt {
            epoch: plan.epoch,
            swaps_applied: plan.swaps.len(),
            tables_uploaded: plan.table_patches.len(),
            total_transfer_bytes: plan.total_transfer_bytes,
            total_estimated_transfer_us: plan.total_estimated_transfer_us,
        })
    }

    /// Validate `plan` and compute Phase-0b quiesce patches for every `(layer, rank)`
    /// bank whose swap overwrites an already-occupied shadow slot (distributed
    /// multi-rank counterpart of [`Self::apply_refresh_plan`] Phase 0).
    pub(crate) fn quiesce_patches_for_plan(
        &self,
        plan: &ShadowRefreshPlan,
    ) -> Result<Vec<ShadowQuiescePatch>> {
        let expected_epoch = self.refresh_epoch.saturating_add(1);
        ensure!(
            plan.epoch == expected_epoch,
            "stale shadow refresh plan epoch {} (expected {expected_epoch})",
            plan.epoch
        );
        if plan.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_refresh_plan(plan)?;
        let mut occupied_by_bank: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for swap in &plan.swaps {
            let idx = self.bank_idx(swap.layer, swap.dst_rank)?;
            if self.banks[idx].slots[swap.dst_shadow_slot].is_some() {
                occupied_by_bank
                    .entry((swap.layer, swap.dst_rank))
                    .or_default()
                    .push(swap.dst_shadow_slot);
            }
        }
        let mut out = Vec::with_capacity(occupied_by_bank.len());
        for ((layer, rank), target_slots) in occupied_by_bank {
            let idx = self.bank_idx(layer, rank)?;
            let prev_slots = self.banks[idx].slots.clone();
            let prev_table = build_shadow_expert_table(
                &prev_slots,
                rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            let mut quiesced_slots = prev_slots.clone();
            for slot in target_slots {
                quiesced_slots[slot] = None;
            }
            let quiesced_table = build_shadow_expert_table(
                &quiesced_slots,
                rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            out.push(ShadowQuiescePatch {
                layer,
                rank,
                prev_slots,
                prev_table,
                quiesced_slots,
                quiesced_table,
            });
        }
        Ok(out)
    }

    /// Record that every Phase-0b quiesce table is now live on device so
    /// controller residency stays in exact parity with device memory if Phase 1/2
    /// subsequently aborts.
    pub(crate) fn apply_quiesced_patches(&mut self, patches: &[ShadowQuiescePatch]) -> Result<()> {
        for p in patches {
            let idx = self.bank_idx(p.layer, p.rank)?;
            self.banks[idx].clone_slots_from(&p.quiesced_slots);
        }
        Ok(())
    }

    /// Snapshot each touched bank's post-Phase-0b pre-Phase-3 redirect table so
    /// distributed Phase-3 rollback restores exact safe device state on partial
    /// failure (never resurrecting pointers to slots overwritten in Phase 1).
    pub(crate) fn pre_phase3_tables_for_plan(
        &self,
        plan: &ShadowRefreshPlan,
        quiesce_patches: &[ShadowQuiescePatch],
    ) -> Result<Vec<(usize, usize, Vec<i32>)>> {
        let mut out = Vec::with_capacity(plan.table_patches.len());
        for patch in &plan.table_patches {
            if let Some(qp) = quiesce_patches
                .iter()
                .find(|q| q.layer == patch.layer && q.rank == patch.rank)
            {
                out.push((patch.layer, patch.rank, qp.quiesced_table.clone()));
                continue;
            }
            let idx = self.bank_idx(patch.layer, patch.rank)?;
            let table = build_shadow_expert_table(
                &self.banks[idx].slots,
                patch.rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
            out.push((patch.layer, patch.rank, table));
        }
        Ok(out)
    }

    /// True once at least one `(layer, rank)` bank has accumulated at least
    /// `config.min_bank_remote_tokens` remote tokens and is eligible to propose swaps.
    #[must_use]
    pub(crate) fn has_warm_banks(&self) -> bool {
        self.banks.iter().any(|b| {
            b.windows_observed > 0
                && b.cumulative_remote_tokens >= self.config.min_bank_remote_tokens
        })
    }

    /// Atomically commit a validated [`ShadowRefreshPlan`] after all `W` ranks
    /// completed Phase-3 `shadow_local_expert_id` uploads cleanly.
    pub(crate) fn commit_refresh_plan(
        &mut self,
        plan: &ShadowRefreshPlan,
    ) -> Result<ShadowRefreshReceipt> {
        let expected_epoch = self.refresh_epoch.saturating_add(1);
        ensure!(
            plan.epoch == expected_epoch,
            "stale shadow refresh plan epoch {} (expected {expected_epoch})",
            plan.epoch
        );
        self.validate_refresh_plan(plan)?;
        for patch in &plan.table_patches {
            let idx = self.bank_idx(patch.layer, patch.rank)?;
            let bank = &mut self.banks[idx];
            bank.clone_slots_from(&patch.slots);
            bank.last_swap_window = Some(bank.windows_observed);
        }
        self.refresh_epoch = plan.epoch;
        self.total_swaps_applied = self
            .total_swaps_applied
            .saturating_add(plan.swaps.len() as u64);
        self.total_swap_p2p_bytes = self
            .total_swap_p2p_bytes
            .saturating_add(plan.total_transfer_bytes);
        Ok(ShadowRefreshReceipt {
            epoch: plan.epoch,
            swaps_applied: plan.swaps.len(),
            tables_uploaded: plan.table_patches.len(),
            total_transfer_bytes: plan.total_transfer_bytes,
            total_estimated_transfer_us: plan.total_estimated_transfer_us,
        })
    }

    /// Count `(populated_slots, total_slots)` across all `(layer, rank)` banks.
    #[must_use]
    pub(crate) fn populated_slot_counts(&self) -> (usize, usize) {
        let mut populated = 0usize;
        let mut total = 0usize;
        for bank in &self.banks {
            total += bank.slots.len();
            populated += bank.slots.iter().filter(|s| s.is_some()).count();
        }
        (populated, total)
    }

    /// Reset per-rank EWMA, cumulative counts, and cooldown windows across all
    /// layers (used at boot `self_test` exit so synthetic self-test traffic
    /// cannot pollute live online adaptation), leaving live resident `slots`
    /// and `shadow_mask` untouched.
    pub(crate) fn reset_rank_observations(&mut self, rank: usize) {
        if rank >= self.config.world_size {
            return;
        }
        for layer in 0..self.config.num_layers {
            let idx = layer * self.config.world_size + rank;
            if let Some(bank) = self.banks.get_mut(idx) {
                bank.ewma.fill(0.0);
                bank.cumulative_counts.fill(0);
                bank.cumulative_remote_tokens = 0;
                bank.windows_observed = 0;
                bank.last_swap_window = None;
                bank.last_metrics = ShadowWindowMetrics::default();
            }
        }
    }

    /// Compute the full multi-budget hindsight oracle report (active `K`,
    /// uniform `K = 1/2/4/8/16`, and elastic waterfill `K_l ∈ [0, 16]` for
    /// `K_avg = 1/2/4/8`) from cumulative `(layer, rank)` routing histograms.
    #[must_use]
    pub(crate) fn oracle_report(&self) -> super::shadow_oracle::ShadowOracleReport {
        super::shadow_oracle::compute_shadow_oracle_report(
            self.banks.iter().enumerate().map(|(idx, bank)| {
                (
                    idx / self.config.world_size,
                    idx % self.config.world_size,
                    bank.cumulative_counts.as_slice(),
                )
            }),
            self.config.num_layers,
            self.config.world_size,
            self.config.local_experts,
            self.config.shadow_slots_per_rank,
            self.config.expert_layout,
        )
    }

    /// Compute the hindsight oracle upper bound (`0..=10_000` bps) on remote
    /// routed token deflection across all `(layer, rank)` banks had each bank
    /// shadowed its exact top-`K` hottest remote experts over the observed
    /// cumulative histograms.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn oracle_topk_remote_deflected_bps(&self) -> u32 {
        compute_oracle_topk_remote_deflected_bps(
            self.banks.iter().enumerate().map(|(idx, bank)| {
                (
                    idx % self.config.world_size,
                    bank.cumulative_counts.as_slice(),
                )
            }),
            self.config.world_size,
            self.config.local_experts,
            self.config.shadow_slots_per_rank,
            self.config.expert_layout,
        )
    }

    /// Snapshot live controller configuration and cumulative refresh counters
    /// for boot reporting and `/health`.
    #[must_use]
    pub(crate) fn health_snapshot(
        &self,
        planes_per_layer: usize,
        bytes_per_expert_layer: u64,
    ) -> ShadowEplbHealthSnapshot {
        let (populated_slots, total_slots) = self.populated_slot_counts();
        let shadow_vram_bytes_per_rank = compute_shadow_vram_bytes_per_rank(
            self.config.num_layers,
            self.config.world_size,
            self.config.local_experts,
            self.config.shadow_slots_per_rank,
            bytes_per_expert_layer,
        );
        let oracle = self.oracle_report();
        ShadowEplbHealthSnapshot {
            mode: EpShadowMode::Auto,
            selection: None,
            adaptive_ready: true,
            num_layers: self.config.num_layers,
            world_size: self.config.world_size,
            local_experts: self.config.local_experts,
            shadow_slots_per_rank: self.config.shadow_slots_per_rank,
            planes_per_layer,
            bytes_per_expert_layer,
            shadow_vram_bytes_per_rank,
            populated_slots,
            total_slots,
            refresh_epoch: self.refresh_epoch,
            total_swaps_applied: self.total_swaps_applied,
            total_swap_p2p_bytes: self.total_swap_p2p_bytes,
            static_only_reason: None,
            routing: ShadowRoutingSummary {
                oracle_topk_remote_deflected_bps: oracle.active_topk_bps,
                oracle_curve: oracle.curve,
                ..ShadowRoutingSummary::default()
            },
            elastic_active_k_layer_alloc: oracle.elastic_active_k_layer_alloc,
        }
    }
}

/// Compute hindsight oracle top-`K` remote deflection (`0..=10_000` bps) over
/// an iterator of `(rank, cumulative_counts)` banks.
///
/// Works identically for both `AdaptiveReady` (`ShadowEplbController`) and
/// `StaticOnly` probe fallback (when weight planes are unnamed/CSF/LCM).
#[must_use]
pub(crate) fn compute_oracle_topk_remote_deflected_bps<'a>(
    banks: impl IntoIterator<Item = (usize, &'a [u64])>,
    world_size: usize,
    local_experts: usize,
    k: usize,
    layout: EpExpertLayout,
) -> u32 {
    if world_size <= 1 || local_experts == 0 || k == 0 {
        return 0;
    }
    let total_experts = match world_size.checked_mul(local_experts) {
        Some(v) if v > 0 => v,
        _ => return 0,
    };
    let mut top_k = Vec::with_capacity(k);
    let mut total_remote: u128 = 0;
    let mut oracle_hits: u128 = 0;
    for (rank, counts) in banks {
        if rank >= world_size || counts.len() < total_experts {
            continue;
        }
        top_k.clear();
        for (ge, &c) in counts[..total_experts].iter().enumerate() {
            let is_native = match layout {
                EpExpertLayout::Interleaved => ge % world_size == rank,
                EpExpertLayout::Contiguous => {
                    let lo = rank * local_experts;
                    ge >= lo && ge < lo + local_experts
                }
            };
            if is_native {
                continue;
            }
            total_remote = total_remote.saturating_add(u128::from(c));
            if c == 0 {
                continue;
            }
            if top_k.len() < k {
                top_k.push(c);
                if top_k.len() == k {
                    // Maintain minimum at index 0 for O(K) replacement (`K <= 64`).
                    if let Some((min_idx, _)) = top_k.iter().enumerate().min_by_key(|(_, &v)| v) {
                        top_k.swap(0, min_idx);
                    }
                }
            } else if c > top_k[0] {
                top_k[0] = c;
                if let Some((min_idx, _)) = top_k.iter().enumerate().min_by_key(|(_, &v)| v) {
                    top_k.swap(0, min_idx);
                }
            }
        }
        for &v in &top_k {
            oracle_hits = oracle_hits.saturating_add(u128::from(v));
        }
    }
    if total_remote == 0 {
        0
    } else {
        u32::try_from((oracle_hits.saturating_mul(10_000) / total_remote).min(10_000))
            .unwrap_or(10_000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In-memory mock P2P backend storing synthetic per-expert payloads across
    /// `[layer][rank][local_slot]` and `int32[total_experts]` shadow tables,
    /// enforcing strict phase ordering (no table upload before sync).
    struct MockShadowP2pBackend {
        world_size: usize,
        local_experts: usize,
        layout: EpExpertLayout,
        /// `weights[layer][rank][local_slot]` holds the unique global expert ID
        /// tag copied into that weight slot (representing its 18.8 MB payload).
        weights: Vec<Vec<Vec<i32>>>,
        /// Staged copies awaiting `sync_all_ranks`.
        pending_copies: Vec<ShadowExpertSwap>,
        /// Active device `shadow_local_expert_id[layer][rank]`.
        tables: Vec<Vec<Vec<i32>>>,
        fail_on_copy_index: Option<usize>,
        fail_on_upload_index: Option<usize>,
        fail_after_write_upload_index: Option<usize>,
        immediate_copy_write: bool,
        copies_attempted: usize,
        sync_calls: usize,
        table_uploads: usize,
    }

    impl MockShadowP2pBackend {
        fn new(cfg: &ShadowEplbConfig) -> Self {
            let total_experts = cfg.total_experts().unwrap();
            let total_local = cfg.local_experts + cfg.shadow_slots_per_rank;
            let mut weights = Vec::with_capacity(cfg.num_layers);
            let mut tables = Vec::with_capacity(cfg.num_layers);
            for _layer in 0..cfg.num_layers {
                let mut layer_w = Vec::with_capacity(cfg.world_size);
                let mut layer_t = Vec::with_capacity(cfg.world_size);
                for rank in 0..cfg.world_size {
                    let mut rank_w = vec![-1i32; total_local];
                    for (slot, entry) in rank_w.iter_mut().enumerate().take(cfg.local_experts) {
                        let ge = match cfg.expert_layout {
                            EpExpertLayout::Interleaved => slot * cfg.world_size + rank,
                            EpExpertLayout::Contiguous => rank * cfg.local_experts + slot,
                        };
                        *entry = ge as i32;
                    }
                    layer_w.push(rank_w);
                    layer_t.push(vec![-1i32; total_experts]);
                }
                weights.push(layer_w);
                tables.push(layer_t);
            }
            Self {
                world_size: cfg.world_size,
                local_experts: cfg.local_experts,
                layout: cfg.expert_layout,
                weights,
                pending_copies: Vec::new(),
                tables,
                fail_on_copy_index: None,
                fail_on_upload_index: None,
                fail_after_write_upload_index: None,
                immediate_copy_write: false,
                copies_attempted: 0,
                sync_calls: 0,
                table_uploads: 0,
            }
        }

        /// Assert every active redirect entry in every `(layer, rank)` table
        /// points to a local weight slot carrying that exact expert's payload.
        fn assert_tables_match_resident_weights(&self) {
            for (layer, layer_tables) in self.tables.iter().enumerate() {
                for (rank, table) in layer_tables.iter().enumerate() {
                    for (ge, &mapped) in table.iter().enumerate() {
                        if mapped == -1 {
                            continue;
                        }
                        let slot = mapped as usize;
                        assert!(
                            slot >= self.local_experts,
                            "mapped slot {slot} must be in shadow region"
                        );
                        let (owner, _) = native_expert_owner_and_slot(
                            ge as u32,
                            self.world_size,
                            self.local_experts,
                            self.layout,
                        )
                        .unwrap();
                        assert_ne!(owner, rank, "shadow table must not map native expert {ge}");
                        assert_eq!(
                            self.weights[layer][rank][slot], ge as i32,
                            "layer={layer} rank={rank} slot={slot} weight tag mismatch for expert {ge}"
                        );
                    }
                }
            }
        }
    }

    impl ShadowP2pBackend for MockShadowP2pBackend {
        fn copy_expert_peer_async(&mut self, swap: &ShadowExpertSwap) -> Result<()> {
            let idx = self.copies_attempted;
            self.copies_attempted += 1;
            if self.fail_on_copy_index == Some(idx) {
                bail!("injected PCIe P2P copy failure at swap #{idx}");
            }
            let src_payload = self.weights[swap.layer][swap.src_rank][swap.src_native_slot];
            ensure!(
                src_payload == swap.global_expert_id as i32,
                "source slot payload mismatch: expected {}, got {src_payload}",
                swap.global_expert_id
            );
            if self.immediate_copy_write {
                // Simulate real GPU async DMA mutating destination HBM before
                // a subsequent copy fails (`rev 9336` NOTE 1).
                self.weights[swap.layer][swap.dst_rank][swap.dst_local_moe_slot] = src_payload;
            }
            self.pending_copies.push(swap.clone());
            Ok(())
        }

        fn sync_all_ranks(&mut self) -> Result<()> {
            self.sync_calls += 1;
            for swap in self.pending_copies.drain(..) {
                let payload = self.weights[swap.layer][swap.src_rank][swap.src_native_slot];
                self.weights[swap.layer][swap.dst_rank][swap.dst_local_moe_slot] = payload;
            }
            Ok(())
        }

        fn upload_shadow_table(
            &mut self,
            layer: usize,
            rank: usize,
            shadow_local_expert_id: &[i32],
        ) -> Result<()> {
            ensure!(
                self.pending_copies.is_empty(),
                "upload_shadow_table called before sync_all_ranks drained pending P2P copies"
            );
            let idx = self.table_uploads;
            self.table_uploads += 1;
            if self.fail_on_upload_index == Some(idx) {
                bail!("injected shadow table upload failure at upload #{idx}");
            }
            self.tables[layer][rank].copy_from_slice(shadow_local_expert_id);
            if self.fail_after_write_upload_index == Some(idx) {
                bail!("injected shadow table post-write upload failure at upload #{idx}");
            }
            Ok(())
        }
    }

    #[test]
    fn ownership_and_shadow_table_match_b12x_interleaved_and_contiguous_layouts() {
        // Interleaved: owner = ge % W, native_slot = ge / W
        assert_eq!(
            native_expert_owner_and_slot(0, 4, 96, EpExpertLayout::Interleaved).unwrap(),
            (0, 0)
        );
        assert_eq!(
            native_expert_owner_and_slot(7, 4, 96, EpExpertLayout::Interleaved).unwrap(),
            (3, 1)
        );
        // Contiguous: owner = ge / L, native_slot = ge % L
        assert_eq!(
            native_expert_owner_and_slot(96, 4, 96, EpExpertLayout::Contiguous).unwrap(),
            (1, 0)
        );
        assert_eq!(
            native_expert_owner_and_slot(383, 4, 96, EpExpertLayout::Contiguous).unwrap(),
            (3, 95)
        );

        let table = build_shadow_expert_table(
            &[Some(1), Some(6), None, Some(11)],
            0,
            4,
            96,
            EpExpertLayout::Interleaved,
        )
        .unwrap();
        assert_eq!(table.len(), 384);
        assert_eq!(table[1], 96);
        assert_eq!(table[6], 97);
        assert_eq!(table[11], 99);
        assert_eq!(table[0], -1);

        // Rejects native expert in shadow bank.
        let err = build_shadow_expert_table(&[Some(4)], 0, 4, 96, EpExpertLayout::Interleaved)
            .unwrap_err();
        assert!(err.to_string().contains("native expert 4"), "{err}");
    }

    #[test]
    fn p2p_copy_failure_leaves_redirect_tables_and_controller_unchanged() {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        cfg.max_swaps_per_refresh = 2;
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);
        backend.fail_on_copy_index = Some(1);

        let mut counts = vec![1u64; 384];
        counts[1] = 1_000;
        counts[2] = 900;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();

        let plan = ctrl.plan_refresh().unwrap();
        assert_eq!(plan.swaps.len(), 2);
        let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
        assert!(err.to_string().contains("injected PCIe P2P copy failure"));
        // Copy #0 was enqueued before copy #1 failed, so apply_refresh_plan
        // drains the async DMA stream before returning, without publishing any table.
        assert_eq!(backend.sync_calls, 1);
        assert_eq!(backend.table_uploads, 0);
        assert_eq!(ctrl.refresh_epoch(), 0);
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[None, None]);
        assert!(backend.tables[0][0].iter().all(|&v| v == -1));
        backend.assert_tables_match_resident_weights();

        // Retry after clearing fault commits cleanly.
        backend.fail_on_copy_index = None;
        let receipt = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
        assert_eq!(receipt.swaps_applied, 2);
        assert_eq!(receipt.tables_uploaded, 1);
        assert_eq!(ctrl.refresh_epoch(), 1);
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(2)]);
        backend.assert_tables_match_resident_weights();
    }

    #[test]
    fn hysteresis_and_cooldown_prevent_swap_thrashing_under_noise() {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(1);
        cfg.num_layers = 1;
        cfg.ewma_alpha = 1.0;
        cfg.min_relative_gain = 0.20;
        cfg.cooldown_windows = 2;
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);

        // Window 1: expert 1 wins shadow slot 0 on rank 0.
        let mut counts = vec![1u64; 384];
        counts[1] = 1_000;
        counts[2] = 950;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let plan1 = ctrl.plan_refresh().unwrap();
        assert_eq!(plan1.swaps.len(), 1);
        assert_eq!(plan1.swaps[0].global_expert_id, 1);
        ctrl.apply_refresh_plan(&plan1, &mut backend).unwrap();

        // Window 2: expert 2 jumps to 1_500 (+50%), still blocked by cooldown (1 < 2).
        counts[1] = 1_000;
        counts[2] = 1_500;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        assert!(ctrl.plan_refresh().unwrap().is_empty());

        // Window 3: cooldown cleared, but expert 2 only +10% above expert 1 -> blocked by 20% hysteresis.
        counts[1] = 1_000;
        counts[2] = 1_100;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        assert!(ctrl.plan_refresh().unwrap().is_empty());

        // Window 4: expert 2 surges to +30% -> clean swap from expert 1 to expert 2.
        counts[1] = 1_000;
        counts[2] = 1_300;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let plan4 = ctrl.plan_refresh().unwrap();
        assert_eq!(plan4.swaps.len(), 1);
        assert_eq!(plan4.swaps[0].evicted_global_expert_id, Some(1));
        assert_eq!(plan4.swaps[0].global_expert_id, 2);
        ctrl.apply_refresh_plan(&plan4, &mut backend).unwrap();
        backend.assert_tables_match_resident_weights();
    }

    #[test]
    fn dsv41_40_layer_regime_shift_adapts_within_pcie_budget_and_cuts_remote_wire_traffic() {
        // Full DeepSeek-V4.1 40-layer x 4-rank x 384-expert geometry with K=4 shadow slots.
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(4);
        cfg.ewma_alpha = 0.50;
        cfg.cooldown_windows = 1;
        cfg.max_swaps_per_refresh = 16; // <= 11.2 ms max wave-boundary budget
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);

        // Regime A (Coding): each rank's hottest 4 remote experts are deterministic
        // per layer; seed initial static shadow slots on Regime A.
        let regime_counts = |layer: usize, rank: usize, hot_base: usize| -> Vec<u64> {
            let mut c = vec![10u64; 384];
            let mut assigned = 0usize;
            let mut probe = (hot_base + layer * 7) % 384;
            while assigned < 4 {
                if probe % 4 != rank {
                    c[probe] = 600 - (assigned as u64) * 40;
                    assigned += 1;
                }
                probe = (probe + 1) % 384;
            }
            c
        };

        // Converge on Regime A (40 layers * 4 ranks * 4 slots = 640 total shadow slots).
        for _step in 0..45 {
            for layer in 0..40 {
                for rank in 0..4 {
                    let c = regime_counts(layer, rank, 0);
                    ctrl.observe_routing_window(layer, rank, &c).unwrap();
                }
            }
            let plan = ctrl.plan_refresh().unwrap();
            assert!(plan.swaps.len() <= cfg.max_swaps_per_refresh);
            assert!(
                plan.total_estimated_transfer_us
                    <= (cfg.max_swaps_per_refresh as u64) * cfg.estimated_swap_us()
            );
            if !plan.is_empty() {
                ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
            }
        }
        backend.assert_tables_match_resident_weights();

        // Measure static Regime-A shadow table immediately after workload shifts
        // to Regime B (Math, disjoint hot experts starting at offset +160).
        let mut static_remote: u64 = 0;
        let mut static_deflected: u64 = 0;
        for layer in 0..40 {
            for rank in 0..4 {
                let c = regime_counts(layer, rank, 160);
                let m = ctrl.observe_routing_window(layer, rank, &c).unwrap();
                static_remote += m.remote_routed_tokens;
                static_deflected += m.shadow_hit_tokens;
            }
        }
        let static_bps = (u128::from(static_deflected) * 10_000 / u128::from(static_remote)) as u32;

        // Adapt online across Regime B windows within strict swap budget.
        for _step in 0..45 {
            for layer in 0..40 {
                for rank in 0..4 {
                    let c = regime_counts(layer, rank, 160);
                    ctrl.observe_routing_window(layer, rank, &c).unwrap();
                }
            }
            let plan = ctrl.plan_refresh().unwrap();
            assert!(plan.swaps.len() <= cfg.max_swaps_per_refresh);
            if !plan.is_empty() {
                ctrl.apply_refresh_plan(&plan, &mut backend).unwrap();
            }
        }
        backend.assert_tables_match_resident_weights();

        let mut adapted_remote: u64 = 0;
        let mut adapted_deflected: u64 = 0;
        for layer in 0..40 {
            for rank in 0..4 {
                let c = regime_counts(layer, rank, 160);
                let m = ctrl.observe_routing_window(layer, rank, &c).unwrap();
                adapted_remote += m.remote_routed_tokens;
                adapted_deflected += m.shadow_hit_tokens;
            }
        }
        let adapted_bps =
            (u128::from(adapted_deflected) * 10_000 / u128::from(adapted_remote)) as u32;

        // Static Regime-A table drops to background noise (< 3% deflected) on
        // Regime B; online EPLB recovers to > 40% remote PCIe traffic deflected
        // with zero CUDA-graph recapture.
        assert!(
            static_bps < 300,
            "expected static Regime-A table to miss on Regime B, got {static_bps} bps"
        );
        assert!(
            adapted_bps > 4_000,
            "expected online EPLB to deflect > 40% remote PCIe traffic on Regime B, got {adapted_bps} bps"
        );
        // Steady-state after full convergence: zero spurious swaps.
        assert!(ctrl.plan_refresh().unwrap().is_empty());
    }

    #[test]
    fn b12x_ep_shadow_python_oracle_fixture_parity() {
        // Independent oracle vectors generated directly by running
        // `flashinfer/experimental/b12x/comm/pcie/_ep_shadow.py`
        // (`up-flashinfer-lil@4b44cb2d7`) for W=4, L=4 (`total=16`).
        let interleaved_owners: [(usize, usize); 16] = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
        ];
        let contiguous_owners: [(usize, usize); 16] = [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 0),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 0),
            (3, 1),
            (3, 2),
            (3, 3),
        ];
        for ge in 0..16u32 {
            assert_eq!(
                native_expert_owner_and_slot(ge, 4, 4, EpExpertLayout::Interleaved).unwrap(),
                interleaved_owners[ge as usize]
            );
            assert_eq!(
                native_expert_owner_and_slot(ge, 4, 4, EpExpertLayout::Contiguous).unwrap(),
                contiguous_owners[ge as usize]
            );
        }

        // Exact `_ep_shadow.build_shadow_expert_map` outputs for both layouts.
        assert_eq!(
            build_shadow_expert_table(&[Some(12), Some(7)], 1, 4, 4, EpExpertLayout::Interleaved)
                .unwrap(),
            vec![-1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1, -1, 4, -1, -1, -1]
        );
        assert_eq!(
            build_shadow_expert_table(
                &[Some(0), Some(1), Some(3)],
                2,
                4,
                4,
                EpExpertLayout::Interleaved
            )
            .unwrap(),
            vec![4, 5, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
        );
        assert_eq!(
            build_shadow_expert_table(&[Some(13), Some(9)], 1, 4, 4, EpExpertLayout::Contiguous)
                .unwrap(),
            vec![-1, -1, -1, -1, -1, -1, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1]
        );
        assert_eq!(
            build_shadow_expert_table(
                &[Some(0), Some(1), Some(2)],
                2,
                4,
                4,
                EpExpertLayout::Contiguous
            )
            .unwrap(),
            vec![4, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
        );
    }

    #[test]
    fn occupied_slot_phase1_failure_pre_quiesces_and_prevents_live_weight_corruption() {
        // Reproduces `#2375 rev 9336` NOTE 1: occupied slots [Some(1), Some(2)]
        // are overwritten by [Some(5), Some(6)] while immediate async DMA writes
        // slot 0 and fails on slot 1. Pre-quiesce must clear both occupied target
        // slots to `-1` before Phase 1 so device tables never point at overwritten HBM.
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        cfg.ewma_alpha = 1.0;
        cfg.cooldown_windows = 0;
        cfg.max_swaps_per_refresh = 2;
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);
        backend.immediate_copy_write = true;

        // First populate slots [Some(1), Some(2)].
        let mut counts = vec![1u64; 384];
        counts[1] = 1_000;
        counts[2] = 900;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let p1 = ctrl.plan_refresh().unwrap();
        ctrl.apply_refresh_plan(&p1, &mut backend).unwrap();
        backend.assert_tables_match_resident_weights();
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(2)]);

        // Now shift demand to experts 5 and 6, and inject a Phase-1 failure on the 2nd swap.
        counts[1] = 10;
        counts[2] = 10;
        counts[5] = 2_000;
        counts[6] = 1_800;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let p2 = ctrl.plan_refresh().unwrap();
        assert_eq!(p2.swaps.len(), 2);
        backend.fail_on_copy_index = Some(backend.copies_attempted + 1);

        let err = ctrl.apply_refresh_plan(&p2, &mut backend).unwrap_err();
        assert!(err.to_string().contains("injected PCIe P2P copy failure"));
        // Even though copy #0 immediately overwrote slot 0's weight tag in HBM,
        // Phase-0 quiesce disabled both occupied target slots before Phase 1!
        backend.assert_tables_match_resident_weights();
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[None, None]);
        assert!(backend.tables[0][0].iter().all(|&v| v == -1));
    }

    #[test]
    fn phase3_partial_upload_failure_rolls_back_earlier_device_tables() {
        // Reproduces `#2375 rev 9336` NOTE 2: two ranks get table patches in Phase 3;
        // the 2nd upload fails -> 1st upload must roll back cleanly to pre-Phase-3 state.
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(1);
        cfg.num_layers = 1;
        cfg.max_swaps_per_refresh = 2;
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);

        let mut c0 = vec![1u64; 384];
        c0[1] = 1_000;
        let mut c1 = vec![1u64; 384];
        c1[2] = 1_000;
        ctrl.observe_routing_window(0, 0, &c0).unwrap();
        ctrl.observe_routing_window(0, 1, &c1).unwrap();

        let plan = ctrl.plan_refresh().unwrap();
        assert_eq!(plan.table_patches.len(), 2);
        // Fail the 2nd Phase-3 upload (index 1).
        backend.fail_on_upload_index = Some(1);
        let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
        assert!(err
            .to_string()
            .contains("injected shadow table upload failure"));
        assert_eq!(ctrl.refresh_epoch(), 0);
        // Both ranks' device tables must be rolled back to all `-1`, matching host.
        assert!(backend.tables[0][0].iter().all(|&v| v == -1));
        assert!(backend.tables[0][1].iter().all(|&v| v == -1));
        backend.assert_tables_match_resident_weights();
    }

    #[test]
    fn malformed_plan_rejected_before_any_device_transfer_and_memory_table_validates() {
        // Reproduces `#2375 rev 9336` NOTE 3: malformed table_patch slots or
        // mismatched table bytes fail closed before any copy or upload.
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        let mut ctrl = ShadowEplbController::new(cfg.clone(), None).unwrap();
        let mut backend = MockShadowP2pBackend::new(&cfg);

        let mut counts = vec![1u64; 384];
        counts[1] = 1_000;
        ctrl.observe_routing_window(0, 0, &counts).unwrap();
        let mut bad_plan = ctrl.plan_refresh().unwrap();
        // Corrupt patch.slots to contain out-of-range expert ID 9999.
        bad_plan.table_patches[0].slots[0] = Some(9_999);
        assert!(ctrl.apply_refresh_plan(&bad_plan, &mut backend).is_err());
        assert_eq!(backend.copies_attempted, 0);
        assert_eq!(backend.table_uploads, 0);

        // Corrupt shadow_local_expert_id to disagree with valid slots.
        let mut bad_table = ctrl.plan_refresh().unwrap();
        bad_table.table_patches[0].shadow_local_expert_id[1] = -1;
        assert!(ctrl.apply_refresh_plan(&bad_table, &mut backend).is_err());
        assert_eq!(backend.copies_attempted, 0);
        assert_eq!(backend.table_uploads, 0);

        // Verify `ShadowEplbConfig::from_parallelism` and `ShadowRankMemoryTable`
        // multi-plane VA resolution & bounds validation (`rev 9336` NOTE 5).
        let shadow = ember_core::EpShadowContract::new(
            4,
            ember_core::EpShadowSelection::RouterCorrectionBias,
            None,
        )
        .unwrap();
        let par = ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_shadow(Some(shadow))
        .unwrap();
        let derived = ShadowEplbConfig::from_parallelism(&par, 1, 96)
            .unwrap()
            .expect("shadow config derived");
        assert_eq!(derived.shadow_slots_per_rank, 4);
        assert_eq!(derived.world_size, 4);

        let mut bindings = Vec::new();
        for rank in 0..4 {
            bindings.push(ShadowLayerRankBinding {
                layer: 0,
                rank,
                ctx: 0x100 + rank as u64,
                stream: 0x200 + rank as u64,
                planes: vec![
                    ShadowExpertPlaneSpan {
                        base_va: 0x1000_0000 + (rank as u64) * 0x100_0000,
                        expert_stride_bytes: 16_384,
                        num_slots: 100,
                    },
                    ShadowExpertPlaneSpan {
                        base_va: 0x2000_0000 + (rank as u64) * 0x100_0000,
                        expert_stride_bytes: 2_048,
                        num_slots: 100,
                    },
                ],
                shadow_table_va: 0x3000_0000 + (rank as u64) * 0x10_0000,
                shadow_table_bytes: 384 * 4,
            });
        }
        let table = ShadowRankMemoryTable::new(&derived, bindings).unwrap();
        assert_eq!(table.min_slots(), 100);
        assert_eq!(table.total_experts(), 384);

        let swap = ShadowExpertSwap {
            layer: 0,
            dst_rank: 0,
            src_rank: 1,
            src_native_slot: 3,
            dst_shadow_slot: 2,
            dst_local_moe_slot: 98,
            global_expert_id: 13,
            evicted_global_expert_id: None,
            candidate_ewma: 100.0,
            evicted_ewma: 0.0,
            marginal_ewma_gain: 100.0,
            transfer_bytes: 18_432,
            estimated_transfer_us: 1,
        };
        let ops = table.resolve_swap_planes(&swap).unwrap();
        assert_eq!(ops.len(), 2);
        assert_eq!(
            ops[0],
            (
                0x1000_0000 + 98 * 16_384,
                0x100,
                0x1100_0000 + 3 * 16_384,
                0x101,
                16_384
            )
        );
        assert_eq!(
            ops[1],
            (
                0x2000_0000 + 98 * 2_048,
                0x100,
                0x2100_0000 + 3 * 2_048,
                0x101,
                2_048
            )
        );
    }

    #[test]
    fn decode_shadow_expert_slots_roundtrips_and_rejects_malformed_tables() {
        for layout in [EpExpertLayout::Interleaved, EpExpertLayout::Contiguous] {
            let expected = match layout {
                EpExpertLayout::Interleaved => vec![Some(1), None, Some(7), Some(10)],
                EpExpertLayout::Contiguous => vec![Some(96), None, Some(192), Some(288)],
            };
            let table = build_shadow_expert_table(&expected, 0, 4, 96, layout).unwrap();
            let decoded = decode_shadow_expert_slots(&table, 0, 4, 96, 4, layout).unwrap();
            assert_eq!(decoded, expected);

            // Reject native expert entry on rank 0.
            let mut bad_native = table.clone();
            bad_native[0] = 96;
            assert!(decode_shadow_expert_slots(&bad_native, 0, 4, 96, 4, layout).is_err());

            // Reject out-of-range local slot (>= local_experts + shadow_slots).
            let mut bad_oob = table.clone();
            let remote_idx = if layout == EpExpertLayout::Interleaved {
                2
            } else {
                97
            };
            bad_oob[remote_idx] = 100;
            assert!(decode_shadow_expert_slots(&bad_oob, 0, 4, 96, 4, layout).is_err());

            // Reject duplicate shadow slot mapping.
            let mut bad_dup = table.clone();
            bad_dup[remote_idx] = 96;
            assert!(decode_shadow_expert_slots(&bad_dup, 0, 4, 96, 4, layout).is_err());
        }
    }

    #[test]
    fn phase0_quiesce_failure_rolls_back_already_quiesced_banks_cleanly() {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        cfg.world_size = 2;
        cfg.local_experts = 4;
        cfg.ewma_alpha = 1.0;
        cfg.min_relative_gain = 1.05;
        cfg.min_remote_share = 0.01;
        cfg.cooldown_windows = 0;
        cfg.max_swaps_per_refresh = 4;

        // Seed both ranks with occupied shadow slots so Phase 0b must quiesce
        // two banks: (layer=0, rank=0) and (layer=0, rank=1).
        let init = vec![vec![vec![Some(1), Some(3)], vec![Some(0), Some(2)]]];
        let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
        let mut c0 = vec![0u64; 8];
        c0[5] = 1_000;
        c0[1] = 10;
        c0[3] = 10;
        let mut c1 = vec![0u64; 8];
        c1[4] = 1_000;
        c1[0] = 10;
        c1[2] = 10;
        ctrl.observe_routing_window(0, 0, &c0).unwrap();
        ctrl.observe_routing_window(0, 1, &c1).unwrap();
        let plan = ctrl.plan_refresh().unwrap();
        assert_eq!(plan.swaps.len(), 2);

        struct QuiesceFailBackend {
            uploads: Vec<(usize, usize, Vec<i32>)>,
            calls: usize,
            fail_calls: Vec<usize>,
            sync_calls: usize,
        }
        impl ShadowP2pBackend for QuiesceFailBackend {
            fn copy_expert_peer_async(&mut self, _swap: &ShadowExpertSwap) -> Result<()> {
                bail!("Phase 1 must never execute when Phase 0b quiesce fails");
            }
            fn sync_all_ranks(&mut self) -> Result<()> {
                self.sync_calls += 1;
                Ok(())
            }
            fn upload_shadow_table(
                &mut self,
                layer: usize,
                rank: usize,
                table: &[i32],
            ) -> Result<()> {
                let call = self.calls;
                self.calls += 1;
                if self.fail_calls.contains(&call) {
                    bail!("injected Phase-0b upload failure at call #{call}");
                }
                self.uploads.push((layer, rank, table.to_vec()));
                Ok(())
            }
        }

        // Case 1: Fail on the second Phase-0b upload (call #1); rollback (call #2)
        // succeeds, re-uploading rank 0's intact pre-quiesce table and restoring host slots.
        let mut backend = QuiesceFailBackend {
            uploads: Vec::new(),
            calls: 0,
            fail_calls: vec![1],
            sync_calls: 0,
        };
        let err = ctrl.apply_refresh_plan(&plan, &mut backend).unwrap_err();
        assert!(err.to_string().contains("injected Phase-0b upload failure"));
        assert_eq!(ctrl.refresh_epoch(), 0);
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
        assert_eq!(ctrl.resident_slots(0, 1).unwrap(), &[Some(0), Some(2)]);
        assert_eq!(backend.uploads.len(), 3);
        let expected_r0 =
            build_shadow_expert_table(&[Some(1), Some(3)], 0, 2, 4, EpExpertLayout::Interleaved)
                .unwrap();
        let expected_r1 =
            build_shadow_expert_table(&[Some(0), Some(2)], 1, 2, 4, EpExpertLayout::Interleaved)
                .unwrap();
        assert_eq!(backend.uploads[1], (0, 1, expected_r1));
        assert_eq!(backend.uploads[2], (0, 0, expected_r0));
        assert!(backend.sync_calls >= 1);

        // Case 2: Both second Phase-0b upload (call #1) and rollback (call #2) fail;
        // rollback #2 targets rank 1 while rank 0's rollback (#3) succeeds.
        let mut backend2 = QuiesceFailBackend {
            uploads: Vec::new(),
            calls: 0,
            fail_calls: vec![1, 2],
            sync_calls: 0,
        };
        let err2 = ctrl.apply_refresh_plan(&plan, &mut backend2).unwrap_err();
        assert!(
            err2.to_string()
                .contains("1 quiesce rollback upload(s) failed"),
            "err2={err2}"
        );
        assert_eq!(ctrl.refresh_epoch(), 0);
        assert_eq!(ctrl.resident_slots(0, 0).unwrap(), &[Some(1), Some(3)]);
        assert_eq!(ctrl.resident_slots(0, 1).unwrap(), &[Some(0), Some(2)]);
    }

    #[test]
    fn discover_shadow_rank_bindings_handles_fixed_stride_and_fails_closed_on_csf() {
        fn mk_alloc(name: &str, va: u64, size: u64) -> ember_core::plan::Allocation {
            ember_core::plan::Allocation {
                name: name.to_string(),
                va,
                size,
                declared: size,
                storage: String::new(),
                extents: 1,
                stored: size,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }
        }

        let ep_shadow =
            EpShadowContract::new(4, ember_core::EpShadowSelection::RouterCorrectionBias, None)
                .unwrap();
        let slots = 96 + 4; // local_experts=96, shadow_k=4

        // Fixed-stride NVFP4/MXFP4 plan starting at MoE layer 3 (skipping dense layers 0..3).
        let mut plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![
                mk_alloc(
                    "weights.layers[3].experts.shadow_local_expert_id",
                    0x1000_0000,
                    384 * 4,
                ),
                mk_alloc(
                    "weights.layers[3].experts.experts.w1_fp4",
                    0x2000_0000,
                    slots * 4096,
                ),
                mk_alloc(
                    "weights.layers[3].experts.experts.w1_blockscale",
                    0x2800_0000,
                    slots * 256,
                ),
                mk_alloc(
                    "weights.layers[3].experts.experts.w2_fp4",
                    0x3000_0000,
                    slots * 2048,
                ),
                mk_alloc(
                    "weights.layers[3].experts.experts.w2_blockscale",
                    0x3800_0000,
                    slots * 128,
                ),
                mk_alloc(
                    "weights.layers[4].experts.shadow_local_expert_id",
                    0x1100_0000,
                    384 * 4,
                ),
                mk_alloc(
                    "weights.layers[4].experts.experts.w1_fp4",
                    0x2100_0000,
                    slots * 4096,
                ),
                mk_alloc(
                    "weights.layers[4].experts.experts.w1_blockscale",
                    0x2900_0000,
                    slots * 256,
                ),
                mk_alloc(
                    "weights.layers[4].experts.experts.w2_fp4",
                    0x3100_0000,
                    slots * 2048,
                ),
                mk_alloc(
                    "weights.layers[4].experts.experts.w2_blockscale",
                    0x3900_0000,
                    slots * 128,
                ),
            ],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 0,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: Vec::new(),
            violations: Vec::new(),
            notes: Vec::new(),
        };

        let disc = discover_shadow_rank_bindings_from_plan(&plan, 1, 4, 0xCA01, 0x5101, ep_shadow)
            .unwrap();
        match disc {
            ShadowRankDiscovery::AdaptiveReady(reg) => {
                assert_eq!(reg.rank, 1);
                assert_eq!(reg.total_experts, 384);
                assert_eq!(reg.local_experts, 96);
                assert_eq!(reg.shadow_slots_per_rank, 4);
                assert_eq!(reg.model_layer_ids, vec![3, 4]);
                assert_eq!(reg.planes_per_layer, 4);
                assert_eq!(reg.bytes_per_expert_layer, 4096 + 256 + 2048 + 128);
                assert_eq!(reg.bindings.len(), 2);
                assert_eq!(reg.bindings[0].layer, 0);
                assert_eq!(reg.bindings[1].layer, 1);
            }
            ShadowRankDiscovery::StaticOnly(reason) => {
                panic!("expected AdaptiveReady, got StaticOnly({reason})");
            }
        }

        // Variable-stride CSF payload fails closed to StaticOnly.
        plan.allocations.push(mk_alloc(
            "weights.layers[3].experts.experts.w13_csf_payload",
            0x4000_0000,
            123_456,
        ));
        let disc_csf =
            discover_shadow_rank_bindings_from_plan(&plan, 1, 4, 0xCA01, 0x5101, ep_shadow)
                .unwrap();
        assert!(matches!(
            disc_csf,
            ShadowRankDiscovery::StaticOnly(ref r) if r.contains("csf_payload")
        ));

        // Legacy plan with no named shadow allocations also returns StaticOnly.
        plan.allocations.clear();
        let disc_empty =
            discover_shadow_rank_bindings_from_plan(&plan, 0, 4, 0xCA00, 0x5100, ep_shadow)
                .unwrap();
        assert!(matches!(disc_empty, ShadowRankDiscovery::StaticOnly(_)));
    }

    #[test]
    fn discover_shadow_rank_bindings_fails_closed_on_zero_va_or_zero_size_plane() {
        fn mk_alloc(name: &str, va: u64, size: u64) -> ember_core::plan::Allocation {
            ember_core::plan::Allocation {
                name: name.to_string(),
                va,
                size,
                declared: size,
                storage: String::new(),
                extents: 1,
                stored: size,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }
        }

        let ep_shadow =
            EpShadowContract::new(4, ember_core::EpShadowSelection::RouterCorrectionBias, None)
                .unwrap();
        let slots = 96 + 4;
        let base_allocs = vec![
            mk_alloc(
                "weights.layers[3].experts.shadow_local_expert_id",
                0x1000_0000,
                384 * 4,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w1_fp4",
                0x2000_0000,
                slots * 4096,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w1_blockscale",
                0x2800_0000,
                slots * 256,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w2_fp4",
                0x3000_0000,
                slots * 2048,
            ),
            mk_alloc(
                "weights.layers[3].experts.experts.w2_blockscale",
                0x3800_0000,
                slots * 128,
            ),
            // `_stream` and `_dummy` suffixes stay ignored even with zero VA/size.
            mk_alloc("weights.layers[3].experts.experts.aux_stream", 0, 0),
            mk_alloc("weights.layers[3].experts.experts.aux_dummy", 0, 0),
        ];

        let mk_plan = |allocations: Vec<ember_core::plan::Allocation>| LoadPlan {
            reservations: Vec::new(),
            allocations,
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 0,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: Vec::new(),
            violations: Vec::new(),
            notes: Vec::new(),
        };

        let ok = discover_shadow_rank_bindings_from_plan(
            &mk_plan(base_allocs.clone()),
            0,
            4,
            0xCA00,
            0x5100,
            ep_shadow,
        )
        .unwrap();
        assert!(matches!(ok, ShadowRankDiscovery::AdaptiveReady(_)));

        // Zero VA on a real expert plane must fail closed to StaticOnly (never drop the plane).
        let mut zero_va = base_allocs.clone();
        zero_va.push(mk_alloc(
            "weights.layers[3].experts.experts.w2_alphas",
            0,
            slots * 4,
        ));
        let disc_zero_va = discover_shadow_rank_bindings_from_plan(
            &mk_plan(zero_va),
            0,
            4,
            0xCA00,
            0x5100,
            ep_shadow,
        )
        .unwrap();
        assert!(matches!(
            disc_zero_va,
            ShadowRankDiscovery::StaticOnly(ref r) if r.contains("w2_alphas") && r.contains("unmapped or empty")
        ));

        // Zero size on a real expert plane must likewise fail closed to StaticOnly.
        let mut zero_size = base_allocs;
        zero_size.push(mk_alloc(
            "weights.layers[3].experts.experts.w2_scale",
            0x3000_0000,
            0,
        ));
        let disc_zero_size = discover_shadow_rank_bindings_from_plan(
            &mk_plan(zero_size),
            0,
            4,
            0xCA00,
            0x5100,
            ep_shadow,
        )
        .unwrap();
        assert!(matches!(
            disc_zero_size,
            ShadowRankDiscovery::StaticOnly(ref r) if r.contains("w2_scale") && r.contains("unmapped or empty")
        ));
    }

    #[test]
    fn cuda_shadow_p2p_backend_validates_rank_contexts_and_table_bounds() {
        let mut bindings = Vec::new();
        for rank in 0..2 {
            bindings.push(ShadowLayerRankBinding {
                layer: 0,
                rank,
                ctx: 0x100 + rank as u64,
                stream: 0x200 + rank as u64,
                planes: vec![ShadowExpertPlaneSpan {
                    base_va: 0x1000_0000 + (rank as u64) * 0x1000_0000,
                    expert_stride_bytes: 4096,
                    num_slots: 6,
                }],
                shadow_table_va: 0x4000_0000 + (rank as u64) * 0x1000,
                shadow_table_bytes: 8 * SHADOW_TABLE_ENTRY_BYTES,
            });
        }
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        cfg.world_size = 2;
        cfg.local_experts = 4;
        let table = ShadowRankMemoryTable::new(&cfg, bindings).unwrap();

        // Rank count mismatch and context handle mismatch must fail closed.
        assert!(validate_cuda_rank_contexts(&table, &[0x100]).is_err());
        assert!(validate_cuda_rank_contexts(&table, &[0x100, 0x999]).is_err());
        assert!(validate_cuda_rank_contexts(&table, &[0x100, 0x101]).is_ok());
        assert!(validate_cuda_rank_contexts(&table, &[0, 0]).is_ok());

        // Table length mismatch fails closed; valid table encodes little-endian i32s.
        let bad_len = encode_shadow_table_upload(&table, 0, 0, &[0i32; 4]);
        assert!(bad_len
            .unwrap_err()
            .to_string()
            .contains("!= total_experts 8"));
        let (stream, va, bytes) =
            encode_shadow_table_upload(&table, 0, 1, &[-1, 0, 1, 2, 3, 4, 5, -1]).unwrap();
        assert_eq!(stream, 0x201);
        assert_eq!(va, 0x4000_1000);
        assert_eq!(bytes.len(), 8 * SHADOW_TABLE_ENTRY_BYTES);
        assert_eq!(i32::from_le_bytes(bytes[0..4].try_into().unwrap()), -1);
        assert_eq!(i32::from_le_bytes(bytes[20..24].try_into().unwrap()), 4);
    }

    #[test]
    #[ignore = "CPU release microbenchmark suite for ShadowEplbController"]
    fn bench_shadow_eplb_suite() {
        fn mix(h: u64, v: u64) -> u64 {
            let z = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z ^ (z >> 32)
        }

        fn make_initial_slots(cfg: &ShadowEplbConfig) -> Vec<Vec<Vec<Option<u32>>>> {
            let total = cfg.total_experts().unwrap();
            let k = cfg.shadow_slots_per_rank;
            let mut out = Vec::with_capacity(cfg.num_layers);
            for layer in 0..cfg.num_layers {
                let mut rank_vec = Vec::with_capacity(cfg.world_size);
                for rank in 0..cfg.world_size {
                    let mut slots = Vec::with_capacity(k);
                    let mut ge = ((layer * 17 + rank * 31) % total) as u32;
                    while slots.len() < k {
                        let (owner, _) = native_expert_owner_and_slot(
                            ge,
                            cfg.world_size,
                            cfg.local_experts,
                            cfg.expert_layout,
                        )
                        .unwrap();
                        if owner != rank && !slots.contains(&Some(ge)) {
                            slots.push(Some(ge));
                        }
                        ge = ((ge as usize + 1) % total) as u32;
                    }
                    rank_vec.push(slots);
                }
                out.push(rank_vec);
            }
            out
        }

        fn make_histograms(cfg: &ShadowEplbConfig, seed: u64) -> Vec<Vec<u64>> {
            let total = cfg.total_experts().unwrap();
            let banks = cfg.num_layers * cfg.world_size;
            let mut out = Vec::with_capacity(banks);
            for b in 0..banks {
                let mut h = vec![0u64; total];
                let mut st = seed ^ ((b as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                for (ge, cell) in h.iter_mut().enumerate() {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = st >> 33;
                    // Realistic skewed MoE routing: ~15% zero, ~5% very hot, rest moderate
                    *cell = if r.is_multiple_of(7) {
                        0
                    } else if (ge + b * 13).is_multiple_of(23) {
                        200 + (r % 800)
                    } else {
                        1 + (r % 45)
                    };
                }
                out.push(h);
            }
            out
        }

        fn hash_plan(mut ck: u64, plan: &ShadowRefreshPlan) -> u64 {
            ck = mix(ck, plan.swaps.len() as u64);
            ck = mix(ck, plan.table_patches.len() as u64);
            ck = mix(ck, plan.total_transfer_bytes);
            for s in &plan.swaps {
                ck = mix(ck, s.layer as u64);
                ck = mix(ck, s.dst_rank as u64);
                ck = mix(ck, s.dst_shadow_slot as u64);
                ck = mix(ck, u64::from(s.global_expert_id));
                ck = mix(ck, s.marginal_ewma_gain.to_bits());
            }
            ck
        }

        // 1. eplb_observe_dsv41_58L_4R_384E_K16_interleaved (20 fleet windows = 4,640 bank observes)
        {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(16);
            cfg.expert_layout = EpExpertLayout::Interleaved;
            let init = make_initial_slots(&cfg);
            let hists = make_histograms(&cfg, 0x1111);
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _w in 0..20 {
                    for layer in 0..cfg.num_layers {
                        for rank in 0..cfg.world_size {
                            let m = ctrl
                                .observe_routing_window(
                                    layer,
                                    rank,
                                    &hists[layer * cfg.world_size + rank],
                                )
                                .unwrap();
                            ck = mix(ck, m.shadow_hit_tokens);
                            ck = mix(ck, m.wire_remote_tokens);
                            ck = mix(ck, u64::from(m.remote_deflected_bps));
                        }
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH eplb_observe_dsv41_58L_4R_384E_K16_interleaved: median={:.3} us/window runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 2. eplb_observe_dsv41_58L_4R_384E_K32_contiguous (20 fleet windows)
        {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
            cfg.expert_layout = EpExpertLayout::Contiguous;
            let init = make_initial_slots(&cfg);
            let hists = make_histograms(&cfg, 0x2222);
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _w in 0..20 {
                    for layer in 0..cfg.num_layers {
                        for rank in 0..cfg.world_size {
                            let m = ctrl
                                .observe_routing_window(
                                    layer,
                                    rank,
                                    &hists[layer * cfg.world_size + rank],
                                )
                                .unwrap();
                            ck = mix(ck, m.shadow_hit_tokens);
                            ck = mix(ck, m.wire_remote_tokens);
                            ck = mix(ck, u64::from(m.remote_deflected_bps));
                        }
                    }
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH eplb_observe_dsv41_58L_4R_384E_K32_contiguous: median={:.3} us/window runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 3. eplb_plan_refresh_dsv41_58L_4R_384E_K16_steady (200 refreshes)
        {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(16);
            cfg.max_swaps_per_refresh = 8;
            let init = make_initial_slots(&cfg);
            let hists = make_histograms(&cfg, 0x3333);
            let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            for layer in 0..cfg.num_layers {
                for rank in 0..cfg.world_size {
                    let _ = ctrl
                        .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                        .unwrap();
                }
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _ in 0..200 {
                    let plan = ctrl.plan_refresh().unwrap();
                    ck = hash_plan(ck, &plan);
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH eplb_plan_refresh_dsv41_58L_4R_384E_K16_steady: median={:.3} us/plan runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 4. eplb_plan_refresh_dsv41_58L_4R_384E_K32_burst (100 refreshes)
        {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
            cfg.expert_layout = EpExpertLayout::Contiguous;
            cfg.max_swaps_per_refresh = 16;
            let init = make_initial_slots(&cfg);
            let hists = make_histograms(&cfg, 0x4444);
            let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            for layer in 0..cfg.num_layers {
                for rank in 0..cfg.world_size {
                    let _ = ctrl
                        .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                        .unwrap();
                }
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    let plan = ctrl.plan_refresh().unwrap();
                    ck = hash_plan(ck, &plan);
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH eplb_plan_refresh_dsv41_58L_4R_384E_K32_burst: median={:.3} us/plan runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }

        // 5. eplb_plan_refresh_64L_8R_512E_K32_wide (50 refreshes)
        {
            let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(32);
            cfg.num_layers = 64;
            cfg.world_size = 8;
            cfg.local_experts = 64;
            cfg.max_swaps_per_refresh = 16;
            let init = make_initial_slots(&cfg);
            let hists = make_histograms(&cfg, 0x5555);
            let mut ctrl = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
            for layer in 0..cfg.num_layers {
                for rank in 0..cfg.world_size {
                    let _ = ctrl
                        .observe_routing_window(layer, rank, &hists[layer * cfg.world_size + rank])
                        .unwrap();
                }
            }
            let mut times = [0.0f64; 5];
            let mut last_ck = 0u64;
            for slot in &mut times {
                let mut ck = 0u64;
                let t0 = std::time::Instant::now();
                for _ in 0..50 {
                    let plan = ctrl.plan_refresh().unwrap();
                    ck = hash_plan(ck, &plan);
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
                last_ck = ck;
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH eplb_plan_refresh_64L_8R_512E_K32_wide: median={:.3} us/plan runs={:.3?} ck={:#018x}",
                times[2], times, last_ck
            );
        }
    }

    /// Assert exact bijection between `bank.slots` and `bank.shadow_mask` on every bank.
    fn assert_shadow_mask_invariants(ctrl: &ShadowEplbController) {
        let total = ctrl.total_experts;
        for (bank_idx, bank) in ctrl.banks.iter().enumerate() {
            for ge in 0..total {
                let in_slots = bank.slots.contains(&Some(ge as u32));
                assert_eq!(
                    bank.contains_expert(ge as u32),
                    in_slots,
                    "shadow_mask mismatch at bank={bank_idx} ge={ge}"
                );
            }
            let popcnt: u32 = bank.shadow_mask.iter().map(|w| w.count_ones()).sum();
            let occupied = bank.slots.iter().filter(|s| s.is_some()).count() as u32;
            assert_eq!(
                popcnt, occupied,
                "shadow_mask popcount mismatch at bank={bank_idx}"
            );
        }
    }

    #[test]
    fn shadow_eplb_differential_oracle_and_bitset_invariants() {
        /// Brute-force reference implementation matching the original unoptimized
        /// `observe_routing_window` and full-sort `plan_refresh` semantics.
        struct RefController {
            cfg: ShadowEplbConfig,
            total: usize,
            slots: Vec<Vec<Option<u32>>>,
            ewma: Vec<Vec<f64>>,
            windows: Vec<u64>,
            last_swap: Vec<Option<u64>>,
            epoch: u64,
        }
        impl RefController {
            fn new(cfg: ShadowEplbConfig, init: &[Vec<Vec<Option<u32>>>]) -> Self {
                let total = cfg.total_experts().unwrap();
                let mut slots = Vec::new();
                for layer in init {
                    for rank_slots in layer {
                        slots.push(rank_slots.clone());
                    }
                }
                let n = slots.len();
                Self {
                    cfg,
                    total,
                    slots,
                    ewma: vec![vec![0.0; total]; n],
                    windows: vec![0; n],
                    last_swap: vec![None; n],
                    epoch: 0,
                }
            }
            fn observe(
                &mut self,
                layer: usize,
                rank: usize,
                counts: &[u64],
            ) -> ShadowWindowMetrics {
                let idx = layer * self.cfg.world_size + rank;
                let first = self.windows[idx] == 0;
                let mut total_routed = 0u64;
                let mut native_local = 0u64;
                let mut remote_routed = 0u64;
                let mut shadow_hit = 0u64;
                for (ge, &c) in counts.iter().enumerate() {
                    let cf = c as f64;
                    if first {
                        self.ewma[idx][ge] = cf;
                    } else {
                        self.ewma[idx][ge] = self.cfg.ewma_alpha * cf
                            + (1.0 - self.cfg.ewma_alpha) * self.ewma[idx][ge];
                    }
                    if c == 0 {
                        continue;
                    }
                    total_routed = total_routed.saturating_add(c);
                    let owner = match self.cfg.expert_layout {
                        EpExpertLayout::Interleaved => ge % self.cfg.world_size,
                        EpExpertLayout::Contiguous => ge / self.cfg.local_experts,
                    };
                    if owner == rank {
                        native_local = native_local.saturating_add(c);
                    } else {
                        remote_routed = remote_routed.saturating_add(c);
                        if self.slots[idx].contains(&Some(ge as u32)) {
                            shadow_hit = shadow_hit.saturating_add(c);
                        }
                    }
                }
                let wire_remote = remote_routed.saturating_sub(shadow_hit);
                let bps = if remote_routed == 0 {
                    0
                } else {
                    u32::try_from(u128::from(shadow_hit) * 10_000 / u128::from(remote_routed))
                        .unwrap_or(10_000)
                };
                self.windows[idx] += 1;
                ShadowWindowMetrics {
                    total_routed_tokens: total_routed,
                    native_local_tokens: native_local,
                    remote_routed_tokens: remote_routed,
                    shadow_hit_tokens: shadow_hit,
                    wire_remote_tokens: wire_remote,
                    remote_deflected_bps: bps,
                }
            }
            fn plan(&self) -> ShadowRefreshPlan {
                let next_epoch = self.epoch + 1;
                let swap_us = self.cfg.estimated_swap_us();
                let mut proposals = Vec::new();
                for layer in 0..self.cfg.num_layers {
                    for rank in 0..self.cfg.world_size {
                        let idx = layer * self.cfg.world_size + rank;
                        if self.windows[idx] == 0
                            || self.last_swap[idx]
                                .is_some_and(|l| self.windows[idx] - l < self.cfg.cooldown_windows)
                        {
                            continue;
                        }
                        let mut total_remote = 0.0f64;
                        let mut unshadowed = Vec::new();
                        for ge in 0..self.total {
                            let owner = match self.cfg.expert_layout {
                                EpExpertLayout::Interleaved => ge % self.cfg.world_size,
                                EpExpertLayout::Contiguous => ge / self.cfg.local_experts,
                            };
                            if owner == rank {
                                continue;
                            }
                            let s = self.ewma[idx][ge];
                            total_remote += s;
                            if s > 0.0 && !self.slots[idx].contains(&Some(ge as u32)) {
                                unshadowed.push((s, ge as u32));
                            }
                        }
                        if total_remote <= 0.0 || unshadowed.is_empty() {
                            continue;
                        }
                        unshadowed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let mut res: Vec<(f64, usize, Option<u32>)> = self.slots[idx]
                            .iter()
                            .enumerate()
                            .map(|(si, &ge)| {
                                (ge.map_or(0.0, |id| self.ewma[idx][id as usize]), si, ge)
                            })
                            .collect();
                        res.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        let min_abs = total_remote * self.cfg.min_remote_share;
                        for i in 0..unshadowed.len().min(res.len()) {
                            let (ce, cge) = unshadowed[i];
                            let (ee, si, ege) = res[i];
                            if ce < min_abs {
                                break;
                            }
                            let ok = match ege {
                                None => ce > 0.0,
                                Some(_) => ce >= ee * (1.0 + self.cfg.min_relative_gain),
                            };
                            if !ok || ce - ee <= 0.0 {
                                continue;
                            }
                            let (sr, sn) = native_expert_owner_and_slot(
                                cge,
                                self.cfg.world_size,
                                self.cfg.local_experts,
                                self.cfg.expert_layout,
                            )
                            .unwrap();
                            proposals.push(ShadowExpertSwap {
                                layer,
                                dst_rank: rank,
                                src_rank: sr,
                                src_native_slot: sn,
                                dst_shadow_slot: si,
                                dst_local_moe_slot: self.cfg.local_experts + si,
                                global_expert_id: cge,
                                evicted_global_expert_id: ege,
                                candidate_ewma: ce,
                                evicted_ewma: ee,
                                marginal_ewma_gain: ce - ee,
                                transfer_bytes: self.cfg.expert_bytes,
                                estimated_transfer_us: swap_us,
                            });
                        }
                    }
                }
                proposals.sort_by(|a, b| {
                    b.marginal_ewma_gain
                        .total_cmp(&a.marginal_ewma_gain)
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.dst_rank.cmp(&b.dst_rank))
                        .then_with(|| a.dst_shadow_slot.cmp(&b.dst_shadow_slot))
                        .then_with(|| a.global_expert_id.cmp(&b.global_expert_id))
                });
                proposals.truncate(self.cfg.max_swaps_per_refresh);
                if proposals.is_empty() {
                    return ShadowRefreshPlan {
                        epoch: next_epoch,
                        ..ShadowRefreshPlan::default()
                    };
                }
                let mut touched: Vec<(usize, usize)> =
                    proposals.iter().map(|s| (s.layer, s.dst_rank)).collect();
                touched.sort_unstable();
                touched.dedup();
                let mut patches = Vec::new();
                for (l, r) in touched {
                    let mut ns = self.slots[l * self.cfg.world_size + r].clone();
                    for s in proposals.iter().filter(|s| s.layer == l && s.dst_rank == r) {
                        ns[s.dst_shadow_slot] = Some(s.global_expert_id);
                    }
                    let table = build_shadow_expert_table(
                        &ns,
                        r,
                        self.cfg.world_size,
                        self.cfg.local_experts,
                        self.cfg.expert_layout,
                    )
                    .unwrap();
                    patches.push(ShadowTablePatch {
                        layer: l,
                        rank: r,
                        slots: ns,
                        shadow_local_expert_id: table,
                    });
                }
                let tb = proposals.iter().fold(0u64, |a, s| a + s.transfer_bytes);
                let tu = proposals
                    .iter()
                    .fold(0u64, |a, s| a + s.estimated_transfer_us);
                ShadowRefreshPlan {
                    epoch: next_epoch,
                    swaps: proposals,
                    table_patches: patches,
                    total_transfer_bytes: tb,
                    total_estimated_transfer_us: tu,
                }
            }
            fn commit(&mut self, plan: &ShadowRefreshPlan) {
                for p in &plan.table_patches {
                    let idx = p.layer * self.cfg.world_size + p.rank;
                    self.slots[idx] = p.slots.clone();
                    self.last_swap[idx] = Some(self.windows[idx]);
                }
                self.epoch = plan.epoch;
            }
        }

        let mut rng = 0xfeed_face_cafe_babe_u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };

        for &layout in &[EpExpertLayout::Interleaved, EpExpertLayout::Contiguous] {
            for &(world_size, local_experts, k, max_swaps) in &[
                (4usize, 18usize, 4usize, 3usize),
                (3, 25, 6, 8),
                (2, 33, 8, 1),
            ] {
                let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(k);
                cfg.num_layers = 4;
                cfg.world_size = world_size;
                cfg.local_experts = local_experts;
                cfg.expert_layout = layout;
                cfg.max_swaps_per_refresh = max_swaps;
                cfg.cooldown_windows = 2;
                cfg.min_remote_share = 0.02;
                cfg.min_relative_gain = 0.15;

                // Mix empty, partially occupied, and fully occupied initial shadow banks
                let total = cfg.total_experts().unwrap();
                let mut init = Vec::with_capacity(cfg.num_layers);
                for layer in 0..cfg.num_layers {
                    let mut rv = Vec::with_capacity(world_size);
                    for rank in 0..world_size {
                        let mut sl = vec![None; k];
                        let fill = if world_size == 1 {
                            0
                        } else {
                            (layer + rank) % (k + 1)
                        };
                        let mut ge = 0u32;
                        let mut pos = 0usize;
                        while pos < fill && (ge as usize) < total {
                            let (ow, _) =
                                native_expert_owner_and_slot(ge, world_size, local_experts, layout)
                                    .unwrap();
                            if ow != rank {
                                sl[pos] = Some(ge);
                                pos += 1;
                            }
                            ge += 1;
                        }
                        rv.push(sl);
                    }
                    init.push(rv);
                }

                let mut fast = ShadowEplbController::new(cfg.clone(), Some(&init)).unwrap();
                let mut oracle = RefController::new(cfg.clone(), &init);
                let mut backend = MockShadowP2pBackend::new(&cfg);
                assert_shadow_mask_invariants(&fast);

                for round in 0..12usize {
                    for layer in 0..cfg.num_layers {
                        for rank in 0..world_size {
                            // Deliberately include exact EWMA ties (`r % 12`) and zeros
                            let hist: Vec<u64> = (0..total)
                                .map(|_| {
                                    let r = next_u64() >> 40;
                                    if r.is_multiple_of(5) {
                                        0
                                    } else if r.is_multiple_of(19) {
                                        50 + (r % 8) * 25
                                    } else {
                                        (r % 12) * 5
                                    }
                                })
                                .collect();
                            let mf = fast.observe_routing_window(layer, rank, &hist).unwrap();
                            let mo = oracle.observe(layer, rank, &hist);
                            assert_eq!(mf, mo, "metrics mismatch layout={layout:?} round={round}");
                            let bidx = layer * world_size + rank;
                            for ge in 0..total {
                                assert_eq!(
                                    fast.banks[bidx].ewma[ge].to_bits(),
                                    oracle.ewma[bidx][ge].to_bits(),
                                    "EWMA bit mismatch layout={layout:?} round={round} ge={ge}"
                                );
                            }
                        }
                    }

                    let pf = fast.plan_refresh().unwrap();
                    let po = oracle.plan();
                    assert_eq!(
                        pf, po,
                        "plan mismatch layout={layout:?} ws={world_size} round={round}"
                    );

                    if !pf.is_empty() {
                        // Exercise Phase-0 quiesce rollback on round 3 to verify shadow_mask restoration!
                        if round == 3
                            && pf
                                .swaps
                                .iter()
                                .any(|s| s.evicted_global_expert_id.is_some())
                        {
                            backend.fail_on_upload_index = Some(backend.table_uploads);
                            assert!(fast.apply_refresh_plan(&pf, &mut backend).is_err());
                            backend.fail_on_upload_index = None;
                            assert_shadow_mask_invariants(&fast);
                        } else {
                            fast.apply_refresh_plan(&pf, &mut backend).unwrap();
                            oracle.commit(&po);
                            assert_shadow_mask_invariants(&fast);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn payload2_prepared_weight_views_discover_b12x_impl_and_dedup_aliased_gscale() {
        // Real Payload-2 packages expose opaque VMM slab names (`device-0001`, ...)
        // in `LoadPlan::allocations` and carry semantic tensor paths in
        // `RankTensorView` (`PreparedWeightCatalog`), including `b12x`'s aliased
        // `a2_gscale = a1_gscale` and `_impl.*` fields.
        let total_slots = 98usize; // 96 native + 2 shadow
        let table_bytes = 384u64 * 4; // 1,536 B
        let slab_va = 0x7f00_0000_0000u64;
        let slab_size = 1u64 << 34; // 16 GiB slab
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![
                ember_core::plan::Allocation {
                    name: "device-0001".into(),
                    va: slab_va,
                    size: slab_size,
                    declared: slab_size,
                    storage: String::new(),
                    extents: 1,
                    stored: slab_size,
                    arena: 0,
                    memory: ember_core::manifest::Memory::Device,
                },
                ember_core::plan::Allocation {
                    name: "peer-0000".into(),
                    va: 0x7f80_0000_0000,
                    size: 1 << 20,
                    declared: 1 << 20,
                    storage: String::new(),
                    extents: 1,
                    stored: 1 << 20,
                    arena: 0,
                    memory: ember_core::manifest::Memory::Peer,
                },
            ],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 0,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: Vec::new(),
            violations: Vec::new(),
            notes: Vec::new(),
        };

        // Construct 2 layers matching `B12XFP4ExpertWeights` exact per-expert byte geometry.
        let mut views = Vec::new();
        let mut off = 0u64;
        for layer in [0usize, 1usize] {
            let mut push_view = |name: String, bytes: u64, custom_off: Option<u64>| -> u64 {
                let use_off = custom_off.unwrap_or_else(|| {
                    let cur = off;
                    off += (bytes + 255) & !255;
                    cur
                });
                views.push(RankTensorView {
                    name,
                    group: format!("layers.{layer}"),
                    dtype: "uint8".into(),
                    bytes,
                    storage: TensorStorage::Allocation {
                        allocation: "device-0001".into(),
                        offset: use_off,
                    },
                    va: Some(ember_core::rank::plan::VaRange::new(
                        slab_va + use_off,
                        bytes,
                    )),
                });
                use_off
            };
            push_view(
                format!("weights.layers[{layer}].experts.shadow_local_expert_id"),
                table_bytes,
                None,
            );
            let a1_off = push_view(
                format!("weights.layers[{layer}].experts.experts._impl.a1_gscale"),
                (total_slots * 4) as u64,
                None,
            );
            // Exact alias: `a2_gscale = a1_gscale` in `b12x` planning.py!
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.a2_gscale"),
                (total_slots * 4) as u64,
                Some(a1_off),
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w1_fp4"),
                (total_slots * 11_796_480) as u64,
                None,
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w1_blockscale"),
                (total_slots * 737_280) as u64,
                None,
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w1_alphas"),
                (total_slots * 4) as u64,
                None,
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w2_fp4"),
                (total_slots * 5_898_240) as u64,
                None,
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w2_blockscale"),
                (total_slots * 368_640) as u64,
                None,
            );
            push_view(
                format!("weights.layers[{layer}].experts.experts._impl.w2_alphas"),
                (total_slots * 4) as u64,
                None,
            );
        }

        let contract = EpShadowContract::new(2, EpShadowSelection::RouterCorrectionBias, None)
            .expect("valid shadow contract");

        // Legacy plan-only scan still reports StaticOnly on opaque slab names.
        assert!(matches!(
            discover_shadow_rank_bindings_from_plan(&plan, 0, 4, 0x10, 0x20, contract).unwrap(),
            ShadowRankDiscovery::StaticOnly(_)
        ));

        // Payload-2 view-aware discovery succeeds, deduplicates aliased a1/a2_gscale
        // (7 distinct planes instead of 8), and computes exact DSV4.1 MXFP4 bytes/expert.
        let ShadowRankDiscovery::AdaptiveReady(reg) =
            discover_shadow_rank_bindings(&plan, Some(&views), 0, 4, 0x10, 0x20, contract).unwrap()
        else {
            panic!("expected AdaptiveReady for Payload-2 B12XFP4ExpertWeights views");
        };
        assert_eq!(reg.bindings.len(), 2);
        assert_eq!(reg.total_experts, 384);
        assert_eq!(reg.local_experts, 96);
        assert_eq!(reg.shadow_slots_per_rank, 2);
        assert_eq!(reg.planes_per_layer, 7);
        assert_eq!(reg.bytes_per_expert_layer, 18_800_652);

        // Verify shared 4-byte scalar `a1_gscale` is also skipped cleanly without breaking discovery.
        let mut scalar_views = views.clone();
        for v in &mut scalar_views {
            if v.name.ends_with("gscale") {
                v.bytes = 4;
            }
        }
        let ShadowRankDiscovery::AdaptiveReady(reg_scalar) =
            discover_shadow_rank_bindings(&plan, Some(&scalar_views), 0, 4, 0x10, 0x20, contract)
                .unwrap()
        else {
            panic!("expected AdaptiveReady with shared 4B scalar gscale");
        };
        assert_eq!(reg_scalar.planes_per_layer, 6);
        assert_eq!(reg_scalar.bytes_per_expert_layer, 18_800_648);

        // Check exact VRAM accounting helper for 40 layers, and verify unknown
        // weight-plane sizes (`bytes_per_expert_layer == 0`) return 0 rather than
        // misreporting only the ~60 KiB lookup tables.
        let vram = compute_shadow_vram_bytes_per_rank(40, 4, 96, 2, 18_800_652);
        assert_eq!(vram, 40 * (2 * 18_800_652 + 384 * 4));
        assert_eq!(compute_shadow_vram_bytes_per_rank(40, 4, 96, 2, 0), 0);
    }

    #[test]
    fn oracle_topk_remote_deflected_bps_distinguishes_skew_from_selection() {
        let mut cfg = ShadowEplbConfig::dsv41_dp4_ep4(2);
        cfg.num_layers = 1;
        cfg.world_size = 4;
        cfg.local_experts = 4; // 16 total experts
        cfg.expert_layout = EpExpertLayout::Interleaved;

        // Rank 0 owns native {0, 4, 8, 12}. Static shadow slots hold {1, 2} (cold!).
        let mut init = vec![vec![vec![None; 2]; 4]; 1];
        init[0][0] = vec![Some(1), Some(2)];
        let mut ctrl = ShadowEplbController::new(cfg, Some(&init)).unwrap();
        assert_eq!(ctrl.populated_slot_counts(), (2, 8));

        // Actual traffic sends 400 each to remote experts {3, 5}, 100 to native {0},
        // and 100 each to cold {1, 2}. Total remote = 1000; static hits = 200 (2000 bps);
        // oracle top-2 hits = 400 + 400 = 800 (8000 bps)!
        let mut counts = vec![0u64; 16];
        counts[0] = 100; // native
        counts[1] = 100; // shadowed remote
        counts[2] = 100; // shadowed remote
        counts[3] = 400; // unshadowed hot remote
        counts[5] = 400; // unshadowed hot remote
        let m = ctrl.observe_routing_window(0, 0, &counts).unwrap();
        assert_eq!(m.remote_routed_tokens, 1000);
        assert_eq!(m.shadow_hit_tokens, 200);
        assert_eq!(m.remote_deflected_bps, 2000);
        assert_eq!(ctrl.oracle_topk_remote_deflected_bps(), 8000);
    }

    mod wave2_tests;
}
