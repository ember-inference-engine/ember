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
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use ember_core::rank::plan::{RankTensorView, TensorStorage};
use ember_core::{
    EpExpertLayout, EpShadowContract, EpShadowSelection, LoadPlan, ParallelismContract,
};
use ember_cuda::Cuda;
use serde_json::Value;

use super::shadow_csf::{
    infer_csf_record_capacity_from_header, rebase_csf_page_bases_bytes, solve_mxfp4_csf_layouts,
    validate_csf_page_bases_stride, validate_csf_storage_header, CsfPageBasesRebase, CsfProjection,
    CsfStorageLayout, ShadowCsfPlaneSpan,
};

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
    /// Keep frozen export-time shadow tables active with zero runtime P2P swaps
    /// while arming the read-only parallel routing observer on non-deterministic
    /// multi-rank DP-EP boots so deflection and oracle headroom remain visible.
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
    total_slots_per_rank: usize,
    bytes_per_expert_layer: u64,
) -> u64 {
    if bytes_per_expert_layer == 0 {
        return 0;
    }
    let table_bytes = (world_size as u64)
        .saturating_mul(local_experts as u64)
        .saturating_mul(SHADOW_TABLE_ENTRY_BYTES as u64);
    let slot_bytes = (total_slots_per_rank as u64).saturating_mul(bytes_per_expert_layer);
    slot_bytes.saturating_add((num_layers as u64).saturating_mul(table_bytes))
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

/// Validate `table` against `slots` with the exact acceptance rules of
/// [`build_shadow_expert_table`] without allocating a second full table.
/// Every `Some(ge)` slot must map `table[ge] == local_experts + slot_idx`, and
/// no other entry may be non-`-1`, so the bytes are provably identical to the
/// builder output (including duplicate/ownership/overflow rejection).
fn validate_shadow_expert_table_matches_slots(
    table: &[i32],
    slots: &[Option<u32>],
    rank: usize,
    world_size: usize,
    local_experts: usize,
    expert_layout: EpExpertLayout,
) -> Result<()> {
    ensure!(
        rank < world_size,
        "rank {rank} out of range for world_size {world_size}"
    );
    let total_experts = world_size
        .checked_mul(local_experts)
        .ok_or_else(|| anyhow::anyhow!("world_size * local_experts overflow"))?;
    ensure!(
        table.len() == total_experts,
        "shadow_local_expert_id len {} != total_experts {total_experts}",
        table.len()
    );
    let mut populated = 0usize;
    for (slot_idx, slot) in slots.iter().enumerate() {
        let Some(ge) = *slot else {
            continue;
        };
        // A duplicate would need two distinct mapped indices at table[ge].
        let (owner, _) =
            native_expert_owner_and_slot(ge, world_size, local_experts, expert_layout)?;
        ensure!(
            owner != rank,
            "shadow slot {slot_idx} on rank {rank} cannot duplicate native expert {ge}"
        );
        let mapped = i32::try_from(local_experts + slot_idx)
            .map_err(|_| anyhow::anyhow!("shadow local slot index exceeds i32::MAX"))?;
        let ge_idx = ge as usize;
        ensure!(
            table.get(ge_idx).copied() == Some(mapped),
            "shadow_local_expert_id disagrees with patch.slots at global expert {ge} on rank {rank}"
        );
        populated += 1;
    }
    ensure!(
        table.iter().filter(|&&entry| entry != -1).count() == populated,
        "shadow_local_expert_id disagrees with patch.slots on rank {rank}"
    );
    Ok(())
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
    /// Signed K ceiling; uniform slot count for legacy packages.
    pub(crate) shadow_slots_per_rank: usize,
    /// Positive K_l in ascending model-layer order, indexed like the bindings.
    layer_slots: Option<Box<[u8]>>,
    pub(crate) expert_layout: EpExpertLayout,
    /// Exponential moving average weight in `(0.0, 1.0]` applied to each newly
    /// observed routing window.
    pub(crate) ewma_alpha: f64,
    /// Minimum relative EWMA traffic advantage a candidate remote expert must
    /// hold over the evicted resident shadow slot (`0.15` = +15% hysteresis).
    pub(crate) min_relative_gain: f64,
    /// Minimum fraction of a rank's remote routed tokens a candidate must draw
    /// to justify replacing a resident shadow. Vacancies have no eviction cost.
    pub(crate) min_remote_share: f64,
    /// Minimum observed windows after a swap before the same `(layer, rank)`
    /// bank may replace a resident shadow again.
    pub(crate) cooldown_windows: u64,
    /// Global cap on total expert P2P swaps emitted in one refresh wave.
    pub(crate) max_swaps_per_refresh: usize,
    /// Minimum cumulative remote routed tokens observed on a `(layer, rank)`
    /// bank before that bank is eligible to propose swaps (prevents tiny-wave
    /// startup noise from thrashing slots).
    pub(crate) min_bank_remote_tokens: u64,
    /// Bytes transferred per expert swap over PCIe P2P.
    pub(crate) expert_bytes: u64,
    /// Exact per-active-layer bytes per expert (dense binding order), when
    /// the boot discovered layer-specific geometries such as elastic CSF
    /// record capacities `C_l`. `None` keeps the uniform `expert_bytes`.
    layer_expert_bytes: Option<Box<[u64]>>,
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
            layer_slots: None,
            expert_layout: EpExpertLayout::Interleaved,
            ewma_alpha: 0.30,
            min_relative_gain: 0.15,
            min_remote_share: 0.005,
            cooldown_windows: 2,
            max_swaps_per_refresh: 4,
            min_bank_remote_tokens: 0,
            expert_bytes: DSV41_EXPERT_MXFP4_BYTES,
            layer_expert_bytes: None,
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

    /// Slots on each rank for one dense, active layer (not a model-layer ID).
    #[must_use]
    pub(crate) fn slots_for_layer(&self, dense_idx: usize) -> usize {
        match &self.layer_slots {
            Some(slots) => slots.get(dense_idx).copied().map_or(0, usize::from),
            None => self.shadow_slots_per_rank,
        }
    }

    /// Attach exact per-active-layer bytes per expert from the discovered
    /// bindings. This keeps elastic CSF layers with different record
    /// capacities (`C_l`) from being accounted with one first-layer value.
    pub(crate) fn set_layer_expert_bytes(&mut self, bytes: Box<[u64]>) -> Result<()> {
        ensure!(
            bytes.len() == self.num_layers,
            "layer expert bytes length ({}) != num_layers ({})",
            bytes.len(),
            self.num_layers
        );
        ensure!(
            bytes.iter().all(|&b| b > 0),
            "layer expert bytes must all be > 0"
        );
        self.layer_expert_bytes = Some(bytes);
        Ok(())
    }

    /// Bytes per expert for dense active layer `dense_idx`.
    #[must_use]
    pub(crate) fn expert_bytes_for_layer(&self, dense_idx: usize) -> u64 {
        self.layer_expert_bytes
            .as_ref()
            .and_then(|bytes| bytes.get(dense_idx).copied())
            .filter(|&bytes| bytes > 0)
            .unwrap_or(self.expert_bytes)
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
        if let Some(slots) = &self.layer_slots {
            ensure!(
                slots.len() == self.num_layers,
                "ep_shadow_layer_experts has {} active layers, expected {}",
                slots.len(),
                self.num_layers
            );
            ensure!(
                slots
                    .iter()
                    .all(|&k| (1..=self.shadow_slots_per_rank).contains(&usize::from(k))),
                "active shadow layer budgets must be in 1..={}",
                self.shadow_slots_per_rank
            );
        }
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
        if let Some(bytes) = &self.layer_expert_bytes {
            ensure!(
                bytes.len() == self.num_layers,
                "layer expert bytes length ({}) != num_layers ({})",
                bytes.len(),
                self.num_layers
            );
            ensure!(
                bytes.iter().all(|&b| b > 0),
                "layer expert bytes must all be > 0"
            );
        }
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
            layer_slots: shadow
                .layer_experts
                .map(|slots| slots.into_iter().filter(|&k| k > 0).collect()),
            expert_layout: parallelism.ep_expert_layout,
            ..Self::dsv41_dp4_ep4(shadow.experts_per_rank)
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Estimated PCIe P2P transfer duration in microseconds for one expert.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn estimated_swap_us(&self) -> u64 {
        Self::estimated_swap_us_for_bytes(self.expert_bytes, self.pcie_p2p_bandwidth_bps)
    }

    /// Estimated PCIe P2P transfer duration for an explicit per-layer expert
    /// byte count, using this config's bandwidth.
    #[must_use]
    pub(crate) fn estimated_swap_us_for_layer(&self, dense_idx: usize) -> u64 {
        Self::estimated_swap_us_for_bytes(
            self.expert_bytes_for_layer(dense_idx),
            self.pcie_p2p_bandwidth_bps,
        )
    }

    fn estimated_swap_us_for_bytes(bytes: u64, bandwidth_bps: u64) -> u64 {
        let num = u128::from(bytes).saturating_mul(1_000_000);
        let den = u128::from(bandwidth_bps.max(1));
        u64::try_from(num.div_ceil(den)).unwrap_or(u64::MAX)
    }

    /// Resident per-rank shadow VRAM bytes, summing each active layer's own
    /// slot count and per-expert geometry when available; otherwise the
    /// uniform [`compute_shadow_vram_bytes_per_rank`] formula.
    #[must_use]
    pub(crate) fn shadow_vram_bytes_per_rank(
        &self,
        total_slots_per_rank: usize,
        bytes_per_expert_layer: u64,
    ) -> u64 {
        if let Some(layer_bytes) = &self.layer_expert_bytes {
            if layer_bytes.len() == self.num_layers {
                let table_bytes = (self.world_size as u64)
                    .saturating_mul(self.local_experts as u64)
                    .saturating_mul(SHADOW_TABLE_ENTRY_BYTES as u64);
                let mut total = (self.num_layers as u64).saturating_mul(table_bytes);
                for (layer, &bytes) in layer_bytes.iter().enumerate() {
                    total = total
                        .saturating_add((self.slots_for_layer(layer) as u64).saturating_mul(bytes));
                }
                return total;
            }
        }
        compute_shadow_vram_bytes_per_rank(
            self.num_layers,
            self.world_size,
            self.local_experts,
            total_slots_per_rank,
            bytes_per_expert_layer,
        )
    }
}

/// Device VA span for one contiguous per-expert weight/scale plane (e.g.
/// `w13_weight`, `w13_scale`, `w2_weight`, `w2_scale`, or global scales).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShadowExpertPlaneSpan {
    pub(crate) base_va: u64,
    pub(crate) expert_stride_bytes: usize,
    /// Addressable rows: `local_experts + K_l` (legacy planes may have padding).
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
    /// Optional validated CSF scale storage planes (`W13` `first` + `W2` `second`)
    /// copied via 6-plane P2P transfer + `page_bases` rebasing (`c146354`).
    pub(crate) csf_planes: Vec<ShadowCsfPlaneSpan>,
    pub(crate) shadow_table_va: u64,
    pub(crate) shadow_table_bytes: usize,
}

impl ShadowLayerRankBinding {
    /// Bytes copied per logical expert on this binding: fixed-stride weight
    /// planes plus each validated CSF scale storage's per-expert 6-plane
    /// footprint (which depends on this layer's record capacity `C_l`).
    #[must_use]
    pub(crate) fn bytes_per_expert(&self) -> u64 {
        let fixed = self.planes.iter().fold(0u64, |acc, plane| {
            acc.saturating_add(plane.expert_stride_bytes as u64)
        });
        self.csf_planes.iter().fold(fixed, |acc, csf| {
            acc.saturating_add(csf.layout.bytes_per_logical_expert())
        })
    }
}

/// Validated `(layer, rank)` device memory registry backing [`CudaShadowP2pBackend`].
#[derive(Debug, Clone)]
pub(crate) struct ShadowRankMemoryTable {
    world_size: usize,
    num_layers: usize,
    total_experts: usize,
    local_experts: usize,
    /// Bounds legacy padded planes; explicit K_l also bounds each plane's span.
    shadow_slots_per_rank: usize,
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
            // validate() bounds K_l by total_experts - local_experts.
            let required = cfg.local_experts + cfg.slots_for_layer(binding.layer);
            for plane in &binding.planes {
                ensure!(
                    plane.num_slots == required
                        || (cfg.layer_slots.is_none() && plane.num_slots > required),
                    "binding ({}, {}) plane num_slots {} disagrees with required {required}",
                    binding.layer,
                    binding.rank,
                    plane.num_slots
                );
                // Validate extremal slot VAs at registration time.
                let _ = plane.slot_va(0)?;
                let _ = plane.slot_va(plane.num_slots - 1)?;
            }
            for csf in &binding.csf_planes {
                ensure!(
                    csf.layout.logical_experts == required
                        || (cfg.layer_slots.is_none() && csf.layout.logical_experts > required),
                    "binding ({}, {}) CSF {:?} logical_experts {} disagrees with required {required}",
                    binding.layer,
                    binding.rank,
                    csf.projection,
                    csf.layout.logical_experts
                );
                let _ = csf.layout.plane_slices_for_expert(csf.base_va, 0)?;
                let _ = csf
                    .layout
                    .plane_slices_for_expert(csf.base_va, csf.layout.logical_experts - 1)?;
                if let Some(cached) = csf.host_native_page_bases.as_deref() {
                    let expected_native_bytes = cfg
                        .local_experts
                        .checked_mul(csf.layout.page_bases_expert_bytes)
                        .ok_or_else(|| {
                            anyhow::anyhow!("CSF host_native_page_bases byte size overflow")
                        })?;
                    ensure!(
                        cached.len() == expected_native_bytes,
                        "binding ({}, {}) CSF {:?} host_native_page_bases len {} != expected {expected_native_bytes}",
                        binding.layer,
                        binding.rank,
                        csf.projection,
                        cached.len()
                    );
                }
            }
            if exp_rank != 0 {
                let reference = &entries[flat_idx - exp_rank];
                ensure!(
                    reference
                        .planes
                        .iter()
                        .map(|p| p.expert_stride_bytes)
                        .eq(binding.planes.iter().map(|p| p.expert_stride_bytes)),
                    "layer {} plane stride mismatch on rank {}",
                    binding.layer,
                    binding.rank
                );
                ensure!(
                    reference
                        .csf_planes
                        .iter()
                        .map(|p| (p.projection, p.layout))
                        .eq(binding.csf_planes.iter().map(|p| (p.projection, p.layout))),
                    "layer {} CSF scale layout mismatch on rank {}",
                    binding.layer,
                    binding.rank
                );
            }
        }

        Ok(Self {
            world_size: cfg.world_size,
            num_layers: cfg.num_layers,
            total_experts,
            local_experts: cfg.local_experts,
            shadow_slots_per_rank: cfg.shadow_slots_per_rank,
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

    /// Resolve every `(dst_va, dst_ctx, src_va, src_ctx, bytes)` P2P transfer
    /// (both fixed-stride planes and all 6 planar slices of any validated CSF
    /// scale storage buffers) plus post-copy `page_bases` rebases required to
    /// copy `swap` across PCIe P2P.
    pub(crate) fn resolve_swap_ops(
        &self,
        swap: &ShadowExpertSwap,
    ) -> Result<(Vec<(u64, u64, u64, u64, usize)>, Vec<CsfPageBasesRebase>)> {
        ensure!(
            swap.src_rank != swap.dst_rank,
            "self-copy swap on rank {} is invalid",
            swap.src_rank
        );
        let src = self.binding(swap.layer, swap.src_rank)?;
        let dst = self.binding(swap.layer, swap.dst_rank)?;
        ensure!(
            swap.src_native_slot < self.local_experts,
            "swap source slot {} is not native",
            swap.src_native_slot
        );
        ensure!(
            swap.dst_shadow_slot < self.shadow_slots_per_rank
                && swap.dst_local_moe_slot == self.local_experts + swap.dst_shadow_slot
                && swap.dst_local_moe_slot < dst.planes[0].num_slots,
            "swap destination slot {} outside shadow region for layer {}",
            swap.dst_local_moe_slot,
            swap.layer
        );
        ensure!(
            src.planes.len() == dst.planes.len() && src.csf_planes.len() == dst.csf_planes.len(),
            "plane count mismatch between rank {} and rank {} on layer {}",
            swap.src_rank,
            swap.dst_rank,
            swap.layer
        );
        let mut ops = Vec::with_capacity(src.planes.len() + src.csf_planes.len() * 6);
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
        let mut rebases = Vec::with_capacity(src.csf_planes.len());
        for (sc, dc) in src.csf_planes.iter().zip(dst.csf_planes.iter()) {
            ensure!(
                sc.projection == dc.projection && sc.layout == dc.layout,
                "CSF scale layout mismatch between rank {} and rank {} on layer {}",
                swap.src_rank,
                swap.dst_rank,
                swap.layer
            );
            let src_slices = sc
                .layout
                .plane_slices_for_expert(sc.base_va, swap.src_native_slot)?;
            let dst_slices = dc
                .layout
                .plane_slices_for_expert(dc.base_va, swap.dst_local_moe_slot)?;
            for ((s_va, s_bytes), (d_va, d_bytes)) in src_slices.into_iter().zip(dst_slices) {
                ensure!(
                    s_bytes == d_bytes,
                    "CSF plane slice size mismatch ({s_bytes} vs {d_bytes})"
                );
                ops.push((d_va, dst.ctx, s_va, src.ctx, s_bytes));
            }
            let mut rebase = dc.layout.page_bases_rebase_for_swap(
                dc.base_va,
                swap.src_native_slot,
                swap.dst_local_moe_slot,
            )?;
            if let Some(native_bytes) = sc.host_native_page_bases.as_deref() {
                let off = swap
                    .src_native_slot
                    .checked_mul(sc.layout.page_bases_expert_bytes)
                    .ok_or_else(|| anyhow::anyhow!("CSF host page_bases offset overflow"))?;
                let end = off
                    .checked_add(rebase.bytes)
                    .ok_or_else(|| anyhow::anyhow!("CSF host page_bases end overflow"))?;
                ensure!(
                    end <= native_bytes.len(),
                    "CSF host page_bases slice [{off}..{end}) exceeds cached length {}",
                    native_bytes.len()
                );
                rebase.src_page_bases = Some(native_bytes[off..end].to_vec());
            }
            rebases.push(rebase);
        }
        Ok((ops, rebases))
    }

    /// Resolve every `(dst_va, dst_ctx, src_va, src_ctx, bytes)` plane transfer
    /// required to copy `swap` across PCIe P2P.
    #[cfg(test)]
    pub(crate) fn resolve_swap_planes(
        &self,
        swap: &ShadowExpertSwap,
    ) -> Result<Vec<(u64, u64, u64, u64, usize)>> {
        self.resolve_swap_ops(swap).map(|(ops, _)| ops)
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
        self.bindings
            .first()
            .map_or(0, |b| b.planes.len().saturating_add(b.csf_planes.len()))
    }

    #[must_use]
    pub(crate) fn bytes_per_expert_layer(&self) -> u64 {
        self.bindings.first().map_or(0, |b| {
            let fixed = b.planes.iter().fold(0u64, |acc, p| {
                acc.saturating_add(p.expert_stride_bytes as u64)
            });
            b.csf_planes.iter().fold(fixed, |acc, c| {
                acc.saturating_add(c.layout.bytes_per_logical_expert())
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

impl ShadowRankRegistration {
    /// Per-active-layer bytes per logical expert in dense binding order.
    #[must_use]
    pub(crate) fn layer_bytes_per_expert(&self) -> Box<[u64]> {
        self.bindings
            .iter()
            .map(ShadowLayerRankBinding::bytes_per_expert)
            .collect()
    }

    /// Exact resident per-rank shadow weight + redirect-table bytes across
    /// this rank's active bindings (zero-slot layers have no binding).
    #[must_use]
    pub(crate) fn shadow_vram_bytes_per_rank(&self) -> u64 {
        self.bindings.iter().fold(0u64, |acc, binding| {
            let extra_slots = binding.planes.first().map_or(0, |plane| {
                plane.num_slots.saturating_sub(self.local_experts)
            }) as u64;
            acc.saturating_add(extra_slots.saturating_mul(binding.bytes_per_expert()))
                .saturating_add(binding.shadow_table_bytes as u64)
        })
    }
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
    tables_only: bool,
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
        if tables_only {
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
                if tables_only {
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
    // A CSF plane can precede later layers' maps. Do not stop this scan at
    // the first plane that precludes adaptive swaps.
    let (tables_by_layer, _, _) = collect_named_shadow_tensors(plan, tensors, true)?;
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

/// Map ordering is also the controller's dense bank order. Missing or extra
/// tables would shift every subsequent layer's slot bounds.
pub(super) fn validate_shadow_layers(
    shadow: &EpShadowContract,
    model_layers: impl Iterator<Item = usize>,
    total_experts: usize,
) -> Result<()> {
    if let Some(budgets) = &shadow.layer_experts {
        let active = budgets
            .iter()
            .enumerate()
            .filter_map(|(l, &k)| (k != 0).then_some(l));
        ensure!(
            model_layers.eq(active),
            "shadow tables do not match positive ep_shadow_layer_experts indices"
        );
        ensure!(
            total_experts
                == if budgets.iter().any(|&k| k != 0) {
                    384
                } else {
                    0
                },
            "elastic shadow table width {total_experts} disagrees with DSV4.1 geometry"
        );
    }
    Ok(())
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
    discover_shadow_rank_bindings_with_csf_reader(
        plan, tensors, rank, world_size, ctx, stream, ep_shadow, None,
    )
}

/// Discover rank-local shadow bindings with an optional device memory reader
/// used to verify signed on-device CSF scale storage headers and `page_bases`
/// strides when a package carries canonical padded CSF shadow sub-arenas
/// without manifest `ep_shadow_csf_{w13,w2}_record_capacity` keys.
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_shadow_rank_bindings_with_csf_reader(
    plan: &LoadPlan,
    tensors: Option<&[RankTensorView]>,
    rank: usize,
    world_size: usize,
    ctx: u64,
    stream: u64,
    ep_shadow: EpShadowContract,
    mut read_device: Option<&mut dyn FnMut(u64, &mut [u8]) -> Result<()>>,
) -> Result<ShadowRankDiscovery> {
    ensure!(world_size >= 1, "world_size must be >= 1, got {world_size}");
    ensure!(
        rank < world_size,
        "rank {rank} out of bounds for world_size {world_size}"
    );
    let shadow_k = ep_shadow.experts_per_rank;
    ensure!(shadow_k >= 1, "ep_shadow.experts_per_rank must be >= 1");

    let (tables_by_layer, mut planes_by_layer, early_static_reason) =
        collect_named_shadow_tensors(plan, tensors, false)?;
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
    validate_shadow_layers(&ep_shadow, tables_by_layer.keys().copied(), total_experts)?;
    let local_experts = total_experts / world_size;

    let mut model_layer_ids = Vec::with_capacity(tables_by_layer.len());
    let mut bindings = Vec::with_capacity(tables_by_layer.len());
    let mut expected_planes: Option<(usize, usize, u64, Vec<(&str, usize)>)> = None;
    let mut all_va_ranges: Vec<(u64, u64, usize, &str)> = Vec::new();

    for (dense_layer, (&model_layer, &(table_va, table_bytes))) in
        tables_by_layer.iter().enumerate()
    {
        let total_local_slots = local_experts
            .checked_add(ep_shadow.slots_for_layer(model_layer))
            .ok_or_else(|| anyhow::anyhow!("local_experts + layer shadow slots overflow"))?;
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
        let mut csf_w13: Option<(&str, u64, usize)> = None;
        let mut csf_w2: Option<(&str, u64, usize)> = None;
        let mut layer_expert_bytes = 0u64;
        for (field, va, size) in raw_planes {
            // `b12x` aliases `a2_gscale = a1_gscale` to the exact same storage slice;
            // deduplicate exact `(va, size)` aliases so VRAM is not double-counted
            // and P2P swaps copy each distinct device plane once.
            if seen_va_size.contains(&(va, size)) {
                continue;
            }
            seen_va_size.push((va, size));
            if let Some(proj) = CsfProjection::parse_field(field) {
                let slot = match proj {
                    CsfProjection::W13 => &mut csf_w13,
                    CsfProjection::W2 => &mut csf_w2,
                };
                if slot.replace((field, va, size)).is_some() {
                    return Ok(ShadowRankDiscovery::StaticOnly(format!(
                        "layer {model_layer} declares duplicate CSF {proj:?} scale storage '{field}'"
                    )));
                }
                continue;
            }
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

        let mut csf_planes: Vec<ShadowCsfPlaneSpan> = Vec::new();
        let has_any_csf = csf_w13.is_some() || csf_w2.is_some();
        if has_any_csf || ep_shadow.csf_record_capacities.is_some() {
            let (Some((w13_field, w13_va, w13_size)), Some((w2_field, w2_va, w2_size))) =
                (csf_w13, csf_w2)
            else {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} requires both nvfp4_csf.first.scales.storage and \
                     nvfp4_csf.second.scales.storage planes for online CSF shadow swaps"
                )));
            };
            let find_leaf = |target: &str| {
                leaf_strides
                    .iter()
                    .find(|&&(leaf, _)| leaf == target)
                    .map(|&(_, s)| s)
            };
            let (Some(w1_stride), Some(w2_stride)) = (find_leaf("w1_fp4"), find_leaf("w2_fp4"))
            else {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} CSF scale storage requires paired fixed-stride \
                     w1_fp4 and w2_fp4 weight planes"
                )));
            };
            let (w13_layout, w2_layout) = if let (Some(c_w13), Some(c_w2)) = (
                ep_shadow.csf_w13_record_capacity(model_layer),
                ep_shadow.csf_w2_record_capacity(model_layer),
            ) {
                match solve_mxfp4_csf_layouts(
                    w1_stride,
                    w2_stride,
                    total_local_slots,
                    c_w13,
                    c_w2,
                    w13_size,
                    w2_size,
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        return Ok(ShadowRankDiscovery::StaticOnly(format!(
                            "layer {model_layer} CSF storage geometry validation failed: {err}"
                        )));
                    }
                }
            } else if ep_shadow.csf_record_capacities.is_some() {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} carries CSF scale storage with incomplete signed \
                     ep_shadow_csf_w13_record_capacity / ep_shadow_csf_w2_record_capacity"
                )));
            } else if let Some(reader) = read_device.as_deref_mut() {
                match resolve_csf_layouts_from_device_headers(
                    model_layer,
                    w1_stride,
                    w2_stride,
                    total_local_slots,
                    w13_va,
                    w13_size,
                    w2_va,
                    w2_size,
                    reader,
                ) {
                    Ok(pair) => pair,
                    Err(reason) => return Ok(ShadowRankDiscovery::StaticOnly(reason)),
                }
            } else {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} carries CSF scale storage without signed \
                     ep_shadow_csf_w13_record_capacity / ep_shadow_csf_w2_record_capacity"
                )));
            };
            for (field, va, size) in [(w13_field, w13_va, w13_size), (w2_field, w2_va, w2_size)] {
                let Some(end) = va.checked_add(size as u64) else {
                    return Ok(ShadowRankDiscovery::StaticOnly(format!(
                        "layer {model_layer} CSF plane '{field}' VA range overflows u64"
                    )));
                };
                all_va_ranges.push((va, end, model_layer, field));
            }
            layer_expert_bytes = layer_expert_bytes
                .saturating_add(w13_layout.bytes_per_logical_expert())
                .saturating_add(w2_layout.bytes_per_logical_expert());
            csf_planes.push(ShadowCsfPlaneSpan {
                projection: CsfProjection::W13,
                base_va: w13_va,
                layout: w13_layout,
                host_native_page_bases: None,
            });
            csf_planes.push(ShadowCsfPlaneSpan {
                projection: CsfProjection::W2,
                base_va: w2_va,
                layout: w2_layout,
                host_native_page_bases: None,
            });
        }

        if let Some(reason) = super::shadow_probe::validate_shadow_layer_planes_with_csf(
            model_layer,
            &leaf_strides,
            !csf_planes.is_empty(),
        ) {
            return Ok(ShadowRankDiscovery::StaticOnly(reason));
        }
        leaf_strides.sort_unstable();
        let total_planes = spans.len().saturating_add(csf_planes.len());
        match &expected_planes {
            None => {
                expected_planes = Some((
                    total_planes,
                    csf_planes.len(),
                    layer_expert_bytes,
                    leaf_strides,
                ));
            }
            Some((n, csf_n, bytes, sig))
                if *n != total_planes
                    || *csf_n != csf_planes.len()
                    || *sig != leaf_strides
                    || (*csf_n == 0 && *bytes != layer_expert_bytes) =>
            {
                return Ok(ShadowRankDiscovery::StaticOnly(format!(
                    "layer {model_layer} expert plane geometry ({total_planes} planes, {layer_expert_bytes} B) differs from earlier layer ({n} planes, {bytes} B)"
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
            csf_planes,
            shadow_table_va: table_va,
            shadow_table_bytes: table_bytes,
        });
    }

    if let Some(reason) =
        super::shadow_probe::validate_disjoint_shadow_va_ranges(&mut all_va_ranges)
    {
        return Ok(ShadowRankDiscovery::StaticOnly(reason));
    }

    let (planes_per_layer, _, bytes_per_expert_layer, _) =
        expected_planes.unwrap_or((0, 0, 0, Vec::new()));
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

/// Derive and cross-verify `(W13, W2)` [`CsfStorageLayout`] directly from the
/// signed on-device CSF storage buffers (`[0..8)` `values_offset` header plus
/// `page_bases[slot, page=0]` stride at slots `0`, `1`, and `num_slots - 1`).
///
/// Unlocks online 6-plane P2P CSF shadow swaps for packages carrying canonical
/// padded CSF sub-arenas whose export runtime omitted the optional manifest
/// `ep_shadow_csf_{w13,w2}_record_capacity` keys, while failing closed on any
/// variable-stride/unpadded CSF buffer or single-byte mismatch.
#[allow(clippy::too_many_arguments)]
fn resolve_csf_layouts_from_device_headers(
    model_layer: usize,
    w1_stride: usize,
    w2_stride: usize,
    total_local_slots: usize,
    w13_va: u64,
    w13_size: usize,
    w2_va: u64,
    w2_size: usize,
    reader: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
) -> std::result::Result<(CsfStorageLayout, CsfStorageLayout), String> {
    let mut w13_hdr = [0u8; 8];
    reader(w13_va, &mut w13_hdr).map_err(|err| {
        format!(
            "layer {model_layer} CSF W13 header readback failed during capacity inference: {err}"
        )
    })?;
    let mut w2_hdr = [0u8; 8];
    reader(w2_va, &mut w2_hdr).map_err(|err| {
        format!(
            "layer {model_layer} CSF W2 header readback failed during capacity inference: {err}"
        )
    })?;

    let c_w13 = infer_csf_record_capacity_from_header(
        &w13_hdr,
        total_local_slots,
        CsfProjection::W13,
        w13_size,
    )
    .map_err(|err| format!("layer {model_layer} CSF W13 capacity inference failed: {err}"))?;
    let c_w2 = infer_csf_record_capacity_from_header(
        &w2_hdr,
        total_local_slots,
        CsfProjection::W2,
        w2_size,
    )
    .map_err(|err| format!("layer {model_layer} CSF W2 capacity inference failed: {err}"))?;

    let (w13_layout, w2_layout) = solve_mxfp4_csf_layouts(
        w1_stride,
        w2_stride,
        total_local_slots,
        c_w13,
        c_w2,
        w13_size,
        w2_size,
    )
    .map_err(|err| {
        format!("layer {model_layer} header-inferred CSF storage geometry validation failed: {err}")
    })?;

    validate_csf_storage_header(&w13_hdr, &w13_layout)
        .map_err(|err| format!("layer {model_layer} CSF W13 {err}"))?;
    validate_csf_storage_header(&w2_hdr, &w2_layout)
        .map_err(|err| format!("layer {model_layer} CSF W2 {err}"))?;

    for (label, base_va, layout) in [("W13", w13_va, &w13_layout), ("W2", w2_va, &w2_layout)] {
        if layout.num_slots < 2 {
            return Err(format!(
                "layer {model_layer} CSF {label} has fewer than 2 slots ({}); refusing inferred capacity",
                layout.num_slots
            ));
        }
        let slot_bytes = layout.page_bases_expert_bytes / layout.sections;
        let read_u32 = |slot_idx: usize,
                        r: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>|
         -> std::result::Result<u32, String> {
            let rel = slot_idx
                .checked_mul(slot_bytes)
                .and_then(|o| o.checked_add(layout.page_bases_offset))
                .ok_or_else(|| {
                    format!("layer {model_layer} CSF {label} page_bases offset overflow")
                })?;
            let va = base_va
                .checked_add(rel as u64)
                .ok_or_else(|| format!("layer {model_layer} CSF {label} page_bases VA overflow"))?;
            let mut word = [0u8; 4];
            r(va, &mut word).map_err(|err| {
                format!(
                    "layer {model_layer} CSF {label} page_bases[{slot_idx}, 0] readback failed: {err}"
                )
            })?;
            Ok(u32::from_le_bytes(word))
        };
        let b0 = read_u32(0, reader)?;
        let b1 = read_u32(1, reader)?;
        let b_last = read_u32(layout.num_slots - 1, reader)?;
        validate_csf_page_bases_stride(b0, b1, b_last, layout)
            .map_err(|err| format!("layer {model_layer} CSF {label} {err}"))?;
    }

    Ok((w13_layout, w2_layout))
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
    shadow: &EpShadowContract,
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
            shadow.slots_for_layer(loc.model_layer),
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
    /// Queued CSF `page_bases` rebases (`(dst_rank, rebase)`) executed after
    /// `dirty_streams` sync completes (`184 B` W13 / `92 B` W2 per swap).
    pending_rebases: Vec<(usize, CsfPageBasesRebase)>,
    readback_staging: crate::session::readback::Staging,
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
            pending_rebases: Vec::new(),
            readback_staging: crate::session::readback::Staging::default(),
        })
    }
}

impl ShadowP2pBackend for CudaShadowP2pBackend<'_> {
    fn copy_expert_peer_async(&mut self, swap: &ShadowExpertSwap) -> Result<()> {
        let dst_binding = self.memory.binding(swap.layer, swap.dst_rank)?;
        let (plane_ops, rebases) = self.memory.resolve_swap_ops(swap)?;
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
        for rebase in rebases {
            self.pending_rebases.push((swap.dst_rank, rebase));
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
        let rebases: Vec<(usize, CsfPageBasesRebase)> = self.pending_rebases.drain(..).collect();
        if let Some(err) = first_err {
            return Err(err);
        }
        if !rebases.is_empty() {
            let mut touched_ranks: Vec<usize> = Vec::new();
            let mut buf: Vec<u8> = Vec::new();
            for (rank, rebase) in rebases {
                let cuda = self.ranks[rank];
                if let Some(cached) = rebase.src_page_bases.as_deref() {
                    buf.clear();
                    buf.extend_from_slice(cached);
                } else {
                    buf.resize(rebase.bytes, 0);
                    let readback =
                        crate::session::readback::Device::new(cuda, &self.readback_staging);
                    readback.read(
                        crate::session::readback::Site::SchedulerBytes,
                        &mut buf,
                        rebase.dst_va,
                    )?;
                }
                rebase_csf_page_bases_bytes(&mut buf, rebase.delta_records)?;
                cuda.copy_htod(rebase.dst_va, &buf)?;
                if !touched_ranks.contains(&rank) {
                    touched_ranks.push(rank);
                }
            }
            for rank in touched_ranks {
                self.ranks[rank].stream_sync(0)?;
            }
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
    pub(crate) quiesced_table: Arc<[i32]>,
}

/// The distributed rollback vote outlives the controller lock. Occupied
/// banks share their immutable Phase-0b upload with the Phase-3 repair.
pub(crate) type ShadowRollbackTables = Vec<(usize, usize, Arc<[i32]>)>;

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
/// gain, tie-break highest `(layer, dst_rank, occupied, dst_shadow_slot, global_expert_id)`).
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
            .then_with(|| {
                self.swap
                    .evicted_global_expert_id
                    .is_some()
                    .cmp(&other.swap.evicted_global_expert_id.is_some())
            })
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
    destinations: Vec<(usize, usize, usize, u32)>,
    patch_order: Vec<usize>,
}

impl ShadowPlanScratch {
    const fn new() -> Self {
        Self {
            top_cands: BinaryHeap::new(),
            unshadowed: Vec::new(),
            resident_order: Vec::new(),
            proposal_heap: BinaryHeap::new(),
            destinations: Vec::new(),
            patch_order: Vec::new(),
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
        self.destinations.clear();
        self.destinations.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
        self.patch_order.clear();
        self.patch_order.shrink_to(EPLB_SCRATCH_RETAIN_CAP);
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

// Group copies by destination without changing the gain-ordered transfer list.
// Trim after errors as well as successful validation.
fn with_ordered_destinations<R>(
    swaps: &[ShadowExpertSwap],
    f: impl FnOnce(&[(usize, usize, usize, u32)], &mut Vec<usize>) -> R,
) -> R {
    with_shadow_plan_scratch(|scratch| {
        scratch.destinations.clear();
        scratch.destinations.extend(
            swaps
                .iter()
                .map(|s| (s.layer, s.dst_rank, s.dst_shadow_slot, s.global_expert_id)),
        );
        scratch.destinations.sort_unstable();
        scratch.patch_order.clear();
        let result = f(&scratch.destinations, &mut scratch.patch_order);
        scratch.trim();
        result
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
    /// Cached exact `int32[total_experts]` redirect table for `slots`, kept in
    /// lockstep with every slot mutation so refresh planning/validation never
    /// has to rebuild the full table on the critical refresh pause.
    table: Vec<i32>,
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
    fn new(slots: Vec<Option<u32>>, table: Vec<i32>, total_experts: usize) -> Self {
        let mask_words = total_experts.div_ceil(64).max(1);
        let mut bank = Self {
            slots,
            table,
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
    fn replace_slots(&mut self, slots: Vec<Option<u32>>, table: Vec<i32>) {
        self.slots = slots;
        self.table = table;
        self.rebuild_shadow_mask();
    }

    #[inline]
    fn clone_slots_from(&mut self, slots: &[Option<u32>], table: &[i32]) {
        self.slots.clear();
        self.slots.extend_from_slice(slots);
        self.table.clear();
        self.table.extend_from_slice(table);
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
    oracle_cache: super::shadow_oracle::ShadowOracleCache,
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
            let k = config.slots_for_layer(layer);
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
                        "initial_slots[{layer}][{rank}] len ({}) != layer budget ({k})",
                        rank_slots.len()
                    );
                    rank_slots.clone()
                } else {
                    vec![None; k]
                };
                // Validate ownership + uniqueness up front and retain the exact
                // redirect table alongside the resident slots.
                let table = build_shadow_expert_table(
                    &slots,
                    rank,
                    config.world_size,
                    config.local_experts,
                    config.expert_layout,
                )?;
                banks.push(RankLayerBank::new(slots, table, total_experts));
            }
        }

        Ok(Self {
            config,
            total_experts,
            banks,
            oracle_cache: super::shadow_oracle::ShadowOracleCache::default(),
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
        self.oracle_cache.invalidate();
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
        if self.config.shadow_slots_per_rank == 0 || self.config.max_swaps_per_refresh == 0 {
            return Ok(ShadowRefreshPlan {
                epoch: next_epoch,
                ..ShadowRefreshPlan::default()
            });
        }

        let max_swaps = self.config.max_swaps_per_refresh;
        let world_size = self.config.world_size;
        let local_experts = self.config.local_experts;
        let layout = self.config.expert_layout;
        let total_experts = self.total_experts;
        let hysteresis_mult = 1.0 + self.config.min_relative_gain;
        let min_remote_share = self.config.min_remote_share;
        let cooldown_windows = self.config.cooldown_windows;

        let proposals: Vec<ShadowExpertSwap> =
            with_shadow_plan_scratch(|scratch| -> Result<Vec<ShadowExpertSwap>> {
                scratch.proposal_heap.clear();
                let mut global_full = false;
                let mut global_worst_gain = 0.0f64;

                for layer in 0..self.config.num_layers {
                    let k = self.config.slots_for_layer(layer);
                    // Skip the wide integer division for layers that never
                    // contribute a proposal. Ranks share the validated geometry.
                    let mut transfer = None;
                    for rank in 0..world_size {
                        let bank = &self.banks[layer * world_size + rank];
                        if bank.windows_observed == 0
                            || bank.cumulative_remote_tokens < self.config.min_bank_remote_tokens
                        {
                            continue;
                        }

                        // O(K) minimum resident EWMA scan (avoids O(K log K) sort on
                        // banks where no remote candidate can beat hysteresis or the
                        // global top-`max_swaps` gain floor).
                        let mut all_occupied = true;
                        let mut min_evict_ewma = f64::INFINITY;
                        for &slot_ge in &bank.slots {
                            match slot_ge {
                                None => {
                                    all_occupied = false;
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
                        let cooldown_active = bank.in_cooldown(cooldown_windows);
                        if cooldown_active && all_occupied {
                            continue;
                        }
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
                        if all_occupied && scratch.unshadowed[0].0 < min_abs {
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
                            a.2.is_some()
                                .cmp(&b.2.is_some())
                                .then_with(|| a.0.total_cmp(&b.0))
                                .then_with(|| a.1.cmp(&b.1))
                        });

                        let pairs = scratch.unshadowed.len().min(scratch.resident_order.len());
                        for i in 0..pairs {
                            let (cand_ewma, cand_ge) = scratch.unshadowed[i];
                            let (evict_ewma, slot_idx, evicted_ge) = scratch.resident_order[i];
                            // A cooldown bank may still fill empty slots, but it
                            // never replaces a resident shadow in the same window.
                            if cooldown_active && evicted_ge.is_some() {
                                break;
                            }
                            // The noise floor bounds replacements of resident
                            // shadows; filling an empty slot accepts any positive
                            // candidate because it strictly reduces remote traffic.
                            if evicted_ge.is_some() && cand_ewma < min_abs {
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
                                        // A tied replacement must not displace a fill
                                        // from this bank when the global budget binds.
                                        .then_with(|| {
                                            evicted_ge
                                                .is_some()
                                                .cmp(&worst.swap.evicted_global_expert_id.is_some())
                                        })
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
                            let (expert_bytes, swap_us) = *transfer.get_or_insert_with(|| {
                                (
                                    self.config.expert_bytes_for_layer(layer),
                                    self.config.estimated_swap_us_for_layer(layer),
                                )
                            });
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
        let table_patches = with_ordered_destinations(&proposals, |copies, _| -> Result<_> {
            let groups = copies.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1));
            let mut table_patches = Vec::with_capacity(copies.len());
            for group in groups {
                let (layer, rank, _, _) = group[0];
                let mut next_slots = self.banks[layer * self.config.world_size + rank]
                    .slots
                    .clone();
                for &(_, _, slot, expert) in group {
                    next_slots[slot] = Some(expert);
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

            Ok(table_patches)
        })?;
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
            let idx = self.bank_idx(swap.layer, swap.dst_rank)?;
            let k = self.banks[idx].slots.len();
            ensure!(
                swap.dst_shadow_slot < k,
                "swap shadow slot {} out of bounds for layer {} (K={k})",
                swap.dst_shadow_slot,
                swap.layer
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

        with_ordered_destinations(&plan.swaps, |copies, order| {
            order.extend(0..plan.table_patches.len());
            order.sort_unstable_by_key(|&i| {
                let p = &plan.table_patches[i];
                (p.layer, p.rank)
            });
            let mut groups = copies.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1));
            for &i in order.iter() {
                let patch = &plan.table_patches[i];
                let idx = self.bank_idx(patch.layer, patch.rank)?;
                let Some(group) = groups.next() else {
                    bail!("redirect patch without a matching copy bank");
                };
                ensure!(
                    (group[0].0, group[0].1) == (patch.layer, patch.rank),
                    "redirect patch bank disagrees with copy destinations"
                );
                ensure!(
                    patch.slots.len() == self.banks[idx].slots.len(),
                    "table patch ({}, {}) slots len {} != K={}",
                    patch.layer,
                    patch.rank,
                    patch.slots.len(),
                    self.banks[idx].slots.len()
                );
                ensure!(
                    patch.shadow_local_expert_id.len() == self.total_experts,
                    "table patch ({}, {}) len {} != total_experts {}",
                    patch.layer,
                    patch.rank,
                    patch.shadow_local_expert_id.len(),
                    self.total_experts
                );
                // Before Phase 0b and after quiescence the targeted slots may
                // differ. All untargeted slots must still match the resident bank.
                let mut remaining = group;
                for (slot, &actual) in patch.slots.iter().enumerate() {
                    let expected = match remaining.split_first() {
                        Some((&(_, _, dst, expert), rest)) if dst == slot => {
                            remaining = rest;
                            Some(expert)
                        }
                        _ => self.banks[idx].slots[slot],
                    };
                    ensure!(
                        actual == expected,
                        "redirect slot {slot} disagrees with copied weights"
                    );
                }
                ensure!(remaining.is_empty(), "duplicate shadow copy destination");
                validate_shadow_expert_table_matches_slots(
                    &patch.shadow_local_expert_id,
                    &patch.slots,
                    patch.rank,
                    self.config.world_size,
                    self.config.local_experts,
                    self.config.expert_layout,
                )?;
            }
            ensure!(groups.next().is_none(), "copy bank missing redirect patch");
            Ok(())
        })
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
                let prev_table = self.banks[idx].table.clone();
                let mut quiesced_slots = prev_slots.clone();
                let mut quiesced_table = prev_table.clone();
                for slot in target_slots {
                    if let Some(ge) = quiesced_slots[slot].take() {
                        let ge_idx = ge as usize;
                        ensure!(
                            ge_idx < quiesced_table.len(),
                            "shadow slot {slot} on rank {rank} expert {ge} out of table range"
                        );
                        quiesced_table[ge_idx] = -1;
                    }
                }
                // Record the bank before the device write: `upload_shadow_table`
                // may copy the quiesced table and then fail its fence, so the
                // failing bank must be included in rollback to its pre-quiesce
                // table even though its host slots were never mutated.
                quiesced_prev.push((idx, layer, rank, prev_slots, prev_table));
                if let Err(err) = backend.upload_shadow_table(layer, rank, &quiesced_table) {
                    quiesce_err = Some(err);
                    break;
                }
                self.banks[idx].replace_slots(quiesced_slots, quiesced_table);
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
                        self.banks[idx].replace_slots(rb_slots, rb_table);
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
                // We hold exclusive access until all uploads succeed. The
                // banks still contain the post-quiesce, pre-publication bytes.
                for rb in plan.table_patches[..=uploaded].iter().rev() {
                    let idx = rb.layer * self.config.world_size + rb.rank;
                    if backend
                        .upload_shadow_table(rb.layer, rb.rank, &self.banks[idx].table)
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
            bank.clone_slots_from(&patch.slots, &patch.shadow_local_expert_id);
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
            let prev_table = self.banks[idx].table.clone();
            let mut quiesced_slots = prev_slots.clone();
            let mut quiesced_table: Arc<[i32]> = Arc::from(prev_table.as_slice());
            let redirects = Arc::make_mut(&mut quiesced_table);
            for slot in target_slots {
                if let Some(ge) = quiesced_slots[slot].take() {
                    redirects[ge as usize] = -1;
                }
            }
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
        // A failed vote restores every device table. Reject the entire batch
        // before mutating even one host bank, including on a bad final patch.
        let mut previous = None;
        for p in patches {
            let idx = self.bank_idx(p.layer, p.rank)?;
            let bank = &self.banks[idx];
            ensure!(
                previous.is_none_or(|last| last < idx),
                "unordered or duplicate quiesce bank"
            );
            previous = Some(idx);
            ensure!(
                p.prev_slots == bank.slots && p.prev_table == bank.table,
                "stale quiesce patch for bank {idx}"
            );
            ensure!(
                p.quiesced_slots.len() == bank.slots.len()
                    && p.quiesced_slots
                        .iter()
                        .zip(&bank.slots)
                        .all(|(new, old)| new.is_none() || new == old),
                "quiesce patch must only clear resident slots in bank {idx}"
            );
            validate_shadow_expert_table_matches_slots(
                &p.quiesced_table,
                &p.quiesced_slots,
                p.rank,
                self.config.world_size,
                self.config.local_experts,
                self.config.expert_layout,
            )?;
        }
        for p in patches {
            let idx = p.layer * self.config.world_size + p.rank;
            self.banks[idx].clone_slots_from(&p.quiesced_slots, &p.quiesced_table);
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
    ) -> Result<ShadowRollbackTables> {
        let mut out = Vec::with_capacity(plan.table_patches.len());
        for patch in &plan.table_patches {
            // Quiesce patches come from the ordered bank map; plan patches
            // may arrive in any order and retain their original upload order.
            let key = (patch.layer, patch.rank);
            let table = match quiesce_patches.binary_search_by_key(&key, |q| (q.layer, q.rank)) {
                Ok(i) => Arc::clone(&quiesce_patches[i].quiesced_table),
                Err(_) => {
                    let idx = self.bank_idx(patch.layer, patch.rank)?;
                    Arc::from(self.banks[idx].table.as_slice())
                }
            };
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
            bank.clone_slots_from(&patch.slots, &patch.shadow_local_expert_id);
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
        self.oracle_cache.invalidate();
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
    pub(crate) fn oracle_report(&mut self) -> &super::shadow_oracle::ShadowOracleReport {
        let config = &self.config;
        let banks = &self.banks;
        self.oracle_cache.get_or_compute(
            banks.iter().enumerate().map(|(idx, bank)| {
                (
                    idx / config.world_size,
                    idx % config.world_size,
                    bank.cumulative_counts.as_slice(),
                )
            }),
            config.num_layers,
            config.world_size,
            config.local_experts,
            |layer| config.slots_for_layer(layer),
            config.expert_layout,
        )
    }

    /// Compute the hindsight oracle upper bound (`0..=10_000` bps) on remote
    /// routed token deflection across all `(layer, rank)` banks had each bank
    /// shadowed its exact top-`K` hottest remote experts over the observed
    /// cumulative histograms.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn oracle_topk_remote_deflected_bps(&mut self) -> u32 {
        self.oracle_report().active_topk_bps
    }

    /// Snapshot live controller configuration and cumulative refresh counters
    /// for boot reporting and `/health`.
    #[must_use]
    pub(crate) fn health_snapshot(
        &mut self,
        planes_per_layer: usize,
        bytes_per_expert_layer: u64,
        live_oracle: Option<&super::shadow_oracle::ShadowOracleReport>,
    ) -> ShadowEplbHealthSnapshot {
        let (populated_slots, total_slots) = self.populated_slot_counts();
        let shadow_vram_bytes_per_rank = self.config.shadow_vram_bytes_per_rank(
            total_slots / self.config.world_size,
            bytes_per_expert_layer,
        );
        let oracle = match live_oracle {
            Some(report) => report,
            None => self.oracle_report(),
        };
        let oracle_topk_remote_deflected_bps = oracle.active_topk_bps;
        let oracle_curve = oracle.curve;
        let elastic_active_k_layer_alloc = oracle.elastic_active_k_layer_alloc.clone();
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
                oracle_topk_remote_deflected_bps,
                oracle_curve,
                ..ShadowRoutingSummary::default()
            },
            elastic_active_k_layer_alloc,
        }
    }
}

/// Independent uniform-K reference for the multi-budget oracle tests.
#[cfg(test)]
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
mod elastic_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod redirect_table_tests;
