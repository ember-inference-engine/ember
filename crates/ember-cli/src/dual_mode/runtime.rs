//! Owner-routed mirror-lane runtime coordinator for one-package dual-mode
//! serving (`TP-Attention + EP-MoE` narrow ↔ `DP-Attention + EP-MoE` wide;
//! `david/ember#998`).
//!
//! ## Why owner-routed mirror lanes eliminate mid-stream socket migration
//!
//! Switching `world_proxy` between TP4's 4-socket broadcast and DP-EP's
//! 1-socket routing cannot seamlessly transition a request mid-SSE-stream:
//! `Narrow -> Wide` would sever 3 of 4 open rank HTTP streams, and
//! `Wide -> Narrow` would have to splice a live TCP socket onto 3 ranks that
//! never received the request.
//!
//! Instead, `world_proxy` stays permanently in single-owner routing
//! (`world_proxy/dp_ep.rs`): every request always has **one** `owner_rank`
//! holding its TCP `NetConn`, SSE formatter, `OutputDecoder`, and `Grammar`
//! matcher. Because all `W` ranks share one process (`RankWorld`):
//!
//! * In [`ExecutionMode::Wide`]: each rank executes only its own owned `Live`
//!   lanes (identical to existing DP4-EP4).
//! * In [`ExecutionMode::Narrow`]: each non-owner rank holds a lightweight
//!   [`MirrorLane`] (local KV page IDs, `narrow_slot`, `consumed_tokens`,
//!   `pending_token`, shared `Arc<[u32]>` tokens — zero `NetConn`, zero
//!   duplicate tokenization or SSE formatting) and stages the exact same
//!   ordered narrow cohort in lockstep. `Narrow -> Wide` simply drops
//!   `MirrorLane`s (retaining whole prefix blocks in local `SessionCache`)
//!   with **0 B, 0 ms, and zero TCP socket handoff**.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{ensure, Result};
use serde_json::Value;

use crate::launch_plan::ProgressClock;
use crate::rank_group::DpEpEpochSync;
use crate::session_cache::BlockDigest;

use super::checkpoint_index::{EvictionRetireOutcome, WidePeerCandidate};
use super::digest_cache::SnapshotPublishDisposition;
use super::live::{
    DualModeCohortSync, DualModeOutcomeBatch, DualModeOutcomeReport, DualModeRankReport,
    DualModeStepDecision, Phase2SyncBatch, Phase2SyncReport,
};
use super::p2p_transfer::{
    plan_wide_peer_hydration_with_source, PeerStateRowSource, PointToPointTransferPlan,
    PointToPointTransferReceipt, WidePeerHydrationDecision, WidePeerHydrationPolicy,
    WidePeerHydrationRejection,
};
use super::shadow_eplb::{
    CudaShadowP2pBackend, EpShadowMode, ShadowEplbConfig, ShadowEplbController,
    ShadowEplbHealthSnapshot, ShadowLayerRankBinding, ShadowQuiescePatch, ShadowRankMemoryTable,
    ShadowRankRegistration, ShadowRefreshPlan, ShadowRefreshReceipt, ShadowRoutingSummary,
    ShadowWindowMetrics,
};
use super::shadow_oracle::{ShadowOracleCache, ShadowOracleCurve, ShadowOracleReport};
use super::shadow_probe::ShadowProbeDrain;
use super::shadow_refresh::{
    ShadowRankDeviceOps, ShadowRefreshCoordinator, ShadowRefreshStepOutcome,
    SHADOW_REFRESH_BARRIER_TIMEOUT,
};
use super::transfer::{PeerMemoryTable, PeerRankMemory};
use super::{
    CheckpointHydrationPlan, DualModeController, DualModeObservation, DualModePolicy,
    DualModeStats, ExecutionMode, ModeAction, NarrowCatalogPartition, TransferGeometry,
    TransitionReason, WideToNarrowPlan,
};

const MODE_NARROW: u8 = 0;
const MODE_WIDE: u8 = 1;

fn encode_mode(mode: ExecutionMode) -> u8 {
    match mode {
        ExecutionMode::Narrow => MODE_NARROW,
        ExecutionMode::Wide => MODE_WIDE,
    }
}

fn decode_mode(raw: u8) -> ExecutionMode {
    match raw {
        MODE_NARROW => ExecutionMode::Narrow,
        _ => ExecutionMode::Wide,
    }
}

/// Lightweight follower-rank mirror of a live request owned by another rank
/// while the fleet executes in [`ExecutionMode::Narrow`].
///
/// Holds no TCP socket, HTTP parser, SSE encoder, or duplicate grammar matcher;
/// carries only the GPU staging state needed to execute `narrow-*` graphs in
/// lockstep with `owner_rank`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MirrorLane {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) generation: i64,
    pub(crate) consumed_tokens: usize,
    pub(crate) pending_token: Option<u32>,
    pub(crate) penalties_active: bool,
    pub(crate) prompt_tokens: Arc<[u32]>,
    pub(crate) block_digests: Vec<BlockDigest>,
    pub(crate) page_ids: Vec<u32>,
}

/// Metadata broadcast by `owner_rank` over `RankWorld` when a new request
/// arrives during [`ExecutionMode::Narrow`] so the `W - 1` sibling ranks create
/// their [`MirrorLane`]s and hydrate any single-rank parked checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NarrowJoinDescriptor {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) generation: i64,
    pub(crate) prompt_tokens: Arc<[u32]>,
    pub(crate) penalties_active: bool,
    pub(crate) hydration: Option<CheckpointHydrationPlan>,
}

/// Per-step delta published by `owner_rank` after one `narrow-*` wave so
/// follower ranks advance, retire, or park their [`MirrorLane`]s identically
/// and rank 0 calibrates the narrow split-depth controller across all lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NarrowStepOutcome {
    pub(crate) lane_id: u64,
    pub(crate) accepted_tokens: usize,
    pub(crate) new_pending_token: Option<u32>,
    pub(crate) finished: bool,
    pub(crate) newly_completed_blocks: Vec<BlockDigest>,
    /// Censored draft survival trials (`survival_extent`) observed on a
    /// speculative step; `0` on prefill or dense decode steps.
    pub(crate) spec_offered: usize,
    /// Accepted draft count on a speculative step; `0` on non-spec steps.
    pub(crate) spec_accepted: usize,
}

impl MirrorLane {
    /// Apply `owner_rank`'s published step delta to keep follower-rank
    /// `consumed_tokens`, `pending_token`, and block digests in lockstep.
    pub(crate) fn apply_step_outcome(&mut self, outcome: &NarrowStepOutcome) -> Result<()> {
        ensure!(
            outcome.lane_id == self.lane_id,
            "step outcome lane_id {} does not match MirrorLane {}",
            outcome.lane_id,
            self.lane_id
        );
        self.consumed_tokens = self.consumed_tokens.saturating_add(outcome.accepted_tokens);
        self.pending_token = outcome.new_pending_token;
        self.block_digests
            .extend_from_slice(&outcome.newly_completed_blocks);
        Ok(())
    }
}

/// Point-in-time dual-mode telemetry snapshot serialized into `/health`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DualModeHealthSnapshot {
    pub(crate) active_mode: ExecutionMode,
    pub(crate) mirror_in_flight: bool,
    pub(crate) policy: DualModePolicy,
    pub(crate) stats: DualModeStats,
    pub(crate) last_observation: Option<DualModeObservation>,
    pub(crate) peer_memory_ready: bool,
    pub(crate) p2p_bytes_transferred: u64,
    pub(crate) checkpoint_hydrations: u64,
    pub(crate) wide_peer_hydration: WidePeerHydrationStatsSnapshot,
    pub(crate) narrow_catalog: Option<NarrowCatalogPartition>,
    pub(crate) shadow_eplb: Option<ShadowEplbHealthSnapshot>,
    pub(crate) cp_sharded_kv: Option<super::sharded_kv::ShardedKvHealthSnapshot>,
}

impl DualModeHealthSnapshot {
    #[must_use]
    pub(crate) fn to_json(&self) -> Value {
        let mode = match self.active_mode {
            ExecutionMode::Narrow => "narrow",
            ExecutionMode::Wide => "wide",
        };
        let transitions = serde_json::json!({
            "last_widen_reason": self.stats.last_widen_reason.map(|r| r.as_str()),
            "widen_by_reason": {
                "lane_count": self.stats.widen_lane_count,
                "kv_budget": self.stats.widen_kv_budget,
                "tool_mask": self.stats.widen_tool_mask,
                "peer_headroom": self.stats.widen_peer_headroom,
                "host_return": self.stats.widen_host_return,
                "narrow_graph_class_missing": self.stats.widen_graph_class,
                "heavy_cold_prefill_burst": self.stats.widen_cold_prefill,
                "unclassified": self.stats.widen_unclassified,
            },
        });
        let last_observation = self.last_observation.map(|obs| {
            serde_json::json!({
                "active_lanes": obs.active_lanes,
                "active_fleet_pages": obs.active_fleet_pages,
                "pages_per_rank": obs.pages_per_rank,
                "min_peer_free_pages": obs.min_peer_free_pages,
                "pending_mirror_pages": obs.pending_mirror_pages,
            })
        });
        let mut obj = serde_json::json!({
            "active_mode": mode,
            "mirror_in_flight": self.mirror_in_flight,
            "peer_memory_ready": self.peer_memory_ready,
            "p2p_bytes_transferred": self.p2p_bytes_transferred,
            "checkpoint_hydrations": self.checkpoint_hydrations,
            "wide_peer_hydration": {
                "attempts": self.wide_peer_hydration.attempts,
                "hits": self.wide_peer_hydration.hits,
                "async_in_flight_submitted": self.wide_peer_hydration.async_in_flight_submitted,
                "declines": self.wide_peer_hydration.declines,
                "declines_by_reason": {
                    "not_ready": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::NotReady),
                    "no_candidate": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::NoCandidate),
                    "insufficient_gain": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::InsufficientGain),
                    "insufficient_headroom": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::InsufficientHeadroom),
                    "exceeds_transfer_budget": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::ExceedsTransferBudget),
                    "not_profitable_vs_prefill": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::NotProfitableVsPrefill),
                    "validation_failed": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::ValidationFailed),
                    "snapshot_ring_full": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::SnapshotRingFull),
                    "lease_or_hygiene_failed": self.wide_peer_hydration.decline_count(WidePeerHydrationDeclineReason::LeaseOrHygieneFailed),
                },
                "hydrated_tokens": self.wide_peer_hydration.hydrated_tokens,
                "recompute_avoided_tokens": self.wide_peer_hydration.recompute_avoided_tokens,
                "bytes_copied": self.wide_peer_hydration.bytes_copied,
                "pages_copied": self.wide_peer_hydration.pages_copied,
                "cached_blocks_reused": self.wide_peer_hydration.cached_blocks_reused,
                "evictions_deferred_by_pin": self.wide_peer_hydration.evictions_deferred_by_pin,
                "rollbacks": self.wide_peer_hydration.rollbacks,
                "active_pins": self.wide_peer_hydration.active_pins,
                "pinned_checkpoints": self.wide_peer_hydration.pinned_checkpoints,
            },
            "policy": {
                "world_size": self.policy.world_size,
                "enter_max_lanes": self.policy.enter_max_lanes,
                "leave_above_lanes": self.policy.leave_above_lanes,
                "enter_dwell_rounds": self.policy.enter_dwell_rounds,
                "max_kv_pool_fraction_bps": self.policy.max_kv_pool_fraction_bps,
                "min_free_pages_per_peer": self.policy.min_free_pages_per_peer,
            },
            "stats": {
                "narrow_rounds": self.stats.narrow_rounds,
                "wide_rounds": self.stats.wide_rounds,
                "narrow_to_wide": self.stats.narrow_to_wide,
                "wide_to_narrow": self.stats.wide_to_narrow,
                "mirror_starts": self.stats.mirror_starts,
                "mirror_aborts": self.stats.mirror_aborts,
            },
            "transitions": transitions,
            "last_observation": last_observation,
        });
        if let (Some(catalog), Some(map)) = (&self.narrow_catalog, obj.as_object_mut()) {
            map.insert("narrow_catalog".to_string(), catalog.to_json());
        }
        if let (Some(shadow), Some(map)) = (&self.shadow_eplb, obj.as_object_mut()) {
            map.insert("shadow_eplb".to_string(), shadow.to_json());
        }
        if let (Some(sharded), Some(map)) = (&self.cp_sharded_kv, obj.as_object_mut()) {
            map.insert("cp_sharded_kv_decode".to_string(), sharded.to_json());
        }
        obj
    }
}

struct FallbackOracleTracker {
    num_layers: usize,
    world_size: usize,
    local_experts: usize,
    shadow_slots: Box<[usize]>,
    layout: ember_core::EpExpertLayout,
    banks: Vec<Vec<u64>>,
    oracle_cache: ShadowOracleCache,
}

impl FallbackOracleTracker {
    fn new(
        num_layers: usize,
        world_size: usize,
        local_experts: usize,
        shadow: Option<ember_core::EpShadowContract>,
        layout: ember_core::EpExpertLayout,
    ) -> Self {
        let shadow_slots = match shadow.and_then(|s| s.layer_experts) {
            Some(layers) => layers
                .into_iter()
                .filter(|&k| k != 0)
                .map(usize::from)
                .collect(),
            None => vec![shadow.map_or(0, |s| s.experts_per_rank); num_layers].into_boxed_slice(),
        };
        let total_experts = world_size.saturating_mul(local_experts);
        let bank_count = num_layers.saturating_mul(world_size);
        Self {
            num_layers,
            world_size,
            local_experts,
            shadow_slots,
            layout,
            banks: vec![vec![0u64; total_experts]; bank_count],
            oracle_cache: ShadowOracleCache::default(),
        }
    }

    fn observe(&mut self, layer: usize, rank: usize, counts: &[u64]) {
        if rank >= self.world_size {
            return;
        }
        let idx = layer.saturating_mul(self.world_size).saturating_add(rank);
        let Some(bank) = self.banks.get_mut(idx) else {
            return;
        };
        self.oracle_cache.invalidate();
        for (dst, &c) in bank.iter_mut().zip(counts.iter()) {
            *dst = dst.saturating_add(c);
        }
    }

    fn reset_rank(&mut self, rank: usize) {
        if rank >= self.world_size {
            return;
        }
        self.oracle_cache.invalidate();
        for layer in 0..self.num_layers {
            let idx = layer.saturating_mul(self.world_size).saturating_add(rank);
            if let Some(bank) = self.banks.get_mut(idx) {
                bank.fill(0);
            }
        }
    }

    fn oracle_report(&mut self) -> &ShadowOracleReport {
        let banks = &self.banks;
        let shadow_slots = &self.shadow_slots;
        let (num_layers, world_size, local_experts, layout) = (
            self.num_layers,
            self.world_size,
            self.local_experts,
            self.layout,
        );
        self.oracle_cache.get_or_compute(
            banks
                .iter()
                .enumerate()
                .map(|(idx, counts)| (idx / world_size, idx % world_size, counts.as_slice())),
            num_layers,
            world_size,
            local_experts,
            |layer| shadow_slots[layer],
            layout,
        )
    }
}

/// Outcome of flushing synchronized per-`(layer, rank)` staging histograms
/// into [`ShadowEplbController`] and planning an online P2P refresh.
pub(crate) enum ShadowRefreshPlanDecision {
    /// No new routing traffic arrived or no bank has reached warmup
    /// (`min_bank_remote_tokens`); keep sampling armed without advancing sleep.
    WarmingOrIdle,
    /// Warm banks observed new routing traffic and zero swaps beat hysteresis.
    ConvergedEmpty,
    /// Validated multi-rank refresh plan ready for 4-phase atomic P2P execution.
    Proposed {
        plan: ShadowRefreshPlan,
        quiesce_patches: Vec<ShadowQuiescePatch>,
        pre_phase3_tables: super::shadow_eplb::ShadowRollbackTables,
    },
}

struct ShadowEplbWorldInner {
    mode: EpShadowMode,
    selection: Option<ember_core::EpShadowSelection>,
    registrations: Vec<Option<ShadowRankRegistration>>,
    controller: Option<ShadowEplbController>,
    static_only_reason: Option<String>,
    planes_per_layer: usize,
    bytes_per_expert_layer: u64,
    last_snapshot: Option<ShadowEplbHealthSnapshot>,
    routing: ShadowRoutingSummary,
    elastic_active_k_layer_alloc: Vec<u8>,
    fallback_oracle: Option<FallbackOracleTracker>,
    /// Synchronized per-`(layer, rank)` staging histograms accumulated from
    /// asynchronous probe drains and flushed into `controller` once per
    /// lockstep Barrier-0 checkpoint so EWMA windows stay aligned across ranks.
    staged_windows: Vec<Vec<u64>>,
    staged_dirty: Vec<bool>,
    staged_num_layers: usize,
    staged_total_experts: usize,
    /// Number of ranks currently inside the boot `self_test` window.
    self_test_active_ranks: usize,
}

impl ShadowEplbWorldInner {
    fn new(world_size: usize) -> Self {
        Self {
            mode: EpShadowMode::Auto,
            selection: None,
            registrations: vec![None; world_size.max(1)],
            controller: None,
            static_only_reason: None,
            planes_per_layer: 0,
            bytes_per_expert_layer: 0,
            last_snapshot: None,
            routing: ShadowRoutingSummary::default(),
            elastic_active_k_layer_alloc: Vec::new(),
            fallback_oracle: None,
            staged_windows: Vec::new(),
            staged_dirty: Vec::new(),
            staged_num_layers: 0,
            staged_total_experts: 0,
            self_test_active_ranks: 0,
        }
    }

    fn snapshot(&mut self) -> Option<ShadowEplbHealthSnapshot> {
        if let Some(ctrl) = &mut self.controller {
            // Drains update the live histogram before staged windows reach
            // the controller. Select it first, avoiding a second sort and
            // allocation after each flush while the world lock is held.
            let live = self
                .fallback_oracle
                .as_mut()
                .map(FallbackOracleTracker::oracle_report)
                .filter(|r| {
                    r.active_topk_bps > 0
                        || r.curve != ShadowOracleCurve::default()
                        || !r.elastic_active_k_layer_alloc.is_empty()
                });
            let mut snap =
                ctrl.health_snapshot(self.planes_per_layer, self.bytes_per_expert_layer, live);
            snap.mode = self.mode;
            snap.selection = self.selection;
            snap.routing = ShadowRoutingSummary {
                oracle_topk_remote_deflected_bps: snap.routing.oracle_topk_remote_deflected_bps,
                oracle_curve: snap.routing.oracle_curve,
                ..self.routing
            };
            if self.mode == EpShadowMode::Off {
                snap.adaptive_ready = false;
                snap.populated_slots = 0;
                snap.static_only_reason = Some("disabled via --ep-shadow=off".into());
            } else if self.mode == EpShadowMode::Static {
                snap.adaptive_ready = false;
                snap.static_only_reason =
                    Some("frozen static export-time slots via --ep-shadow=static".into());
            }
            Some(snap)
        } else {
            self.last_snapshot.as_ref().map(|base| {
                let mut snap = base.clone();
                snap.mode = self.mode;
                if snap.selection.is_none() {
                    snap.selection = self.selection;
                }
                let mut routing = self.routing;
                if let Some(fb) = self.fallback_oracle.as_mut() {
                    let report = fb.oracle_report();
                    routing.oracle_topk_remote_deflected_bps = report.active_topk_bps;
                    routing.oracle_curve = report.curve;
                    snap.elastic_active_k_layer_alloc = report.elastic_active_k_layer_alloc.clone();
                } else {
                    snap.elastic_active_k_layer_alloc = self.elastic_active_k_layer_alloc.clone();
                }
                snap.routing = routing;
                snap
            })
        }
    }
}

struct DualModeInner {
    controller: DualModeController,
    narrow_catalog: Option<NarrowCatalogPartition>,
    peer_slots: Vec<Option<PeerRankMemory>>,
    /// World-monotonic device `Generation[slot]` high-water mark per physical
    /// request slot so every rank's `init*` / `restore*` (Wide admission,
    /// Narrow join, and PR #1951 in-place/relocated Phase-2c `restore*`)
    /// strictly satisfies `_admission_validate`'s `epoch > Generation[slot]`.
    slot_epochs: BTreeMap<i64, i64>,
    /// Bounded history of `(seq, retired_lane_ids)` for owner lanes that exited
    /// Narrow mode outside `run_narrow_spec_step` / `run_narrow_decode_step`
    /// (e.g., client disconnect or KV-grow failure) so follower ranks promptly
    /// release their `LiveMirror` KV leases and cached-prefix reader pins.
    retired_mirrors: Vec<(u64, Vec<u64>)>,
    p2p_bytes_transferred: u64,
    checkpoint_hydrations: u64,
}

/// Primitive key mirroring `serve::lanes::SharedHeadKey`:
/// `(aligned_boundary, token_fnv1a_digest, is_speculative_arm, reasoning_expected)`.
pub(crate) type NarrowHeadKey = (usize, u64, bool, bool);

#[derive(Default)]
struct NarrowPioneerCoordinator {
    active: std::collections::HashMap<NarrowHeadKey, usize>,
    published: std::collections::HashMap<NarrowHeadKey, Vec<(usize, i64)>>,
    boot_chunk_lanes: BTreeSet<u64>,
}

/// Typed decline reason for Wide-mode cross-rank BAR1 P2P prefix hydration
/// telemetry in `/health` and `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum WidePeerHydrationDeclineReason {
    NotReady = 0,
    NoCandidate = 1,
    InsufficientGain = 2,
    InsufficientHeadroom = 3,
    ExceedsTransferBudget = 4,
    NotProfitableVsPrefill = 5,
    ValidationFailed = 6,
    SnapshotRingFull = 7,
    LeaseOrHygieneFailed = 8,
}

impl WidePeerHydrationDeclineReason {
    pub(crate) const COUNT: usize = 9;
    pub(crate) const ALL: [Self; Self::COUNT] = [
        Self::NotReady,
        Self::NoCandidate,
        Self::InsufficientGain,
        Self::InsufficientHeadroom,
        Self::ExceedsTransferBudget,
        Self::NotProfitableVsPrefill,
        Self::ValidationFailed,
        Self::SnapshotRingFull,
        Self::LeaseOrHygieneFailed,
    ];

    #[inline]
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::NotReady => "not_ready",
            Self::NoCandidate => "no_candidate",
            Self::InsufficientGain => "insufficient_gain",
            Self::InsufficientHeadroom => "insufficient_headroom",
            Self::ExceedsTransferBudget => "exceeds_transfer_budget",
            Self::NotProfitableVsPrefill => "not_profitable_vs_prefill",
            Self::ValidationFailed => "validation_failed",
            Self::SnapshotRingFull => "snapshot_ring_full",
            Self::LeaseOrHygieneFailed => "lease_or_hygiene_failed",
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn from_rejection(rej: WidePeerHydrationRejection) -> Self {
        match rej {
            WidePeerHydrationRejection::SameRank
            | WidePeerHydrationRejection::MissingSnapshotRow => Self::NotReady,
            WidePeerHydrationRejection::InsufficientGain { .. } => Self::InsufficientGain,
            WidePeerHydrationRejection::InsufficientHeadroom { .. } => Self::InsufficientHeadroom,
            WidePeerHydrationRejection::ExceedsTransferBudget { .. } => Self::ExceedsTransferBudget,
            WidePeerHydrationRejection::NotProfitableVsPrefill { .. } => {
                Self::NotProfitableVsPrefill
            }
        }
    }
}

/// Lock-free telemetry counters for Wide-mode cross-rank BAR1 P2P prefix
/// hydration (`Refs #2334`).
#[derive(Default)]
struct WidePeerHydrationAtomicStats {
    attempts: AtomicU64,
    hits: AtomicU64,
    async_in_flight_submitted: AtomicU64,
    declines: AtomicU64,
    declines_by_reason: [AtomicU64; WidePeerHydrationDeclineReason::COUNT],
    hydrated_tokens: AtomicU64,
    recompute_avoided_tokens: AtomicU64,
    bytes_copied: AtomicU64,
    pages_copied: AtomicU64,
    cached_blocks_reused: AtomicU64,
    evictions_deferred_by_pin: AtomicU64,
    rollbacks: AtomicU64,
}

/// Point-in-time snapshot of [`WidePeerHydrationAtomicStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WidePeerHydrationStatsSnapshot {
    pub(crate) attempts: u64,
    pub(crate) hits: u64,
    pub(crate) async_in_flight_submitted: u64,
    pub(crate) declines: u64,
    pub(crate) declines_by_reason: [u64; WidePeerHydrationDeclineReason::COUNT],
    pub(crate) hydrated_tokens: u64,
    pub(crate) recompute_avoided_tokens: u64,
    pub(crate) bytes_copied: u64,
    pub(crate) pages_copied: u64,
    pub(crate) cached_blocks_reused: u64,
    pub(crate) evictions_deferred_by_pin: u64,
    pub(crate) rollbacks: u64,
    /// Total active reader pin refcount across all concurrent peer readers.
    pub(crate) active_pins: usize,
    /// Distinct parked checkpoints currently holding at least one reader pin.
    pub(crate) pinned_checkpoints: usize,
}

impl WidePeerHydrationStatsSnapshot {
    #[inline]
    #[must_use]
    pub(crate) const fn decline_count(&self, reason: WidePeerHydrationDeclineReason) -> u64 {
        self.declines_by_reason[reason as usize]
    }
}

/// Compact head/tail cache signature mirroring [`crate::serve::dp_ep_wave::dual_mode_step::CachedHeadSig`]
/// for O(1) dirty-checked Wide parked-checkpoint publication.
pub(crate) type WideCachedHeadSig = (
    usize,
    u64,
    Option<(i64, usize, bool)>,
    Option<(i64, usize, bool)>,
);

/// Synchronization mode for [`DualModeWorldState::sync_rank_wide_parked_checkpoints_filtered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParkedCheckpointSyncMode {
    /// Skip in O(1) when `(head_sig, ring_key, page_tokens, require_speculative_arm,
    /// vmm_limit, vmm_epoch)` match the last sync; otherwise apply incremental
    /// `synced_ids` registration/pruning without wiping surviving IDs.
    Incremental,
    /// Clear `synced_ids` and force full re-registration + pruning of every
    /// surviving slot (used strictly after an optimistic pre-mutation
    /// retirement in `ParkedCheckpointStore` was rolled back while the local
    /// `CachedRing` stayed intact).
    ForceRepublishAll,
}

type WideParkedSyncSig = (
    WideCachedHeadSig,
    (u64, u64),
    usize,
    bool,
    Option<u32>,
    u64,
    u64,
);

type WideParkedSyncSlot = Mutex<(
    Option<WideParkedSyncSig>,
    super::digest_cache::DualModeDigestCache,
)>;

/// Nonblocking subtree retirement stops at the first peer pin. Earlier
/// retirements must be republished if the owner cannot complete migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubtreeRetireStatus {
    Ready { retired_any: bool },
    Pinned { retired_any: bool },
}

/// RAII cross-rank BAR1 P2P reader pin protecting `(owner_rank, snapshot_row)`
/// and its parked KV pages against owner-side `SessionCache` eviction until
/// every queued GPU copy finishes.
///
/// Automatically releases the pin on [`Drop`] so errors, rollbacks, or early
/// returns can never strand a pinned source checkpoint.
pub(crate) struct WidePeerHydrationPin {
    dm: Arc<DualModeWorldState>,
    checkpoint_id: u64,
    owner_rank: usize,
    snapshot_row: usize,
    released: bool,
}

impl WidePeerHydrationPin {
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn checkpoint_id(&self) -> u64 {
        self.checkpoint_id
    }

    #[must_use]
    pub(crate) fn owner_rank(&self) -> usize {
        self.owner_rank
    }

    #[must_use]
    pub(crate) fn snapshot_row(&self) -> usize {
        self.snapshot_row
    }

    #[must_use]
    pub(crate) fn dm_arc(&self) -> Arc<DualModeWorldState> {
        Arc::clone(&self.dm)
    }

    /// Explicitly release the pin early (e.g., immediately after verifying the
    /// GPU transfer event completed). Idempotent.
    pub(crate) fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if !self.released {
            self.released = true;
            let _ = self.dm.unpin_parked_checkpoint(self.checkpoint_id);
        }
    }
}

impl Drop for WidePeerHydrationPin {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// Atomically looked-up, cost-gated, and reader-pinned Wide-mode cross-rank P2P
/// prefix hydration ready for [`super::p2p_transfer::execute_pinned_wide_peer_hydration`].
pub(crate) struct PinnedWidePeerHydration {
    pub(crate) pin: WidePeerHydrationPin,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) candidate: WidePeerCandidate,
    pub(crate) plan: PointToPointTransferPlan,
    pub(crate) hit_blocks: usize,
    pub(crate) hit_tokens: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) saved_tokens: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) estimated_prefill_us: u64,
}

/// Test-only event and stream-sync state attached to [`DualModeWorldState`] for
/// deterministic CPU simulation of deferred CUDA events and failed drain paths
/// without mutating `MockVramPeerBackend`.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct TestAsyncWideEventState {
    stream_syncs: AtomicUsize,
    event_records: AtomicUsize,
    stream_waits: AtomicUsize,
    defer_recorded_events: AtomicBool,
    fail_stream_sync: AtomicBool,
    event_states: Mutex<std::collections::HashMap<(usize, u64), std::result::Result<bool, String>>>,
}

#[cfg(test)]
impl TestAsyncWideEventState {
    pub(crate) fn stream_sync_count(&self) -> usize {
        self.stream_syncs.load(Ordering::Relaxed)
    }

    pub(crate) fn event_record_count(&self) -> usize {
        self.event_records.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub(crate) fn stream_wait_count(&self) -> usize {
        self.stream_waits.load(Ordering::Relaxed)
    }

    pub(crate) fn set_defer_recorded_events(&self, defer: bool) {
        self.defer_recorded_events.store(defer, Ordering::Release);
    }

    pub(crate) fn set_fail_stream_sync(&self, fail: bool) {
        self.fail_stream_sync.store(fail, Ordering::Release);
    }

    pub(crate) fn record_event(&self, rank: usize, event: u64) {
        self.event_records.fetch_add(1, Ordering::Relaxed);
        let ready = !self.defer_recorded_events.load(Ordering::Acquire);
        self.event_states
            .lock()
            .unwrap()
            .insert((rank, event), Ok(ready));
    }

    pub(crate) fn record_stream_wait(&self) {
        self.stream_waits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn check_stream_sync(&self) -> Result<()> {
        self.stream_syncs.fetch_add(1, Ordering::Relaxed);
        if self.fail_stream_sync.load(Ordering::Acquire) {
            anyhow::bail!("mock stream_sync failed");
        }
        Ok(())
    }

    pub(crate) fn complete_event(&self, rank: usize, event: u64) {
        self.event_states
            .lock()
            .unwrap()
            .insert((rank, event), Ok(true));
    }

    pub(crate) fn fail_event(&self, rank: usize, event: u64, msg: impl Into<String>) {
        self.event_states
            .lock()
            .unwrap()
            .insert((rank, event), Err(msg.into()));
    }

    pub(crate) fn event_query(&self, rank: usize, event: u64) -> Result<bool> {
        match self.event_states.lock().unwrap().get(&(rank, event)) {
            Some(Ok(ready)) => Ok(*ready),
            Some(Err(msg)) => anyhow::bail!("{msg}"),
            None => anyhow::bail!("test async wide event ({rank}, {event:#x}) was never recorded"),
        }
    }

    pub(crate) fn event_sync(&self, rank: usize, event: u64) -> Result<()> {
        let mut states = self.event_states.lock().unwrap();
        match states.get(&(rank, event)) {
            Some(Err(msg)) => anyhow::bail!("{msg}"),
            Some(Ok(_)) => {
                states.insert((rank, event), Ok(true));
                Ok(())
            }
            None => anyhow::bail!("test async wide event ({rank}, {event:#x}) was never recorded"),
        }
    }
}

/// Settlement outcome of a destination-side [`AsyncWidePinWatcher`] poll or
/// blocking drain.
pub(crate) enum AsyncWidePinSettle {
    InFlight,
    Completed(super::p2p_transfer::PointToPointTransferReceipt),
    /// `guard` is `Some` when the destination itself observed the failure while
    /// the source pin was still held, allowing destination rollback to run
    /// `stream_sync(p2p_stream)` before releasing the source pin.
    Failed {
        err: String,
        guard: Option<super::p2p_transfer::AsyncWidePeerHydrationInFlight>,
    },
}

enum AsyncWidePinWatcherState {
    InFlight {
        guard: super::p2p_transfer::AsyncWidePeerHydrationInFlight,
    },
    Completed(Option<super::p2p_transfer::PointToPointTransferReceipt>),
    Consumed,
}

/// Shared completion handle bridging one destination rank's asynchronous
/// (`PeerTransferSync::RecordEvent`) Wide P2P prefix hydration with owner-rank
/// eviction retirement.
///
/// Guarantees deadlock freedom when `dst_rank` enters a world barrier while its
/// GPU P2P DMA is still running and `owner_rank` concurrently calls
/// `retire_parked_slot_for_eviction_blocking`: `owner_rank` polls the recorded
/// CUDA completion event under `self.state` (using `dst_ctx`), immediately
/// transitions `InFlight` -> `Completed` and releases `WidePeerHydrationPin`
/// once the hardware DMA finishes, while preserving the transfer receipt for
/// `dst_rank` to commit into `self.cached` on its next wave boundary.
///
/// Lock ordering: `DualModeWorldState::async_wide_pin_waiters` (leaf) is never
/// held while locking `AsyncWidePinWatcher::state`; `state` may acquire
/// `DualModeLiveState` only inside `guard.complete()`/`guard.abort()`.
/// Teardown safety: `dst_rank` always unregisters the watcher and locks
/// `self.state` inside `force_finish_blocking`/`force_abort_for_stop` before
/// destroying `event` or dropping its CUDA context (`dst_ctx`).
pub(crate) struct AsyncWidePinWatcher {
    owner_rank: usize,
    snapshot_row: usize,
    dst_rank: usize,
    dst_ctx: u64,
    event: u64,
    state: Mutex<AsyncWidePinWatcherState>,
}

impl AsyncWidePinWatcher {
    pub(crate) fn new(
        owner_rank: usize,
        snapshot_row: usize,
        dst_rank: usize,
        dst_ctx: u64,
        event: u64,
        guard: super::p2p_transfer::AsyncWidePeerHydrationInFlight,
    ) -> Arc<Self> {
        Arc::new(Self {
            owner_rank,
            snapshot_row,
            dst_rank,
            dst_ctx,
            event,
            state: Mutex::new(AsyncWidePinWatcherState::InFlight { guard }),
        })
    }

    /// Non-blocking owner-side probe called when an eviction encounters
    /// `EvictionRetireOutcome::PinnedByPeer`. Returns `true` if this watcher is
    /// no longer holding its reader pin (either newly settled or already settled).
    pub(crate) fn poll_for_owner(
        &self,
        query: impl FnOnce(usize, u64, u64) -> Result<bool>,
    ) -> bool {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(*st, AsyncWidePinWatcherState::InFlight { .. }) {
            return true;
        }
        match query(self.dst_rank, self.dst_ctx, self.event) {
            Ok(false) => false,
            Ok(true) => {
                let prev = std::mem::replace(&mut *st, AsyncWidePinWatcherState::Completed(None));
                if let AsyncWidePinWatcherState::InFlight { guard } = prev {
                    let receipt = guard.complete();
                    *st = AsyncWidePinWatcherState::Completed(Some(receipt));
                }
                true
            }
            Err(_err) => {
                // Fail closed: keep `InFlight { guard }` and the owner-side
                // source pin held rather than releasing source pages while a
                // queued BAR1 P2P DMA may still be reading them. The
                // destination rank will observe the error on its own poll or
                // blocking drain and run `stream_sync(p2p_stream)` before
                // releasing `guard`.
                false
            }
        }
    }

    /// Non-blocking destination-side probe consuming the settled receipt or
    /// error once the GPU event has completed (including when an owner rank
    /// already released the pin via [`Self::poll_for_owner`]).
    pub(crate) fn try_take_settled(
        &self,
        query: impl FnOnce(usize, u64, u64) -> Result<bool>,
    ) -> AsyncWidePinSettle {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match std::mem::replace(&mut *st, AsyncWidePinWatcherState::Consumed) {
            AsyncWidePinWatcherState::InFlight { guard } => {
                match query(self.dst_rank, self.dst_ctx, self.event) {
                    Ok(false) => {
                        *st = AsyncWidePinWatcherState::InFlight { guard };
                        AsyncWidePinSettle::InFlight
                    }
                    Ok(true) => AsyncWidePinSettle::Completed(guard.complete()),
                    Err(err) => AsyncWidePinSettle::Failed {
                        err: format!("{err:#}"),
                        guard: Some(guard),
                    },
                }
            }
            AsyncWidePinWatcherState::Completed(Some(receipt)) => {
                AsyncWidePinSettle::Completed(receipt)
            }
            AsyncWidePinWatcherState::Completed(None) => AsyncWidePinSettle::Failed {
                err: "async wide peer hydration receipt missing".to_string(),
                guard: None,
            },
            AsyncWidePinWatcherState::Consumed => AsyncWidePinSettle::Failed {
                err: "async wide peer hydration already consumed".to_string(),
                guard: None,
            },
        }
    }

    /// Blocking destination-side drain called before reusing `dual_mode_p2p_stream`,
    /// tearing down an epoch, or dropping `Serving`.
    pub(crate) fn force_finish_blocking(
        &self,
        sync: impl FnOnce(usize, u64, u64) -> Result<()>,
    ) -> AsyncWidePinSettle {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match std::mem::replace(&mut *st, AsyncWidePinWatcherState::Consumed) {
            AsyncWidePinWatcherState::InFlight { guard } => {
                match sync(self.dst_rank, self.dst_ctx, self.event) {
                    Ok(()) => AsyncWidePinSettle::Completed(guard.complete()),
                    Err(err) => AsyncWidePinSettle::Failed {
                        err: format!("{err:#}"),
                        guard: Some(guard),
                    },
                }
            }
            AsyncWidePinWatcherState::Completed(Some(receipt)) => {
                AsyncWidePinSettle::Completed(receipt)
            }
            AsyncWidePinWatcherState::Completed(None) => AsyncWidePinSettle::Failed {
                err: "async wide peer hydration receipt missing".to_string(),
                guard: None,
            },
            AsyncWidePinWatcherState::Consumed => AsyncWidePinSettle::Failed {
                err: "async wide peer hydration already consumed".to_string(),
                guard: None,
            },
        }
    }

    /// Immediate stop/shutdown abort releasing any held peer pin without
    /// waiting on a dead or torn-down CUDA context.
    pub(crate) fn force_abort_for_stop(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let AsyncWidePinWatcherState::InFlight { guard } =
            std::mem::replace(&mut *st, AsyncWidePinWatcherState::Consumed)
        {
            guard.abort();
        }
    }
}

/// Process-wide dual-mode coordination state attached to `RankWorld` when a
/// package declares `dp_ep_narrow_lanes > 0`.
pub(crate) struct DualModeWorldState {
    policy: DualModePolicy,
    active_mode: AtomicU8,
    mirror_in_flight: AtomicBool,
    retired_mirror_seq: AtomicU64,
    wide_transition_snapshot_needed: AtomicBool,
    narrow_prefill_streak: AtomicUsize,
    enter_max_lanes: usize,
    /// World-monotonic maximum `Serving::submission` folded across all `W`
    /// ranks at every `agree_step`, ensuring asymmetric rank-local `snapshot*`
    /// rungs never desync `seq` / `completion_frame` across ranks.
    world_submission: AtomicI64,
    /// Frozen cross-rank peer memory geometry published once all `W` ranks
    /// complete boot registration (`0` mutexes on every hot step).
    peer_table: OnceLock<Arc<PeerMemoryTable>>,
    /// Frozen cross-rank shadow-expert device bindings published once all `W`
    /// ranks complete `--ep-shadow-experts` boot discovery.
    shadow_eplb_table: OnceLock<Arc<ShadowRankMemoryTable>>,
    /// Lock-free readiness flag mirroring `shadow_eplb_table.is_some()` AND
    /// live adaptive controller installed AND mode allows adaptive refresh.
    shadow_adaptive_active: AtomicBool,
    /// Lock-free gate active while boot `self_test` is running so synthetic
    /// self-test prompts never pollute shadow EWMA, cooldowns, or P2P swaps.
    shadow_self_test_active: AtomicBool,
    shadow_eplb: Mutex<ShadowEplbWorldInner>,
    shadow_refresh: ShadowRefreshCoordinator,
    wide_hydration_stats: WidePeerHydrationAtomicStats,
    /// Exact count of currently parked checkpoints in `sync` live state
    /// (updated under `sync.with_live_state`, read lock-free with `Acquire`).
    parked_checkpoint_count: AtomicUsize,
    /// Exact total active cross-rank P2P reader pin refcount across live and
    /// retired-pending-unpin checkpoints (`0` enables lock-free fast paths in
    /// `is_parked_slot_p2p_pinned` during `demote_for_room_in`).
    active_p2p_pin_refs: AtomicUsize,
    /// Monotonic counter incremented every time any cross-rank P2P reader pin
    /// is released so `VramBusyGate` wakes even when a released pin is
    /// immediately replaced by another pin at the same total refcount.
    p2p_pin_release_epoch: AtomicU64,
    /// Single-atomic sum `parked_checkpoint_count + active_p2p_pin_refs`
    /// published under `sync.with_live_state` so `try_retire_parked_slot_for_eviction`
    /// has a strictly linearizable lock-free `NotRegistered` fast path when
    /// both are simultaneously zero.
    parked_or_pinned_count: AtomicUsize,
    /// Conservative bitmask of ranks (`0..63`, bit `63` = overflow for `>= 63`)
    /// that may currently hold a parked checkpoint with a physical snapshot row.
    parked_snapshot_ranks_mask: AtomicU64,
    /// Per-rank exact maximum `parked_tokens` among live snapshot checkpoints
    /// (synchronized under `sync.with_live_state` via `sync_parked_atomics`),
    /// enabling a lock-free `< 5 ns` `no_candidate` fast-exit before hashing
    /// `dm_chain` or building `dst_cached_blocks`.
    parked_snapshot_max_tokens_by_rank: Vec<AtomicUsize>,
    /// Overflow maximum `parked_tokens` for any synthetic rank `>= degree`.
    parked_snapshot_max_tokens_overflow: AtomicUsize,
    /// Per-rank incremental digest cache + last-synced signature for
    /// authoritative parked-checkpoint publication (`0` cross-rank contention
    /// and zero dual-cache `synced_ids` races).
    wide_parked_sync: Vec<WideParkedSyncSlot>,
    #[cfg(test)]
    wide_parked_fast_path_hits: Vec<AtomicUsize>,
    has_narrow_published_heads: AtomicBool,
    /// Bit `r` is set iff rank `r` owns at least one active Narrow cold
    /// shared-head pioneer claim in `narrow_pioneers.active`. Maintained under
    /// the same mutex so the steady no-claim `sync_rank_narrow_pioneers` path
    /// can return lock-free and zero-allocation.
    narrow_pioneer_owners: AtomicU64,
    narrow_pioneers: Mutex<NarrowPioneerCoordinator>,
    #[cfg(test)]
    narrow_pioneer_fast_path_skips: AtomicUsize,
    cp_sharded_kv: super::sharded_kv::CpShardedKvCoordinator,
    inner: Mutex<DualModeInner>,
    sync: DualModeCohortSync,
    async_wide_pin_waiters: Mutex<Vec<Arc<AsyncWidePinWatcher>>>,
    #[cfg(test)]
    test_backend: OnceLock<Arc<super::transfer::test_vram::MockVramPeerBackend>>,
    #[cfg(test)]
    test_async_wide_events: TestAsyncWideEventState,
}

impl std::fmt::Debug for DualModeWorldState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualModeWorldState")
            .field("active_mode", &self.active_mode())
            .finish_non_exhaustive()
    }
}

impl DualModeWorldState {
    #[must_use]
    pub(crate) fn new(policy: DualModePolicy) -> Self {
        Self::with_sync(policy, Duration::from_secs(30), None)
    }

    #[must_use]
    pub(crate) fn with_sync(
        policy: DualModePolicy,
        timeout: Duration,
        progress: Option<Arc<ProgressClock>>,
    ) -> Self {
        let controller = DualModeController::new(policy);
        let initial = encode_mode(controller.mode());
        let initial_mirror = controller.mirror_in_flight();
        let initial_wide_snap = controller.needs_wide_transition_snapshot();
        let enter_max_lanes = policy.enter_max_lanes;
        let degree = policy.world_size.max(1);
        let slots = vec![None; degree];
        Self {
            policy,
            active_mode: AtomicU8::new(initial),
            mirror_in_flight: AtomicBool::new(initial_mirror),
            retired_mirror_seq: AtomicU64::new(0),
            wide_transition_snapshot_needed: AtomicBool::new(initial_wide_snap),
            narrow_prefill_streak: AtomicUsize::new(0),
            enter_max_lanes,
            world_submission: AtomicI64::new(0),
            peer_table: OnceLock::new(),
            shadow_eplb_table: OnceLock::new(),
            shadow_adaptive_active: AtomicBool::new(false),
            shadow_self_test_active: AtomicBool::new(false),
            shadow_eplb: Mutex::new(ShadowEplbWorldInner::new(degree)),
            shadow_refresh: ShadowRefreshCoordinator::new(degree, SHADOW_REFRESH_BARRIER_TIMEOUT),
            wide_hydration_stats: WidePeerHydrationAtomicStats::default(),
            parked_checkpoint_count: AtomicUsize::new(0),
            active_p2p_pin_refs: AtomicUsize::new(0),
            p2p_pin_release_epoch: AtomicU64::new(0),
            parked_or_pinned_count: AtomicUsize::new(0),
            parked_snapshot_ranks_mask: AtomicU64::new(0),
            parked_snapshot_max_tokens_by_rank: (0..degree).map(|_| AtomicUsize::new(0)).collect(),
            parked_snapshot_max_tokens_overflow: AtomicUsize::new(0),
            wide_parked_sync: (0..degree)
                .map(|_| Mutex::new((None, super::digest_cache::DualModeDigestCache::default())))
                .collect(),
            #[cfg(test)]
            wide_parked_fast_path_hits: (0..degree).map(|_| AtomicUsize::new(0)).collect(),
            has_narrow_published_heads: AtomicBool::new(false),
            narrow_pioneer_owners: AtomicU64::new(0),
            narrow_pioneers: Mutex::new(NarrowPioneerCoordinator::default()),
            #[cfg(test)]
            narrow_pioneer_fast_path_skips: AtomicUsize::new(0),
            cp_sharded_kv: super::sharded_kv::CpShardedKvCoordinator::new(
                degree,
                timeout,
                progress.clone(),
            ),
            inner: Mutex::new(DualModeInner {
                controller,
                narrow_catalog: None,
                peer_slots: slots,
                slot_epochs: BTreeMap::new(),
                retired_mirrors: Vec::new(),
                p2p_bytes_transferred: 0,
                checkpoint_hydrations: 0,
            }),
            sync: DualModeCohortSync::new(degree, timeout, progress),
            async_wide_pin_waiters: Mutex::new(Vec::new()),
            #[cfg(test)]
            test_backend: OnceLock::new(),
            #[cfg(test)]
            test_async_wide_events: TestAsyncWideEventState::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn install_test_backend(
        &self,
        backend: Arc<super::transfer::test_vram::MockVramPeerBackend>,
    ) {
        let _ = self.test_backend.set(backend);
    }

    #[cfg(test)]
    pub(crate) fn test_backend(
        &self,
    ) -> Option<Arc<super::transfer::test_vram::MockVramPeerBackend>> {
        self.test_backend.get().cloned()
    }

    #[cfg(test)]
    pub(crate) fn test_async_wide_events(&self) -> &TestAsyncWideEventState {
        &self.test_async_wide_events
    }

    #[must_use]
    pub(crate) fn policy(&self) -> DualModePolicy {
        self.policy
    }

    #[must_use]
    pub(crate) fn mirror_in_flight(&self) -> bool {
        self.mirror_in_flight.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn enter_max_lanes(&self) -> usize {
        self.enter_max_lanes
    }

    /// Lock-free check of whether the next `Wide`-mode step could initiate or
    /// commit a `Wide -> Narrow` transition and needs full per-lane/cache
    /// snapshots in `DualModeRankReport`.
    #[must_use]
    pub(crate) fn needs_wide_transition_snapshot(&self) -> bool {
        self.wide_transition_snapshot_needed.load(Ordering::Acquire)
    }

    fn sync_controller_atomics(&self, controller: &DualModeController) {
        self.active_mode
            .store(encode_mode(controller.mode()), Ordering::Release);
        self.mirror_in_flight
            .store(controller.mirror_in_flight(), Ordering::Release);
        self.wide_transition_snapshot_needed.store(
            controller.needs_wide_transition_snapshot(),
            Ordering::Release,
        );
    }

    pub(crate) fn force_widen(&self) {
        self.force_widen_because(TransitionReason::Unclassified);
    }

    /// Force an immediate `Narrow -> Wide` transition and attribute it in the
    /// `/health` transition counters.
    pub(crate) fn force_widen_because(&self, reason: TransitionReason) {
        self.reset_narrow_prefill_streak();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.force_widen_because(reason);
        self.sync_controller_atomics(&guard.controller);
    }

    pub(crate) fn defer_mirror_start_for_prefill(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.defer_mirror_start_for_prefill();
        self.sync_controller_atomics(&guard.controller);
    }

    pub(crate) fn cancel_unstarted_mirror_plan(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.cancel_unstarted_mirror_plan();
        self.sync_controller_atomics(&guard.controller);
    }

    pub(crate) fn abort_in_flight_mirror(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.abort_in_flight_mirror();
        self.sync_controller_atomics(&guard.controller);
    }

    pub(crate) fn reset_low_load_dwell(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.reset_low_load_dwell();
        self.sync_controller_atomics(&guard.controller);
    }

    /// Reset to [`ExecutionMode::Narrow`] when the fleet drains to zero active
    /// lanes (`Done`), clearing any stale Phase-1 plan.
    pub(crate) fn reset_to_narrow_on_idle(&self) {
        let _ = self.take_active_phase1_plan();
        self.reset_narrow_prefill_streak();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.controller.reset_to_narrow_on_idle();
        self.sync_controller_atomics(&guard.controller);
    }

    /// Fold the maximum rank-local `Serving::submission` observed at a step
    /// boundary into the world-wide atomic high-water mark.
    pub(crate) fn record_world_submission(&self, max_submission: i64) {
        self.world_submission
            .fetch_max(max_submission, Ordering::AcqRel);
    }

    /// Read the world-wide synchronized `Serving::submission` high-water mark
    /// folded during the most recent `agree_step`.
    #[must_use]
    pub(crate) fn world_submission(&self) -> i64 {
        self.world_submission.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn agreed_step_rounds(&self) -> u64 {
        self.sync.step_rounds()
    }

    #[must_use]
    pub(crate) fn narrow_prefill_streak(&self) -> usize {
        self.narrow_prefill_streak.load(Ordering::Acquire)
    }

    pub(crate) fn note_narrow_prefill_step(&self) {
        self.note_narrow_prefill_steps(1);
    }

    pub(crate) fn note_narrow_prefill_steps(&self, steps: usize) {
        let _ =
            self.narrow_prefill_streak
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_add(steps))
                });
    }

    pub(crate) fn reset_narrow_prefill_streak(&self) {
        if self.narrow_prefill_streak.load(Ordering::Acquire) != 0 {
            self.narrow_prefill_streak.store(0, Ordering::Release);
        }
    }

    /// Allocate the next strictly increasing device `Generation[slot]` epoch
    /// across all `W` ranks so `epoch > Generation[slot]` holds on every rank
    /// across Wide admissions, Narrow joins, and Phase-2c `restore*` (including
    /// in-place owner slots).
    pub(crate) fn alloc_slot_epoch(&self, slot: i64, min_existing: i64) -> i64 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.slot_epochs.entry(slot).or_insert(0);
        let next = (*entry).max(min_existing).saturating_add(1).max(1);
        *entry = next;
        next
    }

    /// Record an externally staged `Generation[slot]` epoch into the world
    /// high-water mark so future allocations for `slot` stay strictly greater.
    pub(crate) fn observe_slot_epoch(&self, slot: i64, epoch: i64) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.slot_epochs.entry(slot).or_insert(0);
        if epoch > *entry {
            *entry = epoch;
        }
    }

    /// Monotonic sequence number bumped whenever any owner lane retires out of
    /// Narrow mode outside a narrow step outcome exchange. Steady steps perform
    /// a single lock-free atomic load.
    #[must_use]
    pub(crate) fn retired_mirror_seq(&self) -> u64 {
        self.retired_mirror_seq.load(Ordering::Acquire)
    }

    /// Broadcast out-of-band retired Narrow lane IDs so sibling ranks drop any
    /// orphaned `LiveMirror`s, KV `PageLease`s, and `CachedPrefix` reader pins.
    pub(crate) fn record_retired_narrow_lanes(&self, lanes: Vec<u64>) {
        if lanes.is_empty() {
            return;
        }
        const MAX_RETIRED_HISTORY: usize = 64;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next_seq = self
            .retired_mirror_seq
            .load(Ordering::Relaxed)
            .saturating_add(1);
        guard.retired_mirrors.push((next_seq, lanes));
        if guard.retired_mirrors.len() > MAX_RETIRED_HISTORY {
            let drain = guard.retired_mirrors.len() - MAX_RETIRED_HISTORY;
            guard.retired_mirrors.drain(..drain);
        }
        self.retired_mirror_seq.store(next_seq, Ordering::Release);
    }

    /// Return `(latest_seq, lane_ids)` retired strictly after `seen_seq`.
    #[must_use]
    pub(crate) fn retired_narrow_lanes_since(&self, seen_seq: u64) -> (u64, Vec<u64>) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let latest = self.retired_mirror_seq.load(Ordering::Acquire);
        let mut out = Vec::new();
        for (seq, ids) in &guard.retired_mirrors {
            if *seq > seen_seq {
                out.extend_from_slice(ids);
            }
        }
        (latest, out)
    }

    pub(crate) fn abort(&self, reason: String) {
        self.cp_sharded_kv.abort(reason.clone());
        self.sync.abort(reason);
    }

    /// Process-wide Row 8 CP sharded-KV decode coordinator (`Refs #2479`).
    #[inline]
    #[must_use]
    pub(crate) fn cp_sharded_kv(&self) -> &super::sharded_kv::CpShardedKvCoordinator {
        &self.cp_sharded_kv
    }

    pub(crate) fn agree_step(
        self: &Arc<Self>,
        rank: usize,
        report: DualModeRankReport,
        epoch_sync: Arc<DpEpEpochSync>,
    ) -> Result<Arc<DualModeStepDecision>> {
        self.sync
            .agree_step(rank, report, epoch_sync, Arc::clone(self))
    }

    pub(crate) fn exchange_outcomes(
        &self,
        rank: usize,
        report: DualModeOutcomeReport,
    ) -> Result<Arc<DualModeOutcomeBatch>> {
        self.sync.exchange_outcomes(rank, report)
    }

    pub(crate) fn world_barrier(&self, rank: usize) -> Result<()> {
        self.sync.world_barrier(rank)
    }

    pub(crate) fn exchange_phase2_sync(
        &self,
        rank: usize,
        report: Phase2SyncReport,
    ) -> Result<Arc<Phase2SyncBatch>> {
        self.sync.exchange_phase2_sync(rank, report)
    }

    pub(crate) fn agree_narrow_split_verify(
        &self,
        rank: usize,
        leader_packed: Option<usize>,
    ) -> Result<usize> {
        self.sync.agree_narrow_split_verify(rank, leader_packed)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn agree_narrow_sa_midpoint<F>(
        &self,
        rank: usize,
        cohort_len: usize,
        prop_depth: usize,
        sa_ext_depth: usize,
        owned_rows: Vec<crate::mtp_serve::sa_tail::NarrowSaOwnedRow>,
        leader_decide: F,
    ) -> Result<Arc<super::live::NarrowSaMidpointDecision>>
    where
        F: FnOnce(
            &crate::mtp_serve::sa_tail::NarrowSaMergedBatch,
        ) -> Result<(usize, Vec<u8>, Vec<u8>)>,
    {
        self.sync.agree_narrow_sa_midpoint(
            rank,
            cohort_len,
            prop_depth,
            sa_ext_depth,
            owned_rows,
            leader_decide,
        )
    }

    pub(crate) fn with_narrow_split_depth<R>(
        &self,
        f: impl FnOnce(&mut crate::mtp_serve::split_depth::SplitDepthController) -> R,
    ) -> R {
        self.sync.with_narrow_split_depth(f)
    }

    #[must_use]
    pub(crate) fn choose_narrow_split_verify(
        &self,
        batch: usize,
        lanes: &[crate::mtp_serve::split_depth::SplitLaneInput<'_>],
        candidates: &[&crate::mtp_serve::NamedSpecGraph],
    ) -> crate::mtp_serve::split_depth::SplitVerifyChoice {
        self.sync.with_narrow_split_depth(|ctrl| {
            ctrl.choose_verify_graph_scheduled(batch, lanes, candidates)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_narrow_split_round(
        &self,
        batch: usize,
        packed: usize,
        draft_us: u64,
        mid_us: u64,
        verify_us: u64,
        extra_host_us: u64,
        steady: bool,
        emitted: usize,
        outcomes: &[crate::mtp_serve::split_depth::SplitLaneOutcome<'_>],
    ) {
        self.sync.with_narrow_split_depth(|ctrl| {
            ctrl.observe_round_with_host(
                batch,
                packed,
                draft_us,
                mid_us,
                verify_us,
                extra_host_us,
                steady,
                emitted,
                outcomes,
            );
        });
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn narrow_split_estimated_total_us(&self, batch: usize, packed: usize) -> f64 {
        self.sync
            .with_narrow_split_depth(|ctrl| ctrl.estimated_total_us(batch, packed))
    }

    #[cfg(test)]
    pub(crate) fn with_narrow_split_depth_for_test<R>(
        &self,
        f: impl FnOnce(&mut crate::mtp_serve::split_depth::SplitDepthController) -> R,
    ) -> R {
        self.sync.with_narrow_split_depth(f)
    }

    pub(crate) fn set_active_phase1_plan(&self, plan: Option<Arc<WideToNarrowPlan>>) {
        self.sync
            .with_live_state(|st| st.set_active_phase1_plan(plan));
    }

    #[must_use]
    pub(crate) fn active_phase1_plan(&self) -> Option<Arc<WideToNarrowPlan>> {
        self.sync.with_live_state(|st| st.active_phase1_plan())
    }

    pub(crate) fn take_active_phase1_plan(&self) -> Option<Arc<WideToNarrowPlan>> {
        self.sync.with_live_state(|st| st.take_active_phase1_plan())
    }

    fn sync_parked_atomics(&self, st: &super::live::DualModeLiveCoordinatorState) {
        let count = st.parked_checkpoint_count();
        let pins = st.active_parked_pin_ref_count();
        self.parked_checkpoint_count.store(count, Ordering::Release);
        self.active_p2p_pin_refs.store(pins, Ordering::Release);
        self.parked_or_pinned_count
            .store(count.saturating_add(pins), Ordering::Release);
        if count == 0 {
            self.parked_snapshot_ranks_mask.store(0, Ordering::Release);
            for slot in &self.parked_snapshot_max_tokens_by_rank {
                slot.store(0, Ordering::Release);
            }
            self.parked_snapshot_max_tokens_overflow
                .store(0, Ordering::Release);
        } else {
            let degree = self.parked_snapshot_max_tokens_by_rank.len();
            let store = st.parked_checkpoints();
            for (rank, slot) in self.parked_snapshot_max_tokens_by_rank.iter().enumerate() {
                slot.store(store.max_snapshot_tokens_for_rank(rank), Ordering::Release);
            }
            self.parked_snapshot_max_tokens_overflow.store(
                store.max_snapshot_tokens_for_ranks_at_least(degree),
                Ordering::Release,
            );
        }
    }

    /// Lock-free upper bound on the longest parked snapshot checkpoint held by
    /// any sibling rank (`owner_rank != dst_rank`). Returns `0` when no sibling
    /// holds an eligible snapshot checkpoint.
    #[must_use]
    pub(crate) fn max_wide_peer_snapshot_tokens(&self, dst_rank: usize) -> usize {
        let mut best = self
            .parked_snapshot_max_tokens_overflow
            .load(Ordering::Acquire);
        for (rank, slot) in self.parked_snapshot_max_tokens_by_rank.iter().enumerate() {
            if rank != dst_rank {
                best = best.max(slot.load(Ordering::Acquire));
            }
        }
        best
    }

    /// Record one fast-exited Wide P2P hydration attempt declined with
    /// [`WidePeerHydrationDeclineReason::NoCandidate`].
    pub(crate) fn record_wide_peer_hydration_no_candidate_attempt(&self) {
        self.wide_hydration_stats
            .attempts
            .fetch_add(1, Ordering::Relaxed);
        self.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::NoCandidate);
    }

    /// Lock-free check for whether any sibling rank (`owner_rank != dst_rank`)
    /// may currently hold a parked checkpoint with a physical snapshot row
    /// eligible for Wide-mode BAR1 P2P hydration.
    #[must_use]
    pub(crate) fn has_wide_peer_parked_checkpoints(&self, dst_rank: usize) -> bool {
        let mask = self.parked_snapshot_ranks_mask.load(Ordering::Acquire);
        if dst_rank < 63 {
            (mask & !(1u64 << dst_rank)) != 0
        } else {
            mask != 0
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_parked_checkpoint(
        &self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
    ) -> u64 {
        self.register_parked_checkpoint_with_source(
            owner_rank,
            parked_tokens,
            block_digests,
            tail_tokens,
            page_ids,
            snapshot_row,
            snapshot_row.map(PeerStateRowSource::StatePoolRow),
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_parked_checkpoint_with_source(
        &self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
        snapshot_source: Option<PeerStateRowSource>,
    ) -> (u64, Option<u64>) {
        self.sync.with_live_state(|st| {
            let (id, replaced) = st.register_parked_checkpoint(
                owner_rank,
                parked_tokens,
                block_digests,
                tail_tokens,
                page_ids,
                snapshot_row,
                snapshot_source,
            );
            if id != 0 && snapshot_row.is_some() && snapshot_source.is_some() {
                let bit = if owner_rank < 63 {
                    1u64 << owner_rank
                } else {
                    1u64 << 63
                };
                let prev = self.parked_snapshot_ranks_mask.load(Ordering::Relaxed);
                self.parked_snapshot_ranks_mask
                    .store(prev | bit, Ordering::Release);
            }
            self.sync_parked_atomics(st);
            (id, replaced)
        })
    }

    /// Retire and quarantine a parked checkpoint whose hydrated restore was
    /// refused on a peer rank so subsequent retries do not re-hydrate it.
    pub(crate) fn retire_refused_parked_checkpoint(
        &self,
        checkpoint_id: u64,
    ) -> Option<(usize, Option<usize>)> {
        self.sync.with_live_state(|st| {
            let retired = st.retire_refused_parked_checkpoint(checkpoint_id);
            if retired.is_some() {
                self.sync_parked_atomics(st);
            }
            retired
        })
    }

    /// Prune any parked checkpoints previously registered for `owner_rank`
    /// whose `checkpoint_id` is no longer resident in `owner_rank`'s live
    /// `SessionCache`.
    pub(crate) fn retain_rank_parked_checkpoint_ids(
        &self,
        owner_rank: usize,
        live_ids: &std::collections::HashSet<u64>,
    ) {
        self.sync.with_live_state(|st| {
            st.retain_rank_parked_checkpoint_ids(owner_rank, live_ids);
            if live_ids.is_empty() && owner_rank < 63 {
                let prev = self.parked_snapshot_ranks_mask.load(Ordering::Relaxed);
                self.parked_snapshot_ranks_mask
                    .store(prev & !(1u64 << owner_rank), Ordering::Release);
            }
            self.sync_parked_atomics(st);
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_parked_hydration<S>(
        &self,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        peer_cached_blocks: &[S],
        peer_free_pages: &[usize],
        geometry: TransferGeometry,
        allow_exact_resume: bool,
    ) -> Result<Option<(CheckpointHydrationPlan, Option<usize>)>>
    where
        S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
    {
        self.sync.with_live_state(|st| {
            st.lookup_hydration(
                prompt_blocks,
                prompt_tokens,
                prompt_token_ids,
                world_size,
                peer_cached_blocks,
                peer_free_pages,
                geometry,
                allow_exact_resume,
            )
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unpin_parked_checkpoint(&self, checkpoint_id: u64) -> bool {
        self.sync.with_live_state(|st| {
            let ok = st.unpin_parked_checkpoint(checkpoint_id);
            if ok {
                self.p2p_pin_release_epoch.fetch_add(1, Ordering::Release);
            }
            self.sync_parked_atomics(st);
            ok
        })
    }

    /// Single authoritative per-rank parked-checkpoint publisher into
    /// `ParkedCheckpointStore` (shared by both Wide admission dirty-checked
    /// syncs and epoch `sync_parked_checkpoints_to_dual_mode`).
    ///
    /// Keeps `vmm_vram_page_limit` and `vmm_migration_epoch` synchronized so
    /// VMM-demoted pages are excluded consistently, and eliminates dual-cache
    /// `synced_ids` races on `retain_rank_parked_checkpoint_ids`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_rank_wide_parked_checkpoints_with_sources(
        &self,
        rank: usize,
        sig: WideCachedHeadSig,
        ring_key: (u64, u64),
        cached: &std::collections::VecDeque<crate::serve::CachedPrefix>,
        page_tokens: usize,
        require_speculative_arm: bool,
        vmm_vram_page_limit: Option<u32>,
        vmm_migration_epoch: u64,
        overflow_settled_epoch: u64,
        resolve_snapshot_source: impl Fn(i64) -> SnapshotPublishDisposition,
        mode: ParkedCheckpointSyncMode,
    ) {
        let Some(slot) = self.wide_parked_sync.get(rank) else {
            return;
        };
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .1
            .sync_vmm_tier_state(vmm_vram_page_limit, vmm_migration_epoch);
        let full_sig: WideParkedSyncSig = (
            sig,
            ring_key,
            page_tokens.max(1),
            require_speculative_arm,
            vmm_vram_page_limit,
            vmm_migration_epoch,
            overflow_settled_epoch,
        );
        match mode {
            ParkedCheckpointSyncMode::ForceRepublishAll => {
                guard.1.force_resync_parked();
            }
            ParkedCheckpointSyncMode::Incremental => {
                if guard.0.as_ref() == Some(&full_sig) {
                    #[cfg(test)]
                    if let Some(hits) = self.wide_parked_fast_path_hits.get(rank) {
                        hits.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
            }
        }
        guard.1.sync_parked_checkpoints_with_sources_versioned(
            rank,
            cached,
            ring_key,
            page_tokens,
            self,
            require_speculative_arm,
            overflow_settled_epoch,
            resolve_snapshot_source,
        );
        guard.0 = Some(full_sig);
    }

    /// Invalidate cached parked-checkpoint sync IDs for `slots` on `rank` after
    /// an in-place VMM page migration or retired-then-aborted subtree rollback,
    /// preserving all untouched entries' `BlockChain` digests and `synced_ids`.
    pub(crate) fn invalidate_rank_wide_parked_slots(&self, rank: usize, slots: &[i64]) {
        if slots.is_empty() {
            return;
        }
        let Some(slot) = self.wide_parked_sync.get(rank) else {
            return;
        };
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.1.invalidate_synced_slots(slots);
        guard.0 = None;
    }

    /// O(k) parked-checkpoint invalidation for pure cold VMM demotions on
    /// `rank`: drops `slots` from `wide_parked_sync[rank].synced_ids` without
    /// triggering a full `O(N)` rebuild or `force_prune_parked`, advances the
    /// rank-local dirty signature in place when unbroken, and only acquires the
    /// global `DualModeLiveState` lock if any demoted non-snapshot checkpoint
    /// IDs need `O(k)` removal via `by_checkpoint_id` (snapshot checkpoints
    /// were already retired by `retire_subtree_for_vmm_migration`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retire_rank_wide_parked_demoted_slots(
        &self,
        rank: usize,
        sorted_slots: &[i64],
        head_sig_after: WideCachedHeadSig,
        ring_key_before: (u64, u64),
        ring_key_after: (u64, u64),
        vmm_vram_page_limit: Option<u32>,
        epoch_before: u64,
        epoch_after: u64,
    ) {
        if sorted_slots.is_empty() {
            return;
        }
        let Some(slot) = self.wide_parked_sync.get(rank) else {
            return;
        };
        let removed_non_snapshot_ids = {
            let mut guard = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed = guard.1.retire_synced_demoted_slots(
                sorted_slots,
                vmm_vram_page_limit,
                epoch_before,
                epoch_after,
            );
            if guard.1.needs_parked_prune() {
                // A demoted winner can expose an older equal-history source.
                guard.0 = None;
            } else if let Some(ref mut prev_sig) = guard.0 {
                if prev_sig.1 == ring_key_before
                    && prev_sig.4 == vmm_vram_page_limit
                    && prev_sig.5 == epoch_before
                {
                    prev_sig.0 = head_sig_after;
                    prev_sig.1 = ring_key_after;
                    prev_sig.5 = epoch_after;
                } else {
                    guard.0 = None;
                }
            }
            removed
        };
        if !removed_non_snapshot_ids.is_empty() {
            self.sync.with_live_state(|st| {
                st.remove_rank_parked_checkpoint_ids(rank, &removed_non_snapshot_ids);
                self.sync_parked_atomics(st);
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn wide_parked_fast_path_hits(&self, rank: usize) -> usize {
        self.wide_parked_fast_path_hits
            .get(rank)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(crate) fn wide_parked_sync_calls(&self, rank: usize) -> usize {
        self.wide_parked_sync.get(rank).map_or(0, |slot| {
            slot.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1
                .parked_sync_calls()
        })
    }

    /// O(1) check for whether `(owner_rank, snapshot_row)` currently holds any
    /// active cross-rank BAR1 P2P reader pin.
    #[must_use]
    pub(crate) fn is_parked_slot_p2p_pinned(&self, owner_rank: usize, snapshot_row: usize) -> bool {
        if self.active_p2p_pin_refs.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.sync
            .with_live_state(|st| st.is_parked_slot_pinned(owner_rank, snapshot_row))
    }

    /// Snapshot of `snapshot_row`s owned by `owner_rank` with active
    /// cross-rank BAR1 P2P reader pins. Atomic fast path when the world has no
    /// active P2P pins (`O(1)`, zero live-state lock); otherwise one live-state
    /// lock for the whole wave-boundary slot-graph build instead of one per
    /// cached entry. Order is unspecified; callers iterate the pinned rows
    /// directly.
    #[must_use]
    pub(crate) fn pinned_parked_snapshot_rows_for_rank(&self, owner_rank: usize) -> Vec<usize> {
        if self.active_p2p_pin_refs.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        self.sync
            .with_live_state(|st| st.pinned_snapshot_rows_for_rank(owner_rank))
    }

    pub(crate) fn register_async_wide_pin_watcher(&self, watcher: Arc<AsyncWidePinWatcher>) {
        let mut waiters = self
            .async_wide_pin_waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        waiters.push(watcher);
    }

    pub(crate) fn unregister_async_wide_pin_watcher(&self, watcher: &Arc<AsyncWidePinWatcher>) {
        let mut waiters = self
            .async_wide_pin_waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        waiters.retain(|w| !Arc::ptr_eq(w, watcher));
    }

    /// Poll any registered async Wide P2P hydration completion events targeting
    /// `owner_rank` (and optionally `snapshot_row`), releasing completed reader
    /// pins immediately so owner-side eviction can never deadlock behind a
    /// destination rank waiting at a world barrier.
    pub(crate) fn poll_async_wide_pin_watchers_for(
        &self,
        owner_rank: usize,
        snapshot_row: Option<usize>,
        mut query: impl FnMut(usize, u64, u64) -> Result<bool>,
    ) -> bool {
        if self.active_p2p_pin_refs.load(Ordering::Acquire) == 0 {
            return false;
        }
        let matching: Vec<Arc<AsyncWidePinWatcher>> = {
            let waiters = self
                .async_wide_pin_waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if waiters.is_empty() {
                return false;
            }
            waiters
                .iter()
                .filter(|w| {
                    w.owner_rank == owner_rank && snapshot_row.is_none_or(|r| w.snapshot_row == r)
                })
                .cloned()
                .collect()
        };
        let mut settled_any = false;
        for w in matching {
            if w.poll_for_owner(&mut query) {
                settled_any = true;
            }
        }
        settled_any
    }

    /// Linearizable owner-side eviction gate: atomically verifies zero active
    /// peer BAR1 P2P reader pins on `(owner_rank, snapshot_row)` and retires
    /// every matching parked checkpoint from lookup indices before `owner_rank`
    /// frees its KV pages and snapshot row.
    ///
    /// Returns [`EvictionRetireOutcome::PinnedByPeer`] (and increments the
    /// `evictions_deferred_by_pin` telemetry counter) if any peer DMA is
    /// currently reading `(owner_rank, snapshot_row)`.
    pub(crate) fn try_retire_parked_slot_for_eviction(
        &self,
        owner_rank: usize,
        snapshot_row: usize,
    ) -> EvictionRetireOutcome {
        self.try_retire_parked_slot_for_eviction_with_poller(
            owner_rank,
            snapshot_row,
            |_dst_rank, _dst_ctx, _event| {
                #[cfg(test)]
                if self.test_backend.get().is_some() {
                    return self.test_async_wide_events.event_query(_dst_rank, _event);
                }
                Ok(false)
            },
        )
    }

    /// Like [`Self::try_retire_parked_slot_for_eviction`], polling any
    /// registered async Wide P2P completion event targeting `(owner_rank,
    /// snapshot_row)` via `poll_event` on `PinnedByPeer` before deferring.
    pub(crate) fn try_retire_parked_slot_for_eviction_with_poller(
        &self,
        owner_rank: usize,
        snapshot_row: usize,
        mut poll_event: impl FnMut(usize, u64, u64) -> Result<bool>,
    ) -> EvictionRetireOutcome {
        if self.parked_or_pinned_count.load(Ordering::Acquire) == 0 {
            return EvictionRetireOutcome::NotRegistered;
        }
        let mut outcome = self.sync.with_live_state(|st| {
            let out = st.try_retire_parked_slot_for_eviction(owner_rank, snapshot_row);
            if matches!(out, EvictionRetireOutcome::Retired(_)) {
                self.sync_parked_atomics(st);
            }
            out
        });
        if outcome == EvictionRetireOutcome::PinnedByPeer
            && self.poll_async_wide_pin_watchers_for(
                owner_rank,
                Some(snapshot_row),
                &mut poll_event,
            )
        {
            outcome = self.sync.with_live_state(|st| {
                let out = st.try_retire_parked_slot_for_eviction(owner_rank, snapshot_row);
                if matches!(out, EvictionRetireOutcome::Retired(_)) {
                    self.sync_parked_atomics(st);
                }
                out
            });
        }
        if outcome == EvictionRetireOutcome::PinnedByPeer {
            self.wide_hydration_stats
                .evictions_deferred_by_pin
                .fetch_add(1, Ordering::Relaxed);
        }
        outcome
    }

    /// Check and retire a VMM subtree in traversal order under one lock,
    /// polling registered async Wide P2P completion watchers if a slot is
    /// currently pinned. Unlike blocking eviction, leaves the suffix after an
    /// active pin untouched.
    pub(crate) fn try_retire_parked_subtree(
        &self,
        owner_rank: usize,
        slots: &[i64],
    ) -> SubtreeRetireStatus {
        self.try_retire_parked_subtree_with_poller(
            owner_rank,
            slots,
            |_dst_rank, _dst_ctx, _event| {
                #[cfg(test)]
                if self.test_backend.get().is_some() {
                    return self.test_async_wide_events.event_query(_dst_rank, _event);
                }
                Ok(false)
            },
        )
    }

    /// Like [`Self::try_retire_parked_subtree`], polling any registered async
    /// Wide P2P completion event targeting a pinned slot via `poll_event`
    /// before deferring migration.
    pub(crate) fn try_retire_parked_subtree_with_poller(
        &self,
        owner_rank: usize,
        slots: &[i64],
        mut poll_event: impl FnMut(usize, u64, u64) -> Result<bool>,
    ) -> SubtreeRetireStatus {
        if slots.is_empty() || self.parked_or_pinned_count.load(Ordering::Acquire) == 0 {
            return SubtreeRetireStatus::Ready { retired_any: false };
        }
        let mut retired_any = false;
        let mut start = 0usize;
        while start < slots.len() {
            let pinned = self.sync.with_live_state(|st| {
                let mut retired_pass = false;
                let mut hit_pin: Option<(usize, usize)> = None;
                for (offset, &slot) in slots[start..].iter().enumerate() {
                    let Ok(row) = usize::try_from(slot) else {
                        continue;
                    };
                    match st.try_retire_parked_slot_for_eviction(owner_rank, row) {
                        EvictionRetireOutcome::NotRegistered => {}
                        EvictionRetireOutcome::Retired(n) => {
                            if n != 0 {
                                retired_pass = true;
                            }
                        }
                        EvictionRetireOutcome::PinnedByPeer => {
                            hit_pin = Some((start + offset, row));
                            break;
                        }
                    }
                }
                if retired_pass {
                    retired_any = true;
                    self.sync_parked_atomics(st);
                }
                hit_pin
            });
            let Some((pinned_idx, pinned_row)) = pinned else {
                return SubtreeRetireStatus::Ready { retired_any };
            };
            if self.poll_async_wide_pin_watchers_for(owner_rank, Some(pinned_row), &mut poll_event)
            {
                start = pinned_idx;
                continue;
            }
            self.wide_hydration_stats
                .evictions_deferred_by_pin
                .fetch_add(1, Ordering::Relaxed);
            return SubtreeRetireStatus::Pinned { retired_any };
        }
        SubtreeRetireStatus::Ready { retired_any }
    }

    /// Lock-free monotonic epoch incremented on every released sibling P2P/HtoD
    /// reader pin across the world.
    #[inline]
    #[must_use]
    pub(crate) fn p2p_pin_release_epoch(&self) -> u64 {
        self.p2p_pin_release_epoch.load(Ordering::Acquire)
    }

    /// Batched linearizable owner-side eviction retirement for multiple
    /// physical/virtual snapshot rows under a single `DualModeLiveState` lock
    /// acquisition, collecting only the rare rows currently pinned by a sibling
    /// rank for bounded spin-wait retirement.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn retire_parked_slots_for_eviction_blocking(
        &self,
        owner_rank: usize,
        rows: &[usize],
    ) {
        self.retire_parked_slots_for_eviction_blocking_with_poller(
            owner_rank,
            rows,
            |_dst_rank, _dst_ctx, _event| {
                #[cfg(test)]
                if self.test_backend.get().is_some() {
                    return self.test_async_wide_events.event_query(_dst_rank, _event);
                }
                Ok(false)
            },
        );
    }

    /// Like [`Self::retire_parked_slots_for_eviction_blocking`], polling
    /// registered async Wide P2P completion events while waiting on pinned rows.
    pub(crate) fn retire_parked_slots_for_eviction_blocking_with_poller(
        &self,
        owner_rank: usize,
        rows: &[usize],
        mut poll_event: impl FnMut(usize, u64, u64) -> Result<bool>,
    ) {
        if rows.is_empty() || self.parked_or_pinned_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut pinned_rows: Vec<usize> = Vec::new();
        self.sync.with_live_state(|st| {
            let mut retired_any = false;
            for &row in rows {
                match st.try_retire_parked_slot_for_eviction(owner_rank, row) {
                    EvictionRetireOutcome::NotRegistered => {}
                    EvictionRetireOutcome::Retired(_) => retired_any = true,
                    EvictionRetireOutcome::PinnedByPeer => {
                        if !pinned_rows.contains(&row) {
                            pinned_rows.push(row);
                        }
                    }
                }
            }
            if retired_any {
                self.sync_parked_atomics(st);
            }
        });
        if !pinned_rows.is_empty() {
            self.wide_hydration_stats
                .evictions_deferred_by_pin
                .fetch_add(pinned_rows.len() as u64, Ordering::Relaxed);
            for row in pinned_rows {
                let mut spins = 0u32;
                while self.try_retire_parked_slot_for_eviction_with_poller(
                    owner_rank,
                    row,
                    &mut poll_event,
                ) == EvictionRetireOutcome::PinnedByPeer
                {
                    spins = spins.wrapping_add(1);
                    if spins < 256 {
                        std::hint::spin_loop();
                    } else if spins < 1_024 {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                }
            }
        }
    }

    /// Retire every parked checkpoint owned by `owner_rank` and wait until all
    /// active peer P2P / HtoD reader pins referencing `owner_rank` have
    /// drained. Used during clean `Serving` teardown before `SnapshotOverflow`
    /// host/device buffers or KV planes are released.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn retire_all_parked_for_rank_blocking(&self, owner_rank: usize) {
        self.retire_all_parked_for_rank_blocking_with_poller(
            owner_rank,
            |_dst_rank, _dst_ctx, _event| {
                #[cfg(test)]
                if self.test_backend.get().is_some() {
                    return self.test_async_wide_events.event_query(_dst_rank, _event);
                }
                Ok(false)
            },
        );
    }

    /// Like [`Self::retire_all_parked_for_rank_blocking`], polling registered
    /// async Wide P2P completion events while draining pins on teardown.
    pub(crate) fn retire_all_parked_for_rank_blocking_with_poller(
        &self,
        owner_rank: usize,
        mut poll_event: impl FnMut(usize, u64, u64) -> Result<bool>,
    ) {
        if self.parked_or_pinned_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut spins = 0u32;
        loop {
            let outcome = self.sync.with_live_state(|st| {
                let out = st.try_retire_all_parked_for_rank(owner_rank);
                if owner_rank < 63 {
                    let prev = self.parked_snapshot_ranks_mask.load(Ordering::Relaxed);
                    self.parked_snapshot_ranks_mask
                        .store(prev & !(1u64 << owner_rank), Ordering::Release);
                }
                self.sync_parked_atomics(st);
                out
            });
            if outcome != EvictionRetireOutcome::PinnedByPeer {
                break;
            }
            if self.poll_async_wide_pin_watchers_for(owner_rank, None, &mut poll_event) {
                continue;
            }
            spins = spins.wrapping_add(1);
            if spins < 256 {
                std::hint::spin_loop();
            } else if spins < 1_024 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        if let Some(slot) = self.wide_parked_sync.get(owner_rank) {
            let mut guard = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0 = None;
            guard.1.force_resync_parked();
        }
    }

    /// Atomically look up the deepest parked peer snapshot checkpoint for a
    /// Wide-mode admission on `dst_rank`, apply cost/headroom/profitability
    /// gating via [`plan_wide_peer_hydration`], and acquire an RAII
    /// [`WidePeerHydrationPin`] under the same coordinator lock so the owner
    /// rank cannot evict the source pages or snapshot row before DMA completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn acquire_wide_peer_hydration(
        self: &Arc<Self>,
        dst_rank: usize,
        dst_snapshot_row: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        local_hit_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        dst_free_pages: usize,
        geometry: TransferGeometry,
        policy: WidePeerHydrationPolicy,
        allow_exact_resume: bool,
    ) -> Result<Option<PinnedWidePeerHydration>> {
        self.acquire_wide_peer_hydration_inner(
            dst_rank,
            dst_snapshot_row,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            local_hit_tokens,
            dst_cached_blocks,
            dst_free_pages,
            geometry,
            policy,
            allow_exact_resume,
            true,
        )
    }

    /// Re-acquire a [`WidePeerHydrationPin`] after dropping an initial probe
    /// pin to perform lock-free local reclamation or hot-ring overflow demotion
    /// without double-counting `wide_peer_hydration.attempts`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reacquire_wide_peer_hydration(
        self: &Arc<Self>,
        dst_rank: usize,
        dst_snapshot_row: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        local_hit_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        dst_free_pages: usize,
        geometry: TransferGeometry,
        policy: WidePeerHydrationPolicy,
        allow_exact_resume: bool,
    ) -> Result<Option<PinnedWidePeerHydration>> {
        self.acquire_wide_peer_hydration_inner(
            dst_rank,
            dst_snapshot_row,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            local_hit_tokens,
            dst_cached_blocks,
            dst_free_pages,
            geometry,
            policy,
            allow_exact_resume,
            false,
        )
    }

    /// Lazy-`dst_cached_blocks` variant of [`Self::acquire_wide_peer_hydration`]
    /// that defers constructing the caller's `BTreeSet<BlockDigest>` (up to
    /// 3,200+ entries at 400k context) until the Radix Trie actually finds a
    /// matching peer snapshot above `local_hit_tokens + min_gain_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn acquire_wide_peer_hydration_lazy(
        self: &Arc<Self>,
        dst_rank: usize,
        dst_snapshot_row: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        local_hit_tokens: usize,
        dst_cached_cell: &std::cell::OnceCell<BTreeSet<BlockDigest>>,
        build_dst_cached: impl FnOnce() -> BTreeSet<BlockDigest>,
        dst_free_pages: usize,
        geometry: TransferGeometry,
        policy: WidePeerHydrationPolicy,
        allow_exact_resume: bool,
    ) -> Result<Option<PinnedWidePeerHydration>> {
        let mut build_opt = Some(build_dst_cached);
        self.acquire_wide_peer_hydration_inner_with_cached(
            dst_rank,
            dst_snapshot_row,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            local_hit_tokens,
            || {
                dst_cached_cell.get_or_init(|| {
                    build_opt
                        .take()
                        .expect("lazy dst_cached_blocks builder invoked once")()
                })
            },
            dst_free_pages,
            geometry,
            policy,
            allow_exact_resume,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_wide_peer_hydration_inner(
        self: &Arc<Self>,
        dst_rank: usize,
        dst_snapshot_row: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        local_hit_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        dst_free_pages: usize,
        geometry: TransferGeometry,
        policy: WidePeerHydrationPolicy,
        allow_exact_resume: bool,
        count_attempt: bool,
    ) -> Result<Option<PinnedWidePeerHydration>> {
        self.acquire_wide_peer_hydration_inner_with_cached(
            dst_rank,
            dst_snapshot_row,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            local_hit_tokens,
            || dst_cached_blocks,
            dst_free_pages,
            geometry,
            policy,
            allow_exact_resume,
            count_attempt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_wide_peer_hydration_inner_with_cached<'a>(
        self: &Arc<Self>,
        dst_rank: usize,
        dst_snapshot_row: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        local_hit_tokens: usize,
        mut get_dst_cached: impl FnMut() -> &'a BTreeSet<BlockDigest>,
        dst_free_pages: usize,
        geometry: TransferGeometry,
        policy: WidePeerHydrationPolicy,
        allow_exact_resume: bool,
        count_attempt: bool,
    ) -> Result<Option<PinnedWidePeerHydration>> {
        if count_attempt {
            self.wide_hydration_stats
                .attempts
                .fetch_add(1, Ordering::Relaxed);
        }
        let world_size = self.policy.world_size;
        // Fast-path lock-free reject before taking the mode mutex.
        if self.peer_table.get().is_none() || self.active_mode() != ExecutionMode::Wide {
            self.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::NotReady);
            return Ok(None);
        }
        if world_size >= 2
            && dst_rank < world_size
            && geometry.page_tokens > 0
            && (self.parked_checkpoint_count.load(Ordering::Acquire) == 0
                || self.max_wide_peer_snapshot_tokens(dst_rank)
                    < local_hit_tokens
                        .saturating_add(policy.min_gain_tokens)
                        .max(1))
        {
            self.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::NoCandidate);
            return Ok(None);
        }
        // Hold `self.inner` (authoritative mode + peer-table readiness) across
        // `self.sync.with_live_state(...)` so a concurrent `Wide -> Narrow`
        // transition cannot race between the mode check and checkpoint pin.
        // Lock order is strictly `inner -> sync` (`sync` never acquires `inner`).
        let outcome = {
            let mode_guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.peer_table.get().is_none()
                || mode_guard.controller.mode() != ExecutionMode::Wide
            {
                Err(WidePeerHydrationDeclineReason::NotReady)
            } else {
                self.sync.with_live_state(
                    |st| -> Result<std::result::Result<_, WidePeerHydrationDeclineReason>> {
                        let Some(candidate) = st
                            .parked_checkpoints_mut()
                            .lookup_wide_peer_candidate_with_cached(
                                dst_rank,
                                prompt_blocks,
                                prompt_tokens,
                                prompt_token_ids,
                                world_size,
                                geometry.page_tokens,
                                local_hit_tokens,
                                policy.min_gain_tokens,
                                &mut get_dst_cached,
                                allow_exact_resume,
                            )?
                        else {
                            return Ok(Err(WidePeerHydrationDeclineReason::NoCandidate));
                        };
                        let dst_cached_blocks = get_dst_cached();
                        let decision = plan_wide_peer_hydration_with_source(
                            &candidate.record.checkpoint,
                            candidate.record.snapshot_source,
                            dst_rank,
                            dst_snapshot_row,
                            world_size,
                            local_hit_tokens,
                            dst_cached_blocks,
                            dst_free_pages,
                            geometry,
                            policy,
                        )?;
                        let WidePeerHydrationDecision::Hydrate {
                            plan,
                            hit_blocks,
                            hit_tokens,
                            saved_tokens,
                            estimated_prefill_us,
                        } = decision
                        else {
                            let WidePeerHydrationDecision::Decline(rej) = decision else {
                                unreachable!()
                            };
                            return Ok(Err(WidePeerHydrationDeclineReason::from_rejection(rej)));
                        };
                        let cid = candidate.record.checkpoint.checkpoint_id;
                        if st.pin_parked_checkpoint(cid).is_none() {
                            return Ok(Err(WidePeerHydrationDeclineReason::NotReady));
                        }
                        self.sync_parked_atomics(st);
                        Ok(Ok((
                            cid,
                            candidate,
                            plan,
                            hit_blocks,
                            hit_tokens,
                            saved_tokens,
                            estimated_prefill_us,
                        )))
                    },
                )?
            }
        };
        match outcome {
            Ok((
                checkpoint_id,
                candidate,
                plan,
                hit_blocks,
                hit_tokens,
                saved_tokens,
                estimated_prefill_us,
            )) => {
                let pin = WidePeerHydrationPin {
                    dm: Arc::clone(self),
                    checkpoint_id,
                    owner_rank: candidate.record.checkpoint.owner_rank,
                    snapshot_row: candidate.snapshot_row,
                    released: false,
                };
                Ok(Some(PinnedWidePeerHydration {
                    pin,
                    candidate,
                    plan,
                    hit_blocks,
                    hit_tokens,
                    saved_tokens,
                    estimated_prefill_us,
                }))
            }
            Err(reason) => {
                self.record_wide_peer_hydration_decline(reason);
                Ok(None)
            }
        }
    }

    /// Lock-free check whether any rank currently has at least one parked
    /// checkpoint (snapshot or non-snapshot) registered in the world store.
    #[must_use]
    pub(crate) fn has_any_parked_checkpoints(&self) -> bool {
        self.parked_checkpoint_count.load(Ordering::Acquire) > 0
    }

    /// Read-only observability query: returns `(best_tokens, owner_rank)` for
    /// the longest parked prefix checkpoint held on any sibling rank
    /// (`owner_rank != self_rank`), or `None` if no sibling holds a match.
    /// Exits lock-free when no parked checkpoints are registered.
    #[must_use]
    pub(crate) fn longest_peer_prefix(
        &self,
        self_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        page_tokens: usize,
        allow_exact_resume: bool,
    ) -> Option<(usize, usize)> {
        if self.policy.world_size < 2
            || self_rank >= self.policy.world_size
            || page_tokens == 0
            || prompt_tokens == 0
            || !self.has_any_parked_checkpoints()
        {
            return None;
        }
        self.sync.with_live_state(|st| {
            st.parked_checkpoints.longest_peer_prefix(
                self_rank,
                prompt_blocks,
                prompt_tokens,
                prompt_token_ids,
                page_tokens,
                allow_exact_resume,
            )
        })
    }

    /// Record one typed Wide P2P prefix hydration decline (updating both the
    /// aggregate `declines` total and the per-reason counter).
    pub(crate) fn record_wide_peer_hydration_decline(
        &self,
        reason: WidePeerHydrationDeclineReason,
    ) {
        self.wide_hydration_stats
            .declines
            .fetch_add(1, Ordering::Relaxed);
        self.wide_hydration_stats.declines_by_reason[reason as usize]
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_wide_peer_hydration_commit(
        &self,
        receipt: &PointToPointTransferReceipt,
        hit_tokens: usize,
        saved_tokens: usize,
    ) {
        self.record_checkpoint_hydration(receipt.total_dma_bytes);
        self.wide_hydration_stats
            .hits
            .fetch_add(1, Ordering::Relaxed);
        self.wide_hydration_stats
            .hydrated_tokens
            .fetch_add(hit_tokens as u64, Ordering::Relaxed);
        self.wide_hydration_stats
            .recompute_avoided_tokens
            .fetch_add(saved_tokens as u64, Ordering::Relaxed);
        self.wide_hydration_stats
            .bytes_copied
            .fetch_add(receipt.total_dma_bytes, Ordering::Relaxed);
        self.wide_hydration_stats
            .pages_copied
            .fetch_add(receipt.allocated_pages.len() as u64, Ordering::Relaxed);
        self.wide_hydration_stats
            .cached_blocks_reused
            .fetch_add(receipt.pinned_blocks.len() as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_wide_peer_hydration_async_submitted(&self) {
        self.wide_hydration_stats
            .async_in_flight_submitted
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_wide_peer_hydration_rollback(&self) {
        self.wide_hydration_stats
            .rollbacks
            .fetch_add(1, Ordering::Relaxed);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn pinned_parked_checkpoint_count(&self) -> usize {
        self.sync
            .with_live_state(|st| st.pinned_parked_checkpoint_count())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn active_parked_pin_ref_count(&self) -> usize {
        self.sync
            .with_live_state(|st| st.active_parked_pin_ref_count())
    }

    #[must_use]
    pub(crate) fn wide_peer_hydration_stats(&self) -> WidePeerHydrationStatsSnapshot {
        let (active_pins, pinned_checkpoints) = self.sync.with_live_state(|st| {
            (
                st.active_parked_pin_ref_count(),
                st.pinned_parked_checkpoint_count(),
            )
        });
        let mut declines_by_reason = [0u64; WidePeerHydrationDeclineReason::COUNT];
        for (dst, src) in declines_by_reason
            .iter_mut()
            .zip(&self.wide_hydration_stats.declines_by_reason)
        {
            *dst = src.load(Ordering::Relaxed);
        }
        WidePeerHydrationStatsSnapshot {
            attempts: self.wide_hydration_stats.attempts.load(Ordering::Relaxed),
            hits: self.wide_hydration_stats.hits.load(Ordering::Relaxed),
            async_in_flight_submitted: self
                .wide_hydration_stats
                .async_in_flight_submitted
                .load(Ordering::Relaxed),
            declines: self.wide_hydration_stats.declines.load(Ordering::Relaxed),
            declines_by_reason,
            hydrated_tokens: self
                .wide_hydration_stats
                .hydrated_tokens
                .load(Ordering::Relaxed),
            recompute_avoided_tokens: self
                .wide_hydration_stats
                .recompute_avoided_tokens
                .load(Ordering::Relaxed),
            bytes_copied: self
                .wide_hydration_stats
                .bytes_copied
                .load(Ordering::Relaxed),
            pages_copied: self
                .wide_hydration_stats
                .pages_copied
                .load(Ordering::Relaxed),
            cached_blocks_reused: self
                .wide_hydration_stats
                .cached_blocks_reused
                .load(Ordering::Relaxed),
            evictions_deferred_by_pin: self
                .wide_hydration_stats
                .evictions_deferred_by_pin
                .load(Ordering::Relaxed),
            rollbacks: self.wide_hydration_stats.rollbacks.load(Ordering::Relaxed),
            active_pins,
            pinned_checkpoints,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn parked_checkpoint_count(&self) -> usize {
        self.sync.with_live_state(|st| st.parked_checkpoint_count())
    }

    /// Lock-free read of the current execution mode (`Narrow` vs `Wide`) for
    /// hot-path router decisions in `world_proxy/dp_ep.rs`.
    #[must_use]
    pub(crate) fn active_mode(&self) -> ExecutionMode {
        decode_mode(self.active_mode.load(Ordering::Acquire))
    }

    /// Install and cross-check the validated [`NarrowCatalogPartition`] across
    /// ranks at boot.
    pub(crate) fn install_narrow_catalog(&self, partition: NarrowCatalogPartition) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = &guard.narrow_catalog {
            ensure!(
                *existing == partition,
                "rank narrow catalog partition mismatch: existing {} vs {}",
                existing.summary(),
                partition.summary()
            );
            return Ok(());
        }
        guard.narrow_catalog = Some(partition);
        Ok(())
    }

    /// Register one rank's mapped device memory (`CUcontext`, KV planes,
    /// `state_pool`, optional `histogram_pool`). Once all `W` ranks register,
    /// validates cross-rank homogeneity and returns the frozen [`PeerMemoryTable`].
    pub(crate) fn register_peer_memory(
        &self,
        memory: PeerRankMemory,
    ) -> Result<Option<Arc<PeerMemoryTable>>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world = guard.peer_slots.len();
        ensure!(
            memory.rank < world,
            "peer memory rank {} outside world_size {world}",
            memory.rank
        );
        if let Some(existing) = &guard.peer_slots[memory.rank] {
            ensure!(
                *existing == memory,
                "rank {} re-registered conflicting peer memory geometry",
                memory.rank
            );
            return Ok(self.peer_table.get().cloned());
        }
        let rank = memory.rank;
        guard.peer_slots[rank] = Some(memory);
        if guard.peer_slots.iter().all(Option::is_some) {
            let ranks: Vec<PeerRankMemory> = guard
                .peer_slots
                .iter()
                .map(|slot| slot.clone().expect("checked all Some"))
                .collect();
            let table = Arc::new(PeerMemoryTable::new(ranks)?);
            let _ = self.peer_table.set(Arc::clone(&table));
            return Ok(Some(table));
        }
        Ok(None)
    }

    /// Return the frozen [`PeerMemoryTable`] once all `W` ranks have registered
    /// without acquiring `self.inner`.
    #[must_use]
    pub(crate) fn peer_memory_table(&self) -> Option<Arc<PeerMemoryTable>> {
        self.peer_table.get().cloned()
    }

    /// Configure the runtime `--ep-shadow` mode and package export selection policy
    /// on the world's shadow EPLB state at boot.
    pub(crate) fn set_shadow_runtime_config(
        &self,
        mode: EpShadowMode,
        ep_shadow: ember_core::EpShadowContract,
    ) {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.mode = mode;
        guard.selection = Some(ep_shadow.selection);
        guard.routing.probe_active =
            mode == EpShadowMode::Probe && ep_shadow.layer_experts != Some([0; 40]);
        let active = mode.allows_adaptive_refresh()
            && guard.controller.is_some()
            && self.shadow_eplb_table.get().is_some();
        self.shadow_adaptive_active.store(active, Ordering::Release);
    }

    /// Register one rank's discovered `--ep-shadow-experts` device memory
    /// bindings (`weights.layers[{L}].experts.*` + `shadow_local_expert_id`).
    /// Once all `W` ranks register, validates cross-rank homogeneity, publishes
    /// the frozen [`ShadowRankMemoryTable`], initializes [`ShadowEplbController`]
    /// seeded with the boot-time device shadow slots, and returns its snapshot.
    pub(crate) fn register_shadow_rank_memory(
        &self,
        reg: ShadowRankRegistration,
        parallelism: &ember_core::ParallelismContract,
    ) -> Result<Option<ShadowEplbHealthSnapshot>> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world = guard.registrations.len();
        ensure!(
            reg.rank < world,
            "shadow EPLB rank {} outside world_size {world}",
            reg.rank
        );
        if let Some(c) = parallelism.ep_shadow {
            super::shadow_eplb::validate_shadow_layers(
                &c,
                reg.model_layer_ids.iter().copied(),
                reg.total_experts,
            )?;
            ensure!(
                reg.bindings.len() == reg.model_layer_ids.len()
                    && reg.shadow_slots_per_rank == c.experts_per_rank,
                "shadow registration does not match signed layer geometry"
            );
            guard.selection = Some(c.selection);
        }
        if guard.static_only_reason.is_some() {
            return Ok(guard.snapshot());
        }
        if let Some(existing) = &guard.registrations[reg.rank] {
            ensure!(
                *existing == reg,
                "rank {} re-registered conflicting shadow EPLB geometry",
                reg.rank
            );
            return Ok(guard.snapshot());
        }
        let rank = reg.rank;
        guard.registrations[rank] = Some(reg);
        if !guard.registrations.iter().all(Option::is_some) {
            return Ok(None);
        }

        let regs: Vec<ShadowRankRegistration> = guard
            .registrations
            .iter()
            .map(|slot| slot.clone().expect("checked all Some"))
            .collect();
        let num_layers = regs[0].bindings.len();
        let local_experts = regs[0].local_experts;
        let total_experts = regs[0].total_experts;
        let planes_per_layer = regs[0].planes_per_layer;
        let bytes_per_expert_layer = regs[0].bytes_per_expert_layer;
        for r in &regs[1..] {
            ensure!(
                r.bindings.len() == num_layers
                    && r.local_experts == local_experts
                    && r.total_experts == total_experts
                    && r.model_layer_ids == regs[0].model_layer_ids,
                "rank {} shadow EPLB layer geometry disagrees with rank 0",
                r.rank
            );
        }

        let Some(mut cfg) =
            ShadowEplbConfig::from_parallelism(parallelism, num_layers, local_experts)?
        else {
            return Ok(None);
        };
        cfg.apply_online_adaptive_defaults();
        if bytes_per_expert_layer > 0 {
            cfg.expert_bytes = bytes_per_expert_layer;
        }
        if !regs[0].bindings.is_empty() {
            cfg.set_layer_expert_bytes(regs[0].layer_bytes_per_expert())?;
        }
        let mut all_bindings: Vec<ShadowLayerRankBinding> = Vec::with_capacity(num_layers * world);
        for r in &regs {
            all_bindings.extend(r.bindings.iter().cloned());
        }
        let table = Arc::new(ShadowRankMemoryTable::new(&cfg, all_bindings)?);
        let initial_slots = if regs.iter().all(|r| r.initial_slots.is_some()) {
            let mut per_layer: Vec<Vec<Vec<Option<u32>>>> = Vec::with_capacity(num_layers);
            for layer in 0..num_layers {
                let mut per_rank = Vec::with_capacity(world);
                for r in &regs {
                    per_rank
                        .push(r.initial_slots.as_ref().expect("checked all Some")[layer].clone());
                }
                per_layer.push(per_rank);
            }
            Some(per_layer)
        } else {
            None
        };
        let controller = ShadowEplbController::new(cfg, initial_slots.as_deref())?;
        let _ = self.shadow_eplb_table.set(table);
        guard.planes_per_layer = planes_per_layer;
        guard.bytes_per_expert_layer = bytes_per_expert_layer;
        guard.controller = Some(controller);
        let bank_count = num_layers.saturating_mul(world);
        guard.staged_windows = vec![vec![0u64; total_experts]; bank_count];
        guard.staged_dirty = vec![false; bank_count];
        guard.staged_num_layers = num_layers;
        guard.staged_total_experts = total_experts;
        if guard.fallback_oracle.is_none() && num_layers > 0 && local_experts > 0 {
            guard.fallback_oracle = Some(FallbackOracleTracker::new(
                num_layers,
                world,
                local_experts,
                parallelism.ep_shadow,
                parallelism.ep_expert_layout,
            ));
        }
        let active = guard.mode.allows_adaptive_refresh();
        self.shadow_adaptive_active.store(active, Ordering::Release);
        let snap = guard.snapshot().expect("controller just installed");
        guard.last_snapshot = Some(snap.clone());
        Ok(Some(snap))
    }

    /// Record that the loaded `--ep-shadow-experts` package stays on static
    /// export-time shadow slots (e.g., variable-stride CSF payloads), failing
    /// closed for online P2P swaps while surfacing the reason in boot logs and
    /// `/health`.
    pub(crate) fn register_shadow_static_only(
        &self,
        shadow_slots_per_rank: usize,
        reason: String,
    ) -> ShadowEplbHealthSnapshot {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world_size = guard.registrations.len();
        if guard.static_only_reason.is_none() {
            guard.static_only_reason = Some(reason.clone());
        }
        let snap = ShadowEplbHealthSnapshot {
            mode: guard.mode,
            selection: guard.selection,
            adaptive_ready: false,
            num_layers: 0,
            world_size,
            local_experts: 0,
            shadow_slots_per_rank,
            planes_per_layer: 0,
            bytes_per_expert_layer: 0,
            shadow_vram_bytes_per_rank: 0,
            populated_slots: 0,
            total_slots: 0,
            refresh_epoch: 0,
            total_swaps_applied: 0,
            total_swap_p2p_bytes: 0,
            static_only_reason: guard.static_only_reason.clone(),
            routing: guard.routing,
            elastic_active_k_layer_alloc: guard.elastic_active_k_layer_alloc.clone(),
        };
        guard.controller = None;
        self.shadow_adaptive_active.store(false, Ordering::Release);
        guard.last_snapshot = Some(snap.clone());
        snap
    }

    /// Record a `StaticOnly` shadow registration where per-layer `shadow_local_expert_id`
    /// tables WERE discovered (e.g., graph-derived on LCM packages or CSF layouts),
    /// enabling exact slot-occupancy reporting and `--ep-shadow=probe` oracle tracking
    /// even while online P2P weight swapping remains disabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_shadow_static_only_with_tables(
        &self,
        parallelism: &ember_core::ParallelismContract,
        num_layers: usize,
        local_experts: usize,
        planes_per_layer: usize,
        bytes_per_expert_layer: u64,
        shadow_vram_bytes_per_rank: u64,
        populated_slots_rank: usize,
        reason: String,
    ) -> ShadowEplbHealthSnapshot {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world_size = guard.registrations.len();
        let shadow_slots_per_rank = parallelism.ep_shadow.map_or(0, |c| c.experts_per_rank);
        if let Some(c) = parallelism.ep_shadow {
            guard.selection = Some(c.selection);
        }
        if guard.static_only_reason.is_none() {
            guard.static_only_reason = Some(reason);
        }
        let prev_populated = guard
            .last_snapshot
            .as_ref()
            .map_or(0, |s| s.populated_slots);
        let slots_per_rank = parallelism
            .ep_shadow
            .map_or(0, |s| s.total_slots_per_rank(num_layers));
        let total_slots = slots_per_rank.saturating_mul(world_size);
        let populated_slots = prev_populated
            .saturating_add(populated_slots_rank)
            .min(total_slots);
        if guard.fallback_oracle.is_none() && num_layers > 0 && local_experts > 0 {
            guard.fallback_oracle = Some(FallbackOracleTracker::new(
                num_layers,
                world_size,
                local_experts,
                parallelism.ep_shadow,
                parallelism.ep_expert_layout,
            ));
        }
        let snap = ShadowEplbHealthSnapshot {
            mode: guard.mode,
            selection: guard.selection,
            adaptive_ready: false,
            num_layers,
            world_size,
            local_experts,
            shadow_slots_per_rank,
            planes_per_layer,
            bytes_per_expert_layer,
            shadow_vram_bytes_per_rank,
            populated_slots,
            total_slots,
            refresh_epoch: 0,
            total_swaps_applied: 0,
            total_swap_p2p_bytes: 0,
            static_only_reason: guard.static_only_reason.clone(),
            routing: guard.routing,
            elastic_active_k_layer_alloc: guard.elastic_active_k_layer_alloc.clone(),
        };
        guard.planes_per_layer = planes_per_layer;
        guard.bytes_per_expert_layer = bytes_per_expert_layer;
        guard.controller = None;
        self.shadow_adaptive_active.store(false, Ordering::Release);
        guard.last_snapshot = Some(snap.clone());
        snap
    }

    /// Record that `--ep-shadow=off` zeroed every `shadow_local_expert_id` device
    /// table to `-1` at boot for zero-reexport causal A/B benchmarking.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_shadow_disabled_ab(
        &self,
        parallelism: &ember_core::ParallelismContract,
        num_layers: usize,
        local_experts: usize,
        planes_per_layer: usize,
        bytes_per_expert_layer: u64,
        shadow_vram_bytes_per_rank: u64,
    ) -> ShadowEplbHealthSnapshot {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world_size = guard.registrations.len();
        let shadow_slots_per_rank = parallelism.ep_shadow.map_or(0, |c| c.experts_per_rank);
        guard.mode = EpShadowMode::Off;
        if let Some(c) = parallelism.ep_shadow {
            guard.selection = Some(c.selection);
        }
        guard.planes_per_layer = planes_per_layer;
        guard.bytes_per_expert_layer = bytes_per_expert_layer;
        guard.static_only_reason = Some("disabled via --ep-shadow=off".into());
        let slots_per_rank = parallelism
            .ep_shadow
            .map_or(0, |s| s.total_slots_per_rank(num_layers));
        let total_slots = slots_per_rank.saturating_mul(world_size);
        let snap = ShadowEplbHealthSnapshot {
            mode: EpShadowMode::Off,
            selection: guard.selection,
            adaptive_ready: false,
            num_layers,
            world_size,
            local_experts,
            shadow_slots_per_rank,
            planes_per_layer,
            bytes_per_expert_layer,
            shadow_vram_bytes_per_rank,
            populated_slots: 0,
            total_slots,
            refresh_epoch: 0,
            total_swaps_applied: 0,
            total_swap_p2p_bytes: 0,
            static_only_reason: guard.static_only_reason.clone(),
            routing: ShadowRoutingSummary::default(),
            elastic_active_k_layer_alloc: Vec::new(),
        };
        guard.controller = None;
        self.shadow_adaptive_active.store(false, Ordering::Release);
        guard.last_snapshot = Some(snap.clone());
        snap
    }

    /// Record that one rank spliced `nodes_patched` shadow-routing probe nodes
    /// into one built CUDA graph (`--ep-shadow=probe`).
    pub(crate) fn record_shadow_probe_graph_patched(&self, nodes_patched: u64) {
        if nodes_patched == 0 {
            return;
        }
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.routing.probe_active = true;
        guard.routing.graphs_patched = guard.routing.graphs_patched.saturating_add(1);
        guard.routing.nodes_patched = guard.routing.nodes_patched.saturating_add(nodes_patched);
    }

    /// Fold one rank's quiescent [`ShadowProbeDrain`] delta into the fleet-wide
    /// routing summary, per-`(layer, rank)` [`ShadowEplbController`] histograms,
    /// and hindsight `oracle_topk_remote_deflected_bps`.
    pub(crate) fn record_shadow_probe_drain(
        &self,
        rank: usize,
        drain: &ShadowProbeDrain,
    ) -> Result<ShadowRoutingSummary> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.routing.probe_active = true;
        guard.routing.route_launches = guard
            .routing
            .route_launches
            .saturating_add(drain.route_launches);
        guard.routing.total_routed_tokens = guard
            .routing
            .total_routed_tokens
            .saturating_add(drain.total_routed_tokens);
        guard.routing.native_local_tokens = guard
            .routing
            .native_local_tokens
            .saturating_add(drain.native_local_tokens);
        guard.routing.remote_routed_tokens = guard
            .routing
            .remote_routed_tokens
            .saturating_add(drain.remote_routed_tokens);
        guard.routing.shadow_hit_tokens = guard
            .routing
            .shadow_hit_tokens
            .saturating_add(drain.shadow_hit_tokens);
        guard.routing.baseline_remote_sends = guard
            .routing
            .baseline_remote_sends
            .saturating_add(drain.baseline_remote_sends);
        guard.routing.actual_remote_sends = guard
            .routing
            .actual_remote_sends
            .saturating_add(drain.actual_remote_sends);
        guard.routing.eliminated_remote_sends = guard
            .routing
            .eliminated_remote_sends
            .saturating_add(drain.eliminated_remote_sends);

        if guard.controller.is_some() {
            let world = guard.registrations.len();
            let num_layers = guard.staged_num_layers;
            let total_experts = guard.staged_total_experts;
            for (layer, counts) in &drain.layer_hist_deltas {
                ensure!(
                    *layer < num_layers && rank < world,
                    "shadow probe delta ({layer}, {rank}) out of bounds ({num_layers} x {world})"
                );
                ensure!(
                    counts.len() == total_experts,
                    "shadow probe delta histogram len {} != total_experts {total_experts}",
                    counts.len()
                );
                let idx = layer * world + rank;
                let mut any_nonzero = false;
                for (dst, &c) in guard.staged_windows[idx].iter_mut().zip(counts.iter()) {
                    if c > 0 {
                        *dst = dst.saturating_add(c);
                        any_nonzero = true;
                    }
                }
                if any_nonzero {
                    guard.staged_dirty[idx] = true;
                }
            }
        }
        let ShadowEplbWorldInner {
            fallback_oracle,
            routing,
            elastic_active_k_layer_alloc,
            ..
        } = &mut *guard;
        if let Some(fb) = fallback_oracle {
            for (layer, counts) in &drain.layer_hist_deltas {
                fb.observe(*layer, rank, counts);
            }
            let report = fb.oracle_report();
            routing.oracle_topk_remote_deflected_bps = report.active_topk_bps;
            routing.oracle_curve = report.curve;
            elastic_active_k_layer_alloc.clone_from(&report.elastic_active_k_layer_alloc);
        }
        Ok(*routing)
    }

    /// Lock-free check for whether boot `self_test` is currently gating online
    /// shadow EWMA updates, oracle histograms, and P2P swaps.
    #[must_use]
    pub(crate) fn shadow_self_test_gated(&self) -> bool {
        self.shadow_self_test_active.load(Ordering::Acquire)
    }

    /// Mark one rank entering the boot `self_test` window so synthetic
    /// self-test traffic cannot pollute online shadow EPLB state.
    pub(crate) fn enter_shadow_self_test_window(&self) {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.self_test_active_ranks = guard.self_test_active_ranks.saturating_add(1);
        self.shadow_self_test_active.store(true, Ordering::Release);
    }

    /// Clear any synthetic self-test observations for `rank` when leaving the
    /// boot `self_test` window, releasing the world gate once all ranks exit.
    /// Preserves boot-discovered `probe_active`, `graphs_patched`, and
    /// `nodes_patched` counts as well as live resident shadow tables.
    pub(crate) fn exit_shadow_self_test_window(&self, rank: usize) {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world = guard.registrations.len();
        if rank < world {
            for layer in 0..guard.staged_num_layers {
                let idx = layer * world + rank;
                if let Some(buf) = guard.staged_windows.get_mut(idx) {
                    buf.fill(0);
                }
                if let Some(dirty) = guard.staged_dirty.get_mut(idx) {
                    *dirty = false;
                }
            }
            if let Some(fb) = guard.fallback_oracle.as_mut() {
                fb.reset_rank(rank);
            }
            if let Some(ctrl) = guard.controller.as_mut() {
                ctrl.reset_rank_observations(rank);
            }
        }
        guard.routing.route_launches = 0;
        guard.routing.total_routed_tokens = 0;
        guard.routing.native_local_tokens = 0;
        guard.routing.remote_routed_tokens = 0;
        guard.routing.shadow_hit_tokens = 0;
        guard.routing.baseline_remote_sends = 0;
        guard.routing.actual_remote_sends = 0;
        guard.routing.eliminated_remote_sends = 0;
        guard.routing.oracle_topk_remote_deflected_bps = 0;
        guard.routing.oracle_curve = ShadowOracleCurve::default();
        guard.elastic_active_k_layer_alloc.clear();
        guard.last_snapshot = guard.snapshot();
        guard.self_test_active_ranks = guard.self_test_active_ranks.saturating_sub(1);
        let all_exited = guard.self_test_active_ranks == 0;
        drop(guard);
        if all_exited {
            self.shadow_refresh.reset_duty_after_self_test();
            self.shadow_self_test_active.store(false, Ordering::Release);
        }
    }

    /// Lock-free check for whether online adaptive shadow-expert P2P refresh is
    /// armed across all `W` ranks.
    #[must_use]
    pub(crate) fn shadow_eplb_adaptive_ready(&self) -> bool {
        self.shadow_adaptive_active.load(Ordering::Acquire)
    }

    /// Return the frozen cross-rank [`ShadowRankMemoryTable`] once all `W` ranks
    /// completed boot registration.
    #[must_use]
    pub(crate) fn shadow_eplb_memory_table(&self) -> Option<Arc<ShadowRankMemoryTable>> {
        self.shadow_eplb_table.get().cloned()
    }

    /// Snapshot `(mode, refresh_epoch, adaptive_allowed)` for Barrier-0 policy.
    pub(crate) fn shadow_refresh_policy_state(&self) -> (EpShadowMode, u64, bool) {
        let guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let refresh_epoch = guard
            .controller
            .as_ref()
            .map_or(0, ShadowEplbController::refresh_epoch);
        let adaptive_allowed = guard.mode.allows_adaptive_refresh()
            && guard.controller.is_some()
            && self.shadow_eplb_table.get().is_some();
        (guard.mode, refresh_epoch, adaptive_allowed)
    }

    /// Flush synchronized per-`(layer, rank)` staging histograms into
    /// [`ShadowEplbController`] and plan an atomic multi-rank P2P refresh.
    pub(crate) fn flush_and_plan_shadow_refresh(&self) -> Result<ShadowRefreshPlanDecision> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.mode.allows_adaptive_refresh() || guard.controller.is_none() {
            return Ok(ShadowRefreshPlanDecision::WarmingOrIdle);
        }
        let world = guard.registrations.len();
        let num_layers = guard.staged_num_layers;
        let ShadowEplbWorldInner {
            controller,
            staged_windows,
            staged_dirty,
            ..
        } = &mut *guard;
        let Some(ctrl) = controller.as_mut() else {
            return Ok(ShadowRefreshPlanDecision::WarmingOrIdle);
        };
        let mut flushed_any = false;
        for layer in 0..num_layers {
            for rank in 0..world {
                let idx = layer * world + rank;
                if !staged_dirty[idx] {
                    continue;
                }
                let _ = ctrl.observe_routing_window(layer, rank, &staged_windows[idx])?;
                staged_windows[idx].fill(0);
                staged_dirty[idx] = false;
                flushed_any = true;
            }
        }
        if !flushed_any || !ctrl.has_warm_banks() {
            return Ok(ShadowRefreshPlanDecision::WarmingOrIdle);
        }
        let plan = ctrl.plan_refresh()?;
        if plan.is_empty() {
            return Ok(ShadowRefreshPlanDecision::ConvergedEmpty);
        }
        let quiesce_patches = ctrl.quiesce_patches_for_plan(&plan)?;
        let pre_phase3_tables = ctrl.pre_phase3_tables_for_plan(&plan, &quiesce_patches)?;
        Ok(ShadowRefreshPlanDecision::Proposed {
            plan,
            quiesce_patches,
            pre_phase3_tables,
        })
    }

    /// Update controller residency after Phase-0b quiesce tables are live on all `W` ranks.
    pub(crate) fn apply_shadow_quiesced_patches(
        &self,
        patches: &[ShadowQuiescePatch],
    ) -> Result<()> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ctrl) = guard.controller.as_mut() else {
            return Ok(());
        };
        ctrl.apply_quiesced_patches(patches)?;
        guard.last_snapshot = guard.snapshot();
        Ok(())
    }

    /// Commit a validated [`ShadowRefreshPlan`] after all `W` ranks finished Phase 3.
    pub(crate) fn commit_shadow_refresh_plan(
        &self,
        plan: &ShadowRefreshPlan,
    ) -> Result<ShadowRefreshReceipt> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ctrl) = guard.controller.as_mut() else {
            anyhow::bail!("shadow EPLB controller absent during commit");
        };
        let receipt = ctrl.commit_refresh_plan(plan)?;
        guard.last_snapshot = guard.snapshot();
        drop(guard);
        if receipt.total_transfer_bytes > 0 {
            self.record_p2p_bytes(receipt.total_transfer_bytes);
        }
        Ok(receipt)
    }

    /// Run one lockstep multi-rank online adaptive shadow-expert refresh step on `rank`.
    pub(crate) fn run_lockstep_shadow_refresh_step(
        &self,
        rank: usize,
        drain: Option<ShadowProbeDrain>,
        self_test_active: bool,
        device: &dyn ShadowRankDeviceOps,
        aborted: &dyn Fn() -> bool,
    ) -> Result<ShadowRefreshStepOutcome> {
        self.shadow_refresh
            .run_lockstep_step(self, rank, drain, self_test_active, device, aborted)
    }

    /// Current shadow EPLB telemetry snapshot, if this package declared
    /// `ep_shadow`.
    #[must_use]
    pub(crate) fn shadow_eplb_snapshot(&self) -> Option<ShadowEplbHealthSnapshot> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot()
    }

    /// Record one `(layer, rank)` routing histogram window into the live
    /// [`ShadowEplbController`] when online adaptive shadow EPLB is active.
    pub(crate) fn record_shadow_routing_window(
        &self,
        layer: usize,
        rank: usize,
        counts: &[u64],
    ) -> Result<Option<ShadowWindowMetrics>> {
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ctrl) = guard.controller.as_mut() else {
            return Ok(None);
        };
        ctrl.observe_routing_window(layer, rank, counts).map(Some)
    }

    /// Plan and execute a quiesced online shadow-expert P2P refresh over the
    /// frozen [`ShadowRankMemoryTable`] using [`CudaShadowP2pBackend`].
    /// Returns `Ok(None)` when adaptive shadow EPLB is inactive or no swap
    /// meets the hysteresis threshold.
    pub(crate) fn run_quiesced_shadow_eplb_refresh(
        &self,
        ranks: Vec<&ember_cuda::Cuda>,
    ) -> Result<Option<ShadowRefreshReceipt>> {
        let Some(table) = self.shadow_eplb_table.get() else {
            return Ok(None);
        };
        let mut guard = self
            .shadow_eplb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ctrl) = guard.controller.as_mut() else {
            return Ok(None);
        };
        let plan = ctrl.plan_refresh()?;
        if plan.is_empty() {
            return Ok(None);
        }
        let mut backend = CudaShadowP2pBackend::new(table, ranks)?;
        let receipt = ctrl.apply_refresh_plan(&plan, &mut backend)?;
        let snap = guard.snapshot();
        guard.last_snapshot = snap;
        drop(guard);
        if receipt.total_transfer_bytes > 0 {
            self.record_p2p_bytes(receipt.total_transfer_bytes);
        }
        Ok(Some(receipt))
    }

    /// Lock-free, zero-refcount-bump transfer geometry for `page_tokens`.
    #[must_use]
    pub(crate) fn transfer_geometry(&self, page_tokens: usize) -> TransferGeometry {
        self.peer_table.get().map_or_else(
            || TransferGeometry {
                page_tokens,
                ..TransferGeometry::dsv41_gen4_measured()
            },
            |t| t.transfer_geometry(page_tokens),
        )
    }

    /// Step the hysteresis mode controller at a wave boundary and keep the
    /// lock-free [`Self::active_mode`] mirror synchronized.
    pub(crate) fn observe_wave(&self, obs: DualModeObservation) -> ModeAction {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let action = guard.controller.observe(obs);
        self.sync_controller_atomics(&guard.controller);
        action
    }

    /// Record completed P2P mirror bytes for `/health` observability.
    pub(crate) fn record_p2p_bytes(&self, bytes: u64) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.p2p_bytes_transferred = guard.p2p_bytes_transferred.saturating_add(bytes);
    }

    /// Record a completed burst-and-return checkpoint hydration.
    pub(crate) fn record_checkpoint_hydration(&self, bytes: u64) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.checkpoint_hydrations = guard.checkpoint_hydrations.saturating_add(1);
        guard.p2p_bytes_transferred = guard.p2p_bytes_transferred.saturating_add(bytes);
    }

    /// Snapshot live dual-mode policy, counters, catalog, and readiness for `/health`.
    #[must_use]
    pub(crate) fn health_snapshot(&self) -> DualModeHealthSnapshot {
        let wide_peer_hydration = self.wide_peer_hydration_stats();
        let shadow_eplb = self.shadow_eplb_snapshot();
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        DualModeHealthSnapshot {
            active_mode: guard.controller.mode(),
            mirror_in_flight: guard.controller.mirror_in_flight(),
            policy: guard.controller.policy(),
            stats: guard.controller.stats(),
            last_observation: guard.controller.last_observation(),
            peer_memory_ready: self.peer_table.get().is_some(),
            p2p_bytes_transferred: guard.p2p_bytes_transferred,
            checkpoint_hydrations: guard.checkpoint_hydrations,
            wide_peer_hydration,
            narrow_catalog: guard.narrow_catalog.clone(),
            shadow_eplb,
            cp_sharded_kv: self.cp_sharded_kv.health_snapshot(),
        }
    }

    /// Claim fleet-wide Narrow cold shared-head pioneer ownership for `key` on
    /// `rank`. Returns `true` when `key` is already published cross-rank or
    /// `rank` newly acquires the single fleet pioneer claim; returns `false`
    /// when another lane already holds the claim.
    pub(crate) fn try_claim_narrow_pioneer(&self, rank: usize, key: NarrowHeadKey) -> bool {
        let mut guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.published.get(&key).is_some_and(|v| !v.is_empty()) {
            return true;
        }
        if guard.active.contains_key(&key) {
            return false;
        }
        guard.active.insert(key, rank);
        self.set_narrow_pioneer_owner_bit(rank, true);
        true
    }

    #[inline]
    fn narrow_pioneer_owner_bit(rank: usize) -> Option<u64> {
        (rank < u64::BITS as usize).then(|| 1u64 << rank)
    }

    /// Lock-free check: true iff `rank` owns at least one active Narrow cold
    /// shared-head pioneer claim, or the rank is outside the atomic mask and
    /// must take the locked path.
    #[inline]
    pub(crate) fn has_rank_narrow_pioneer_claims(&self, rank: usize) -> bool {
        let Some(bit) = Self::narrow_pioneer_owner_bit(rank) else {
            return true;
        };
        self.narrow_pioneer_owners.load(Ordering::Acquire) & bit != 0
    }

    /// Publish `rank`'s owner bit after a mutation made under the
    /// `narrow_pioneers` mutex.
    #[inline]
    fn set_narrow_pioneer_owner_bit(&self, rank: usize, owned: bool) {
        let Some(bit) = Self::narrow_pioneer_owner_bit(rank) else {
            return;
        };
        if owned {
            self.narrow_pioneer_owners.fetch_or(bit, Ordering::AcqRel);
        } else {
            self.narrow_pioneer_owners.fetch_and(!bit, Ordering::AcqRel);
        }
    }

    /// Whether a peer rank (not `rank`) currently holds the Narrow fleet-wide
    /// cold shared-head pioneer claim for `key` and `key` is not yet published.
    pub(crate) fn has_other_narrow_pioneer(&self, rank: usize, key: NarrowHeadKey) -> bool {
        let guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.published.get(&key).is_some_and(|v| !v.is_empty()) {
            return false;
        }
        guard.active.get(&key).is_some_and(|&owner| owner != rank)
    }

    /// Reconcile `rank`'s live Narrow cold shared-head pioneer claims against
    /// the exact set of active pioneers currently resident in `rank`'s `lives`.
    ///
    /// Rank-local caller invariant: calls for a given `rank` are serialized on
    /// that rank's serving thread (all production call sites in
    /// `dp_ep_wave.rs`, `dual_mode_step.rs` and `deferred_joins.rs` pass
    /// `self.rank` from the rank thread). The lock-free owner-bit read below is
    /// therefore ordered after any earlier claim mutation for that rank; a
    /// second concurrent caller for the same rank could miss a claim whose
    /// insert has not yet set the bit and would need the locked path.
    pub(crate) fn sync_rank_narrow_pioneers(
        &self,
        rank: usize,
        owned_keys: impl IntoIterator<Item = NarrowHeadKey>,
    ) {
        let mut owned_iter = owned_keys.into_iter();
        let first = owned_iter.next();
        // Steady Wide decode carries no live Narrow pioneers and this rank owns
        // no active claim: skip the global mutex and heap allocation entirely.
        if first.is_none() && !self.has_rank_narrow_pioneer_claims(rank) {
            #[cfg(test)]
            self.narrow_pioneer_fast_path_skips
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        let mut owned: Vec<NarrowHeadKey> = Vec::new();
        if let Some(first) = first {
            owned.push(first);
            owned.extend(owned_iter);
        }
        let mut guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .active
            .retain(|key, owner| *owner != rank || owned.contains(key));
        for key in owned {
            guard.active.entry(key).or_insert(rank);
        }
        self.set_narrow_pioneer_owner_bit(rank, guard.active.values().any(|&owner| owner == rank));
    }

    /// Release every active Narrow cold pioneer claim held by `rank` (called on
    /// epoch cleanup/abort).
    pub(crate) fn clear_rank_narrow_pioneers(&self, rank: usize) {
        let mut guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active.retain(|_, owner| *owner != rank);
        self.set_narrow_pioneer_owner_bit(rank, false);
    }

    /// Record that `rank` has synced a physical resident shared-head checkpoint
    /// at `slot` into `DualModeWorldState` parked checkpoints, releasing any
    /// active pioneer claim held by `rank` for `key`.
    pub(crate) fn note_narrow_published_head(&self, rank: usize, slot: i64, key: NarrowHeadKey) {
        let mut guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let holders = guard.published.entry(key).or_default();
        if !holders.contains(&(rank, slot)) {
            holders.push((rank, slot));
        }
        self.has_narrow_published_heads
            .store(true, Ordering::Release);
        if guard.active.get(&key).copied() == Some(rank) {
            guard.active.remove(&key);
            self.set_narrow_pioneer_owner_bit(
                rank,
                guard.active.values().any(|&owner| owner == rank),
            );
        }
    }

    /// Drop any published Narrow shared-head entry belonging to `rank` whose
    /// physical snapshot row is no longer resident and non-poisoned.
    pub(crate) fn prune_narrow_published_heads(
        &self,
        rank: usize,
        mut still_resident: impl FnMut(i64) -> bool,
    ) {
        if !self.has_narrow_published_heads.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.published.is_empty() {
            self.has_narrow_published_heads
                .store(false, Ordering::Release);
            return;
        }
        guard.published.retain(|_, holders| {
            holders.retain(|&(r, slot)| r != rank || still_resident(slot));
            !holders.is_empty()
        });
        self.has_narrow_published_heads
            .store(!guard.published.is_empty(), Ordering::Release);
    }

    /// Whether any rank currently advertises a synced physical shared-head
    /// checkpoint for `key` eligible for cross-rank Narrow P2P hydration.
    pub(crate) fn has_narrow_published_head(&self, key: NarrowHeadKey) -> bool {
        if !self.has_narrow_published_heads.load(Ordering::Acquire) {
            return false;
        }
        let guard = self
            .narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.published.get(&key).is_some_and(|v| !v.is_empty())
    }

    /// Remember that unenrolled Narrow join `lane_id` was staged above
    /// `admission_prefill_chunk` (boot-chunk pioneer cap) so follower mirror
    /// chunk-0 Engram prearming matches the owner's first window.
    pub(crate) fn mark_narrow_join_boot_chunk(&self, lane_id: u64) {
        self.narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .boot_chunk_lanes
            .insert(lane_id);
    }

    /// Whether unenrolled Narrow join `lane_id` kept the boot prefill chunk cap.
    pub(crate) fn narrow_join_uses_boot_chunk(&self, lane_id: u64) -> bool {
        self.narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .boot_chunk_lanes
            .contains(&lane_id)
    }

    /// Forget `lane_id`'s Narrow boot-chunk hint once the lane retires or clears.
    pub(crate) fn clear_narrow_join_boot_chunk(&self, lane_id: u64) {
        self.narrow_pioneers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .boot_chunk_lanes
            .remove(&lane_id);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Barrier};

    use ember_core::{EpCodec, EpExpertLayout, ExecutionGraphRow, PagePool, ParallelismContract};

    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{
        abort_phase1_mirror, begin_phase1_mirror, commit_phase2_mirror,
        execute_checkpoint_hydration, PeerMirrorResources, PeerRankMemory, PeerRowPool,
    };
    use crate::dual_mode::{
        plan_checkpoint_hydration, plan_narrow_to_wide, plan_wide_to_narrow, DualModeObservation,
        ExecutionMode, ModeAction, NarrowCatalogPartition, NarrowLaneSnapshot, ParkedCheckpoint,
        TransitionReason, WideLaneSnapshot,
    };
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;
    use crate::session_cache::BlockDigest;

    use super::*;

    fn digest(seed: u8) -> BlockDigest {
        let mut out = [0u8; 16];
        out[0] = seed;
        out[15] = seed.wrapping_mul(29).wrapping_add(11);
        out
    }

    fn pattern(tag: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| tag.wrapping_mul(37).wrapping_add((i & 0xff) as u8))
            .collect()
    }

    fn exec_row(name: &str, batch: u64, tokens: u64) -> ExecutionGraphRow {
        ExecutionGraphRow {
            name: name.into(),
            kind: "speculative".into(),
            sampling_mode: "general".into(),
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: tokens,
            prefill_capacity: 0,
            draft_tokens: Some(7),
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    /// End-to-end 4-thread simulation of a dual-mode `RankWorld`:
    /// 1. Boot: install `dp_ep_narrow_lanes=24`, register 4-rank `PeerRankMemory`,
    ///    validate `NarrowCatalogPartition`, verify `/health` JSON;
    /// 2. Narrow C4: owner-routed `Live` + 3× `MirrorLane`s advancing in lockstep;
    /// 3. Burst to C25 -> immediate `Narrow -> Wide` (`0 B`, `0 ms`, balanced owners,
    ///    shared prefix retained on all 4 ranks);
    /// 4. Drop to C8 -> 3-round dwell -> `BeginNarrowMirror` -> mid-mirror burst ->
    ///    `AbortNarrowMirror` (zero page leak in per-rank `PagePool`s!);
    /// 5. Drop to C4 (all 4 ranks colliding on `owner_slot == 0`) -> Phase 1 ->
    ///    Phase 2a + 4-thread `Barrier` -> Phase 2b P2P -> bit-exact VRAM check on all 4 GPUs;
    /// 6. Burst-and-return checkpoint parked on Rank 3 -> unified lookup -> P2P
    ///    hydration onto Ranks 0..3 -> bit-exact KV + snapshot verification.
    #[test]
    fn four_rank_threaded_dual_mode_lifecycle_with_mock_vram_and_page_pools() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let contract = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_dp_ep_narrow_lanes(24)
        .unwrap();
        world.install_parallelism(contract).unwrap();
        world.init_dp_ep_router(64, 512);

        let dual = world
            .dual_mode()
            .expect("dual-mode state initialized for dp_ep_narrow_lanes=24");
        assert_eq!(dual.active_mode(), ExecutionMode::Narrow);

        let catalog_rows = vec![
            exec_row("packed-proposal64x8-drafts7", 64, 64),
            exec_row("packed-verify64x8-drafts7-tokens256", 64, 256),
            exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
            exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
            exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
            exec_row("narrow-packed-verify24x8-drafts7-tokens96", 24, 96),
            exec_row("narrow-terminal_prefill2048", 1, 2048),
        ];
        let partition = NarrowCatalogPartition::from_execution_graphs(&catalog_rows, &contract)
            .expect("valid narrow catalog");

        let boot_barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|scope| {
            for r in 0..4usize {
                let dual = Arc::clone(&world);
                let part = partition.clone();
                let bar = Arc::clone(&boot_barrier);
                scope.spawn(move || {
                    let dm = dual.dual_mode().unwrap();
                    dm.install_narrow_catalog(part).unwrap();
                    let rank_base = ((r as u64) + 1) << 36;
                    let kv_planes = [1024u64, 256, 1024, 256, 1024, 256, 1024, 256]
                        .into_iter()
                        .enumerate()
                        .map(|(p, w)| KvPlane {
                            va: rank_base + ((p as u64) + 1) * 0x0100_0000,
                            page_bytes: w,
                            pages: 512,
                            ..Default::default()
                        })
                        .collect();
                    let mem = PeerRankMemory {
                        rank: r,
                        context: 0xE000 + r as u64,
                        kv_planes,
                        state_pool: PeerRowPool {
                            base_va: rank_base + 0x2000_0000,
                            row_stride: 4096,
                            rows: 33,
                        },
                        state_block_rows: 1,
                        histogram_pool: Some(PeerRowPool {
                            base_va: rank_base + 0x3000_0000,
                            row_stride: 1024,
                            rows: 32,
                        }),
                    };
                    let _ = dm.register_peer_memory(mem).unwrap();
                    bar.wait();
                    assert!(dm.peer_memory_table().is_some());
                });
            }
        });

        let memory = dual.peer_memory_table().expect("peer table frozen");
        let health0 = dual.health_snapshot().to_json();
        assert_eq!(health0["active_mode"], "narrow");
        assert_eq!(health0["peer_memory_ready"], true);
        assert_eq!(health0["narrow_catalog"]["narrow_max_batch"], 24);
        assert!(health0["last_observation"].is_null());
        assert!(health0["transitions"]["last_widen_reason"].is_null());
        assert_eq!(health0["transitions"]["widen_by_reason"]["lane_count"], 0);

        // Step 2: Steady C4 Narrow with owner-routed MirrorLanes advancing in lockstep.
        let shared_prompt: Arc<[u32]> = Arc::from([101u32, 202, 303, 404]);
        let mut mirror = MirrorLane {
            lane_id: 10,
            owner_rank: 0,
            narrow_slot: 0,
            generation: 1,
            consumed_tokens: 128,
            pending_token: Some(77),
            penalties_active: false,
            prompt_tokens: Arc::clone(&shared_prompt),
            block_digests: vec![digest(1)],
            page_ids: vec![5],
        };
        mirror
            .apply_step_outcome(&NarrowStepOutcome {
                lane_id: 10,
                accepted_tokens: 4,
                new_pending_token: Some(88),
                finished: false,
                newly_completed_blocks: Vec::new(),
                spec_offered: 0,
                spec_accepted: 0,
            })
            .unwrap();
        assert_eq!(mirror.consumed_tokens, 132);
        assert_eq!(mirror.pending_token, Some(88));

        // Step 3: Burst to C25 -> immediate zero-copy Narrow -> Wide.
        let widen_action = dual.observe_wave(DualModeObservation {
            active_lanes: 25,
            active_fleet_pages: 4_000,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        });
        assert_eq!(
            widen_action,
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
        assert_eq!(dual.active_mode(), ExecutionMode::Wide);
        let narrow_snaps: Vec<NarrowLaneSnapshot> = (0..4)
            .map(|r| NarrowLaneSnapshot {
                lane_id: 100 + r as u64,
                narrow_slot: r,
                home_rank_hint: Some(r),
                whole_blocks: 2,
                consumed_tokens: 2 * 128 + 19,
            })
            .collect();
        let widen_plan = plan_narrow_to_wide(&narrow_snaps, 4, 64).unwrap();
        assert_eq!(widen_plan.p2p_bytes, 0);
        assert_eq!(widen_plan.pause_us, 0);
        assert_eq!(widen_plan.per_rank_lanes, vec![1, 1, 1, 1]);

        // Set up 4 independent PagePools + MockVramPeerBackend for real byte-level P2P verification.
        let backend = Arc::new(MockVramPeerBackend::from_memory(&memory));
        let pools: Vec<PagePool> = (0..4).map(|_| PagePool::new(512)).collect();
        let geom = memory.transfer_geometry(128);

        // Seed 2 shared prefix blocks resident on all 4 ranks (retained from Narrow mode).
        let shared = [digest(1), digest(2)];
        let mut cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
        let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        let mut retained_leases: Vec<ember_core::PageLease> = Vec::new();
        for r in 0..4usize {
            for (b_idx, &blk) in shared.iter().enumerate() {
                let lease = pools[r].lease(1).unwrap();
                let pid = lease.pages()[0] as u32;
                retained_leases.push(lease);
                cached_pages[r].insert(blk, pid);
                cached_sets[r].insert(blk);
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                    backend.write_bytes(ctx, va, &pattern(10 + b_idx as u8 + plane as u8, len));
                }
            }
        }

        // Build 4 colliding live Wide lanes (all on owner_slot == 0!).
        let mut wide_lanes = Vec::new();
        for r in 0..4usize {
            let uniq = pools[r].lease(3).unwrap();
            let uniq_ids: Vec<u32> = uniq.pages().iter().map(|&p| p as u32).collect();
            retained_leases.push(uniq);
            let mut page_ids = vec![cached_pages[r][&shared[0]], cached_pages[r][&shared[1]]];
            page_ids.extend_from_slice(&uniq_ids);
            for (idx, &pid) in uniq_ids.iter().enumerate() {
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                    backend.write_bytes(
                        ctx,
                        va,
                        &pattern(60 + (r as u8) * 11 + (idx as u8) + (plane as u8), len),
                    );
                }
            }
            let (s_va, s_ctx, s_len) = memory.live_state_row_va(r, 0).unwrap();
            backend.write_bytes(s_ctx, s_va, &pattern(180 + r as u8, s_len));
            wide_lanes.push(WideLaneSnapshot {
                lane_id: 200 + r as u64,
                owner_rank: r,
                owner_slot: 0,
                consumed_tokens: 4 * 128 + 23,
                pending_token: Some(5000 + r as u32),
                penalties_active: false,
                block_digests: vec![
                    shared[0],
                    shared[1],
                    digest(40 + r as u8),
                    digest(50 + r as u8),
                ],
                page_ids,
            });
        }

        let free_before: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
        let w2n_plan =
            plan_wide_to_narrow(&wide_lanes, 4, &cached_sets, &free_before, 32, geom).unwrap();

        // Step 4: Dwell 3 rounds -> BeginNarrowMirror -> mid-mirror burst -> AbortNarrowMirror!
        for _ in 0..2 {
            assert_eq!(
                dual.observe_wave(DualModeObservation {
                    active_lanes: 4,
                    active_fleet_pages: 20,
                    pages_per_rank: 512,
                    min_peer_free_pages: 450,
                    pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
                }),
                ModeAction::Stay(ExecutionMode::Wide)
            );
        }
        assert_eq!(
            dual.observe_wave(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 20,
                pages_per_rank: 512,
                min_peer_free_pages: 450,
                pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
            }),
            ModeAction::BeginNarrowMirror {
                target_lanes: 4,
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );

        struct PoolResources<'a> {
            pools: &'a [PagePool],
            cached: &'a [BTreeMap<BlockDigest, u32>],
            leases_by_page: BTreeMap<(usize, u32), ember_core::PageLease>,
        }
        impl PeerMirrorResources for PoolResources<'_> {
            fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
                Ok(self.cached[rank][&digest])
            }
            fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {}
            fn alloc_page(&mut self, rank: usize) -> Result<u32> {
                let lease = self.pools[rank].lease(1)?;
                let pid = lease.pages()[0] as u32;
                self.leases_by_page.insert((rank, pid), lease);
                Ok(pid)
            }
            fn free_page(&mut self, rank: usize, phys: u32) {
                let _ = self.leases_by_page.remove(&(rank, phys));
            }
        }

        let mut pool_res = PoolResources {
            pools: &pools,
            cached: &cached_pages,
            leases_by_page: BTreeMap::new(),
        };
        let handle_abort = begin_phase1_mirror(
            &w2n_plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            backend.as_ref(),
            &mut pool_res,
        )
        .unwrap();
        assert_eq!(
            dual.observe_wave(DualModeObservation {
                active_lanes: 28,
                active_fleet_pages: 100,
                pages_per_rank: 512,
                min_peer_free_pages: 400,
                pending_mirror_pages: 8,
            }),
            ModeAction::AbortNarrowMirror {
                reason: TransitionReason::BurstResumedDuringMirror,
            }
        );
        let abort_summary =
            abort_phase1_mirror(handle_abort, &[1, 2, 3, 4], backend.as_ref(), &mut pool_res)
                .unwrap();
        assert_eq!(abort_summary.freed_pages, w2n_plan.phase1_page_copies.len());
        let free_after_abort: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
        assert_eq!(
            free_after_abort, free_before,
            "mid-mirror abort must return 100% of peer pages to PagePool"
        );

        // Step 5: Dwell again -> BeginNarrowMirror -> CommitNarrow with bit-exact 4-GPU VRAM!
        for _ in 0..2 {
            let _ = dual.observe_wave(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 20,
                pages_per_rank: 512,
                min_peer_free_pages: 450,
                pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
            });
        }
        assert!(matches!(
            dual.observe_wave(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 20,
                pages_per_rank: 512,
                min_peer_free_pages: 450,
                pending_mirror_pages: w2n_plan.phase1_page_copies.len(),
            }),
            ModeAction::BeginNarrowMirror { .. }
        ));
        let handle_commit = begin_phase1_mirror(
            &w2n_plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            backend.as_ref(),
            &mut pool_res,
        )
        .unwrap();
        assert_eq!(
            dual.observe_wave(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 20,
                pages_per_rank: 512,
                min_peer_free_pages: 450,
                pending_mirror_pages: 0,
            }),
            ModeAction::CommitNarrow {
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );
        assert_eq!(dual.active_mode(), ExecutionMode::Narrow);
        let committed = commit_phase2_mirror(
            handle_commit,
            &w2n_plan,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            backend.as_ref(),
            &mut pool_res,
            || Ok(()),
        )
        .unwrap();
        dual.record_p2p_bytes(committed.phase1_bytes + committed.phase2b_bytes);

        // Verify all 4 GPUs now hold bit-exact live continuation rows (`state_pool[1 + slot]`).
        for cursor in &committed.cursors {
            let lane = wide_lanes
                .iter()
                .find(|l| l.lane_id == cursor.lane_id)
                .unwrap();
            let (o_s_va, o_s_ctx, s_len) = memory
                .live_state_row_va(lane.owner_rank, cursor.narrow_slot)
                .unwrap();
            let owner_state = backend.read_bytes(o_s_ctx, o_s_va, s_len);
            for r in 0..4usize {
                let (r_s_va, r_s_ctx, _) = memory.live_state_row_va(r, cursor.narrow_slot).unwrap();
                assert_eq!(backend.read_bytes(r_s_ctx, r_s_va, s_len), owner_state);
            }
        }

        // Step 6: Burst-and-return checkpoint parked on Rank 3 hydrates onto Ranks 0, 1, 2.
        let parked_pages = wide_lanes[3].page_ids[..4].to_vec();
        let (snap_va, snap_ctx, snap_len) = memory.state_row_va(3, 20).unwrap();
        backend.write_bytes(snap_ctx, snap_va, &pattern(0x5A, snap_len));
        let cp = ParkedCheckpoint {
            checkpoint_id: 901,
            owner_rank: 3,
            parked_tokens: 4 * 128,
            block_digests: wide_lanes[3].block_digests.clone(),
            tail_tokens: Vec::new(),
            page_ids: parked_pages,
            has_snapshot_row: true,
        };
        let mut returning_prompt = cp.block_digests.clone();
        returning_prompt.push(digest(250));
        let free_now: Vec<usize> = (0..4).map(|r| pools[r].free_pages()).collect();
        let hyd_plan = plan_checkpoint_hydration(
            &returning_prompt,
            4 * 128 + 32,
            &[cp],
            4,
            &cached_sets,
            &free_now,
            geom,
        )
        .unwrap()
        .expect("checkpoint hit");
        let dst_snaps = BTreeMap::from([(0usize, 21usize), (1, 22), (2, 23)]);
        let hydrated = execute_checkpoint_hydration(
            &hyd_plan,
            Some(20),
            &dst_snaps,
            &memory,
            &[1, 2, 3, 4],
            backend.as_ref(),
            |r, d| Ok(cached_pages[r][&d]),
            |r| {
                let lease = pools[r].lease(1)?;
                let pid = lease.pages()[0] as u32;
                retained_leases.push(lease);
                Ok(pid)
            },
            |_rank, _digest, _phys_page_id| {},
            |_rank, _page_id| {},
        )
        .unwrap();
        dual.record_checkpoint_hydration(hydrated.dma_bytes);
        let _ = retained_leases;

        let health_final = dual.health_snapshot().to_json();
        assert_eq!(health_final["active_mode"], "narrow");
        assert_eq!(health_final["stats"]["narrow_to_wide"], 1);
        assert_eq!(health_final["stats"]["wide_to_narrow"], 1);
        assert_eq!(health_final["stats"]["mirror_aborts"], 1);
        assert_eq!(
            health_final["transitions"]["last_widen_reason"],
            "lane_count"
        );
        assert_eq!(
            health_final["transitions"]["widen_by_reason"]["lane_count"],
            1
        );
        assert_eq!(
            health_final["transitions"]["widen_by_reason"]["kv_budget"],
            0
        );
        assert_eq!(health_final["last_observation"]["active_lanes"], 4);
        assert_eq!(health_final["last_observation"]["pages_per_rank"], 512);
        assert_eq!(health_final["checkpoint_hydrations"], 1);
        assert!(health_final["p2p_bytes_transferred"].as_u64().unwrap() > 0);
    }

    #[test]
    fn narrow_pioneer_coordinator_claims_once_releases_on_publish_and_prunes_eviction() {
        let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
        let dm = DualModeWorldState::new(policy);
        let key: NarrowHeadKey = (17_792, 0xCAFE_BABE, true, false);

        // Only the first rank claims fleet-wide Narrow pioneer ownership.
        assert!(dm.try_claim_narrow_pioneer(0, key));
        assert!(!dm.try_claim_narrow_pioneer(1, key));
        assert!(dm.has_other_narrow_pioneer(1, key));
        assert!(!dm.has_other_narrow_pioneer(0, key));

        // Failed admission on rank 0 drops the claim when reconciled against empty `lives`.
        dm.sync_rank_narrow_pioneers(0, std::iter::empty());
        assert!(!dm.has_other_narrow_pioneer(1, key));
        assert!(dm.try_claim_narrow_pioneer(2, key));

        // Recording a synced physical checkpoint releases the claim and marks head published.
        dm.note_narrow_published_head(2, 19, key);
        assert!(dm.has_narrow_published_head(key));
        assert!(!dm.has_other_narrow_pioneer(3, key));
        assert!(dm.try_claim_narrow_pioneer(3, key));

        // Unrelated rank prune leaves rank 2's entry intact; eviction on rank 2 clears it.
        dm.prune_narrow_published_heads(1, |_| false);
        assert!(dm.has_narrow_published_head(key));
        dm.prune_narrow_published_heads(2, |slot| slot != 19);
        assert!(!dm.has_narrow_published_head(key));

        // Boot-chunk mirror hint tracks insertion and retirement cleanly.
        assert!(!dm.narrow_join_uses_boot_chunk(77));
        dm.mark_narrow_join_boot_chunk(77);
        assert!(dm.narrow_join_uses_boot_chunk(77));
        dm.clear_narrow_join_boot_chunk(77);
        assert!(!dm.narrow_join_uses_boot_chunk(77));
    }

    #[test]
    fn narrow_pioneer_sync_fast_path_skips_empty_claims_and_maintains_owner_mask() {
        let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
        let dm = DualModeWorldState::new(policy);
        let k0: NarrowHeadKey = (17_792, 0xCAFE_BABE, true, false);
        let k1: NarrowHeadKey = (17_793, 0xDEAD_BEEF, true, false);

        // Steady Wide decode owns no Narrow pioneer claims: repeated empty
        // reconciles take the lock-free fast path.
        for _ in 0..4 {
            dm.sync_rank_narrow_pioneers(0, std::iter::empty());
        }
        assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);
        assert!(!dm.has_rank_narrow_pioneer_claims(0));

        // Claim sets the rank's owner bit; a non-empty reconcile keeps it.
        assert!(dm.try_claim_narrow_pioneer(0, k0));
        assert!(dm.has_rank_narrow_pioneer_claims(0));
        assert!(!dm.has_rank_narrow_pioneer_claims(1));
        dm.sync_rank_narrow_pioneers(0, [k0]);
        assert!(dm.has_other_narrow_pioneer(1, k0));
        assert!(dm.has_rank_narrow_pioneer_claims(0));
        assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);

        // Empty reconcile with a live bit removes the stale claim and clears
        // the bit; the following empty reconcile fast-skips again.
        dm.sync_rank_narrow_pioneers(0, std::iter::empty());
        assert!(!dm.has_other_narrow_pioneer(1, k0));
        assert!(!dm.has_rank_narrow_pioneer_claims(0));
        assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 4);
        dm.sync_rank_narrow_pioneers(0, std::iter::empty());
        assert_eq!(dm.narrow_pioneer_fast_path_skips.load(Ordering::Relaxed), 5);

        // Publishing one of two claims clears only that key; the rank still
        // owns k1, and explicit clear drops both the claim and the bit.
        assert!(dm.try_claim_narrow_pioneer(0, k0));
        assert!(dm.try_claim_narrow_pioneer(0, k1));
        dm.note_narrow_published_head(0, 19, k0);
        assert!(dm.has_narrow_published_head(k0));
        assert!(dm.has_rank_narrow_pioneer_claims(0));
        dm.clear_rank_narrow_pioneers(0);
        assert!(!dm.has_rank_narrow_pioneer_claims(0));
        assert!(!dm.has_other_narrow_pioneer(1, k1));

        // Out-of-mask ranks conservatively take the locked path.
        assert!(dm.has_rank_narrow_pioneer_claims(u64::BITS as usize));
    }

    #[test]
    fn sparse_shadow_static_and_disabled_snapshots_use_actual_rank_residency() {
        let mut layers = [0u8; 40];
        layers[3] = 1;
        layers[39] = 8;
        let shadow = ember_core::EpShadowContract::new(
            16,
            ember_core::EpShadowSelection::Profile,
            Some([1; 32]),
        )
        .unwrap()
        .with_layer_experts(layers)
        .unwrap();
        let par = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Bf16,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_shadow(Some(shadow))
        .unwrap();
        let dm = DualModeWorldState::new(crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32));
        // The second active layer has eight larger slots; multiplying by
        // the first binding's stride loses 8 * 1024 bytes in both modes.
        let resident = 4096 + 8 * 5120 + 2 * 384 * 4;
        for r in 1..=4 {
            let snap = dm.register_shadow_static_only_with_tables(
                &par,
                2,
                96,
                6,
                4096,
                resident,
                9,
                "static".into(),
            );
            assert_eq!(snap.total_slots, 36);
            assert_eq!(snap.populated_slots, r * 9);
            assert_eq!(snap.shadow_vram_bytes_per_rank, resident);
        }
        let off = dm.register_shadow_disabled_ab(&par, 2, 96, 6, 4096, resident);
        assert_eq!((off.total_slots, off.populated_slots), (36, 0));
        assert_eq!(off.shadow_vram_bytes_per_rank, resident);
    }

    #[test]
    fn dual_mode_registers_shadow_eplb_across_ranks_and_surfaces_in_health_json() {
        use super::super::shadow_eplb::ShadowExpertPlaneSpan;

        let policy = crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 32);
        let dm = DualModeWorldState::new(policy);

        // Legacy packages without ep_shadow omit `shadow_eplb` from `/health` JSON.
        assert!(dm.shadow_eplb_snapshot().is_none());
        let legacy_json = dm.health_snapshot().to_json();
        assert!(legacy_json.get("shadow_eplb").is_none());

        let mut parallelism = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Bf16,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        parallelism.ep_shadow = Some(
            ember_core::EpShadowContract::new(
                4,
                ember_core::EpShadowSelection::RouterCorrectionBias,
                None,
            )
            .unwrap(),
        );

        let mut last = None;
        for rank in 0..4usize {
            let remote_ge = ((rank + 1) % 4) as u32;
            let reg = ShadowRankRegistration {
                rank,
                world_size: 4,
                total_experts: 384,
                local_experts: 96,
                shadow_slots_per_rank: 4,
                model_layer_ids: vec![0],
                planes_per_layer: 1,
                bytes_per_expert_layer: 16_384,
                bindings: vec![ShadowLayerRankBinding {
                    layer: 0,
                    rank,
                    ctx: 0x100 + rank as u64,
                    stream: 0x200 + rank as u64,
                    planes: vec![ShadowExpertPlaneSpan {
                        base_va: 0x1000_0000 + (rank as u64) * 0x100_0000,
                        expert_stride_bytes: 16_384,
                        num_slots: 100,
                    }],
                    csf_planes: Vec::new(),
                    shadow_table_va: 0x3000_0000 + (rank as u64) * 0x10_0000,
                    shadow_table_bytes: 384 * 4,
                }],
                initial_slots: Some(vec![vec![Some(remote_ge), None, None, None]]),
            };
            last = dm.register_shadow_rank_memory(reg, &parallelism).unwrap();
            if rank < 3 {
                assert!(last.is_none());
            }
        }
        let snap = last.expect("all 4 ranks registered -> frozen shadow EPLB snapshot");
        assert!(snap.adaptive_ready);
        assert_eq!(snap.num_layers, 1);
        assert_eq!(snap.world_size, 4);
        assert_eq!(snap.shadow_slots_per_rank, 4);
        assert_eq!(snap.bytes_per_expert_layer, 16_384);

        let json = dm.health_snapshot().to_json();
        assert_eq!(json["shadow_eplb"]["adaptive_ready"], true);
        assert_eq!(json["shadow_eplb"]["shadow_slots_per_rank"], 4);
        assert_eq!(json["shadow_eplb"]["planes_per_layer"], 1);

        // Static-only fallback surfaces explicit reason in `/health`.
        let dm_static = DualModeWorldState::new(policy);
        let static_snap =
            dm_static.register_shadow_static_only(4, "variable-stride CSF".to_string());
        assert!(!static_snap.adaptive_ready);
        let static_json = dm_static.health_snapshot().to_json();
        assert_eq!(static_json["shadow_eplb"]["adaptive_ready"], false);
        assert_eq!(
            static_json["shadow_eplb"]["static_only_reason"],
            "variable-stride CSF"
        );

        // Probe drains fold into routing summary + controller oracle top-K bps.
        dm.set_shadow_runtime_config(EpShadowMode::Probe, parallelism.ep_shadow.unwrap());
        dm.record_shadow_probe_graph_patched(40);
        let mut hist = vec![0u64; 384];
        hist[1] = 100; // rank 0's shadowed remote expert
        hist[2] = 500; // unshadowed hot remote expert
        hist[3] = 400; // unshadowed hot remote expert
        let drain = ShadowProbeDrain {
            route_launches: 10,
            total_routed_tokens: 1000,
            native_local_tokens: 0,
            remote_routed_tokens: 1000,
            shadow_hit_tokens: 100,
            baseline_remote_sends: 600,
            actual_remote_sends: 540,
            eliminated_remote_sends: 60,
            layer_hist_deltas: vec![(0, hist)],
        };
        let summary = dm.record_shadow_probe_drain(0, &drain).unwrap();
        assert!(summary.probe_active);
        assert_eq!(summary.graphs_patched, 1);
        assert_eq!(summary.nodes_patched, 40);
        assert_eq!(summary.remote_deflected_bps(), 1000);
        assert_eq!(summary.wire_sends_eliminated_bps(), 1000);
        // With K=4 slots, oracle can capture all 3 active remote experts (100+500+400 = 100%).
        assert_eq!(summary.oracle_topk_remote_deflected_bps, 10_000);
        // K=1 captures 500/1000 (5000 bps), K=2 captures 900/1000 (9000 bps), K>=4 captures 10000.
        assert_eq!(
            summary.oracle_curve.uniform_bps,
            [5_000, 9_000, 10_000, 10_000, 10_000]
        );
        // Single-layer registration (`L = 1`): elastic waterfill budgets equal
        // `K_avg * 1 = [1, 2, 4, 8]`, matching `[5000, 9000, 10000, 10000]`, and
        // for active `K = 4` consumes only the 3 active remote experts (`[3]`).
        assert_eq!(
            summary.oracle_curve.elastic_bps,
            [5_000, 9_000, 10_000, 10_000]
        );
        let probed_json = dm.health_snapshot().to_json();
        assert_eq!(probed_json["shadow_eplb"]["mode"], "probe");
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["eliminated_remote_sends"],
            60
        );
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["oracle_curve"]["uniform_bps"]["k1"],
            5_000
        );
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_bps"]["k1"],
            5_000
        );
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_bps"]["k2"],
            9_000
        );
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_max_k_per_layer"],
            16
        );
        assert_eq!(
            probed_json["shadow_eplb"]["routing"]["oracle_curve"]["elastic_active_k_layer_alloc"],
            serde_json::json!([3])
        );

        // Invalidate the populated live memo through the real drain writer.
        // Remote counts are now 1000, 400, 100; the denominator is 1500.
        let mut next_hist = vec![0u64; 384];
        next_hist[2] = 500;
        let next = ShadowProbeDrain {
            route_launches: 10,
            total_routed_tokens: 500,
            native_local_tokens: 0,
            remote_routed_tokens: 500,
            shadow_hit_tokens: 0,
            baseline_remote_sends: 300,
            actual_remote_sends: 300,
            eliminated_remote_sends: 0,
            layer_hist_deltas: vec![(0, next_hist)],
        };
        let summary = dm.record_shadow_probe_drain(0, &next).unwrap();
        assert_eq!(summary.oracle_curve.uniform_bps[0], 6_666);
        assert_eq!(summary.oracle_curve.uniform_bps[1], 9_333);
        let live = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(live.routing.oracle_curve, summary.oracle_curve);
        assert_eq!(dm.shadow_eplb_snapshot().unwrap(), live);

        // A flush must not replace the live oracle with a differently
        // sampled controller report. Reset clears both cached reports.
        dm.set_shadow_runtime_config(EpShadowMode::Auto, parallelism.ep_shadow.unwrap());
        let mut controller_only = vec![0u64; 384];
        controller_only[1] = 10_000;
        dm.record_shadow_routing_window(0, 0, &controller_only)
            .unwrap()
            .expect("registered adaptive controller");
        let _ = dm.flush_and_plan_shadow_refresh().unwrap();
        let flushed = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(flushed.routing.oracle_curve, summary.oracle_curve);
        assert_eq!(flushed.elastic_active_k_layer_alloc, vec![3]);

        dm.enter_shadow_self_test_window();
        dm.exit_shadow_self_test_window(0);
        let reset = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(reset.routing.oracle_curve, ShadowOracleCurve::default());
        assert!(reset.elastic_active_k_layer_alloc.is_empty());
        dm.record_shadow_routing_window(0, 0, &controller_only)
            .unwrap()
            .expect("registered adaptive controller");
        let controller = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(controller.routing.oracle_curve.uniform_bps[0], 10_000);
        assert_eq!(controller.elastic_active_k_layer_alloc, vec![1]);

        // `--ep-shadow=off` zeroes populated_slots while keeping exact VRAM accounting.
        let dm_off = DualModeWorldState::new(policy);
        let resident = 40 * (4 * 18_800_652u64 + 384 * 4);
        let off_snap =
            dm_off.register_shadow_disabled_ab(&parallelism, 40, 96, 7, 18_800_652, resident);
        assert_eq!(off_snap.mode, EpShadowMode::Off);
        assert!(!off_snap.adaptive_ready);
        assert_eq!(off_snap.populated_slots, 0);
        assert_eq!(off_snap.total_slots, 40 * 4 * 4);
        assert_eq!(off_snap.shadow_vram_bytes_per_rank, resident);
    }
}
