//! One-package dual-mode serving planner (`TP4-Attention + EP4-MoE` narrow mode
//! coupled with `DP4-Attention + EP4-MoE` wide mode; `david/ember#998`).
//!
//! A dual-mode DP-EP package carries a single resident weight image (96
//! full-width EP4 routed experts per rank plus TP4-sliced dense, attention,
//! shared-expert, and LM-head projections) and embeds a compact `narrow-*`
//! graph family alongside its existing DP4-EP4 graphs. Both graph families
//! share the exact same 8-plane MLA KV page layout (`113,920 B/page`) and
//! single-head continuation state rows (`3,043,840 B/slot`), because MLA latent
//! KV caches and SWA continuation buffers have zero head-sharded state.
//!
//! This module is the CPU-testable control and transition plane:
//!
//! * [`DualModeController`] — hysteresis mode controller with immediate
//!   zero-dwell widening (`Narrow -> Wide`), bounded dwell + KV-headroom-gated
//!   two-phase narrowing (`Wide -> Narrow`), and clean abort if a burst resumes
//!   mid-mirror.
//! * [`plan_narrow_to_wide`] — zero-copy (`0 B`, `0 ms`) lane ownership
//!   partition across `W` DP ranks that preserves shared prefix cache hits on
//!   the `W - 1` non-owner ranks.
//! * [`plan_wide_to_narrow`] — deterministic slot-collision deconfliction and
//!   prefix-deduped two-phase P2P mirror planner: Phase 1 copies immutable
//!   whole KV pages overlapped behind live DP4 decode; Phase 2 copies only the
//!   0–1 mutable tail page, live continuation row, and optional penalty
//!   histogram at the wave boundary while preserving `pending_token` cursors.
//! * [`plan_checkpoint_hydration`] — unified cross-rank `SessionCache` lookup
//!   and incremental P2P hydration when a session parked during a Wide burst
//!   resumes after returning to Narrow mode.
//! * [`NarrowCatalogPartition`] — separates and validates `narrow-*` graphs
//!   against [`ember_core::ParallelismContract`].

use std::collections::{BTreeMap, BTreeSet};

use ember_core::mtp::{SplitPhase, SplitSpecGraph};
use ember_core::{strip_narrow_graph_prefix, ExecutionGraphRow, ParallelismContract};
use serde_json::Value;

use crate::session_cache::BlockDigest;

pub(crate) mod checkpoint_index;
pub(crate) mod cp_ep;
pub(crate) mod digest_cache;
pub(crate) mod live;
pub(crate) mod p2p_transfer;
pub(crate) mod peer_block_cache;
pub(crate) mod prefill_burst;
pub(crate) mod rebalance;
pub(crate) mod runtime;
pub(crate) mod shadow_csf;
pub(crate) mod shadow_eplb;
pub(crate) mod shadow_oracle;
pub(crate) mod shadow_probe;
pub(crate) mod shadow_refresh;
pub(crate) mod sharded_kv;
pub(crate) mod transfer;

/// Measured DSV41 ABI-6 8-plane MLA KV page bytes (`layer{2,8,14,20}.{latent,index}_page`).
pub const DEFAULT_PAGE_BYTES: usize = 113_920;
/// Measured DSV41 KV page width in tokens.
pub const DEFAULT_PAGE_TOKENS: usize = 128;
/// Measured DSV41 continuation state row size (`0x2e7200` bytes: 45 SWA/draft bands + 2,560 B metadata).
pub const DEFAULT_STATE_ROW_BYTES: usize = 3_043_840;
/// Measured DSV41 per-slot repetition/presence penalty histogram (`129,280 * 4 B`).
pub const DEFAULT_ADMISSION_HISTOGRAM_BYTES: usize = 517_120;
/// Conservative sustained unidirectional PCIe Gen5 x16 peer DMA rate (GB/s).
pub const DEFAULT_PCIE_GEN5_PEER_GB_S: f64 = 48.0;
/// Measured unidirectional PCIe Gen4 x16 peer DMA rate on the four RTX PRO 6000
/// Blackwell cards (`david/ember#998` `c101442`: 27.0 GB/s SWA, 24.7 GB/s 64pg KV,
/// 54-63 GB/s aggregate all-to-all across 12/12 enabled P2P pairs).
pub const MEASURED_PCIE_GEN4_PEER_GB_S: f64 = 27.0;
/// Measured simultaneous 4-rank all-to-all aggregate PCIe Gen4 peer bandwidth
/// (`david/ember#998` `c101442`: 53.9-62.9 GB/s across C4/C8/C16 flips).
pub const MEASURED_PCIE_GEN4_ALLTOALL_GB_S: f64 = 54.0;
/// Default consecutive low-load rounds required before initiating `Wide -> Narrow`.
pub const DEFAULT_ENTER_DWELL_ROUNDS: usize = 3;
/// Default max fraction of one rank's KV pool that replicated narrow active lanes may consume (50%).
pub const DEFAULT_MAX_KV_POOL_FRACTION_BPS: u32 = 5_000;
/// Default minimum free KV pages required on every peer after a `Wide -> Narrow` mirror (8,192 tokens).
pub const DEFAULT_MIN_FREE_PAGES_PER_PEER: usize = 64;

/// Active execution topology for a dual-mode DP-EP package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Low-load `TP-Attention + EP-local-MoE` (`narrow-*` graphs, KV replicated across ranks).
    Narrow,
    /// High-load `DP-Attention + EP-MoE` (existing wide graphs, independent per-rank KV pools).
    Wide,
}

/// Reason attached to a mode transition or abort event for metrics and receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionReason {
    Steady,
    LaneCountExceedsNarrowCap,
    KvBudgetExceedsNarrowCap,
    LowLoadDwellSatisfied,
    PeerHeadroomExhausted,
    BurstResumedDuringMirror,
    ToolMaskRequiresWide,
    /// A rank still holds a reply-continue/host-tier return, which only the wide
    /// DP-EP path can drain.
    HostReturnRequiresWide,
    /// No narrow graph covers the live lane class (e.g. a dense-only lane on a
    /// split-only narrow catalogue), so the fleet falls back to DP4-EP4.
    NarrowGraphClassMissing,
    /// Multi-owner distinct uncached prefill burst exceeded the Narrow TP4
    /// escalation threshold, widening zero-copy to Wide DP4-EP4 for parallel
    /// `W`-rank prefill throughput (`Refs #2334`).
    HeavyColdPrefillBurst,
    /// A caller forced the widening without naming a cause; production call
    /// sites pass a typed reason, so this should stay zero on a receipt.
    Unclassified,
}

impl TransitionReason {
    /// Stable `/health` and receipt label for this reason.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Steady => "steady",
            Self::LaneCountExceedsNarrowCap => "lane_count",
            Self::KvBudgetExceedsNarrowCap => "kv_budget",
            Self::LowLoadDwellSatisfied => "low_load_dwell",
            Self::PeerHeadroomExhausted => "peer_headroom",
            Self::BurstResumedDuringMirror => "burst_resumed_during_mirror",
            Self::ToolMaskRequiresWide => "tool_mask",
            Self::HostReturnRequiresWide => "host_return",
            Self::NarrowGraphClassMissing => "narrow_graph_class_missing",
            Self::HeavyColdPrefillBurst => "heavy_cold_prefill_burst",
            Self::Unclassified => "unclassified",
        }
    }
}

/// Errors returned fail-closed by the dual-mode planners and catalog validator.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DualModeError {
    #[error("dual-mode serving requires world_size >= 2, got {0}")]
    InvalidWorldSize(usize),
    #[error("invalid transfer geometry: {0}")]
    InvalidGeometry(String),
    #[error("duplicate lane_id {0} in transition snapshot")]
    DuplicateLane(u64),
    #[error(
        "duplicate narrow_slot {slot} shared by lanes {first_lane_id} and {second_lane_id} \
         in narrow snapshot"
    )]
    DuplicateNarrowSlot {
        slot: usize,
        first_lane_id: u64,
        second_lane_id: u64,
    },
    #[error(
        "rank {rank} owner_slot {slot} claimed by multiple lanes ({first_lane_id} and {second_lane_id})"
    )]
    DuplicateOwnerSlot {
        rank: usize,
        slot: usize,
        first_lane_id: u64,
        second_lane_id: u64,
    },
    #[error("lane {lane_id} references owner_rank {owner_rank} outside world_size {world_size}")]
    InvalidOwnerRank {
        lane_id: u64,
        owner_rank: usize,
        world_size: usize,
    },
    #[error("lane {lane_id} references slot {slot} outside slot capacity {capacity}")]
    InvalidSlot {
        lane_id: u64,
        slot: usize,
        capacity: usize,
    },
    #[error(
        "lane {lane_id} page metadata mismatch: consumed={consumed_tokens} tokens expects \
         {expected_pages} pages and {expected_blocks} whole blocks, got {actual_pages} pages and \
         {actual_blocks} blocks"
    )]
    InconsistentLanePages {
        lane_id: u64,
        consumed_tokens: usize,
        expected_pages: usize,
        actual_pages: usize,
        expected_blocks: usize,
        actual_blocks: usize,
    },
    #[error(
        "cannot place {lanes} lanes across {world_size} ranks with max_lanes_per_rank={max_per_rank}"
    )]
    WideCapacityExceeded {
        lanes: usize,
        world_size: usize,
        max_per_rank: usize,
    },
    #[error("cannot place {lanes} lanes into {capacity} shared narrow slots")]
    NarrowSlotCapacityExceeded { lanes: usize, capacity: usize },
    #[error(
        "peer rank {rank} lacks free KV pages for narrow mirror (needed {needed}, available {available})"
    )]
    PeerKvExhausted {
        rank: usize,
        needed: usize,
        available: usize,
    },
    #[error("per-rank vector length {actual} does not match world_size {world_size}")]
    WorldVectorMismatch { actual: usize, world_size: usize },
    #[error("invalid narrow graph catalog: {0}")]
    InvalidNarrowCatalog(String),
}

/// Physical KV page, continuation state, and peer-DMA geometry used to price transitions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransferGeometry {
    pub page_bytes: usize,
    pub page_tokens: usize,
    pub state_row_bytes: usize,
    pub histogram_bytes: usize,
    pub peer_bandwidth_gb_s: f64,
}

impl Default for TransferGeometry {
    fn default() -> Self {
        Self {
            page_bytes: DEFAULT_PAGE_BYTES,
            page_tokens: DEFAULT_PAGE_TOKENS,
            state_row_bytes: DEFAULT_STATE_ROW_BYTES,
            histogram_bytes: DEFAULT_ADMISSION_HISTOGRAM_BYTES,
            peer_bandwidth_gb_s: DEFAULT_PCIE_GEN5_PEER_GB_S,
        }
    }
}

impl TransferGeometry {
    /// Measured four-card RTX PRO 6000 Blackwell PCIe Gen4 transfer geometry
    /// (`david/ember#998` `c101442`: 12/12 direct P2P pairs at 27.0 GB/s).
    #[must_use]
    pub fn dsv41_gen4_measured() -> Self {
        Self {
            peer_bandwidth_gb_s: MEASURED_PCIE_GEN4_PEER_GB_S,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), DualModeError> {
        if self.page_tokens == 0 || self.page_bytes == 0 || self.state_row_bytes == 0 {
            return Err(DualModeError::InvalidGeometry(
                "page_tokens, page_bytes, and state_row_bytes must be positive".to_string(),
            ));
        }
        if !self.peer_bandwidth_gb_s.is_finite() || self.peer_bandwidth_gb_s <= 0.0 {
            return Err(DualModeError::InvalidGeometry(
                "peer_bandwidth_gb_s must be finite and positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Estimated transfer duration in microseconds for `bytes` over one peer uplink.
    #[must_use]
    pub fn bytes_to_us(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let bytes_per_us = self.peer_bandwidth_gb_s * 1_000.0;
        ((bytes as f64) / bytes_per_us).ceil() as u64
    }
}

/// Hysteresis and KV-headroom policy governing automatic `Narrow <-> Wide` switching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualModePolicy {
    pub world_size: usize,
    /// Enter `Narrow` only when fleet active lanes are `<= enter_max_lanes`.
    pub enter_max_lanes: usize,
    /// Leave `Narrow` immediately when fleet active lanes exceed `leave_above_lanes`.
    pub leave_above_lanes: usize,
    /// Consecutive eligible wide rounds before initiating a `Wide -> Narrow` mirror.
    pub enter_dwell_rounds: usize,
    /// Max fraction (in basis points, `0..=10_000`) of one rank's KV pool that active
    /// replicated lanes may occupy in `Narrow` mode before auto-widening.
    pub max_kv_pool_fraction_bps: u32,
    /// Minimum free pages remaining on every peer after a `Wide -> Narrow` mirror.
    pub min_free_pages_per_peer: usize,
}

impl DualModePolicy {
    /// Derive the default hysteresis policy from a package's signed [`ParallelismContract`].
    ///
    /// Returns `None` for pure-TP or wide-only DP-EP packages that do not embed narrow graphs.
    /// On 4+-rank `n32` exports (`signed_max == 32`, e.g. `package-dp4ep4-c1024-n32-1214`),
    /// caps the active narrow envelope at `4 * dp_world_size` (`16` lanes on DP4-EP4):
    /// live 325 W Blackwell sweeps (`c1024-1214-325w-b5-20261215/post-b5.md`) measured
    /// Narrow winning through C16 (`+6.4%`, `23.4` vs `29.5 ms`/step) and regressing at
    /// C32 (`-4.4%` tok/s, `+5.9%` ITL, `38.7` vs `35.8 ms`/step), so widening above `16`
    /// lanes preserves C1–C16 Narrow speed while letting 17–32-lane tails run on
    /// faster Wide DP4-EP4 graphs. Other signed ceilings (e.g. `n24` or synthetic `n64`
    /// fixtures) retain their signed ceiling.
    #[must_use]
    pub fn from_contract(contract: &ParallelismContract) -> Option<Self> {
        if !contract.supports_narrow_mode() {
            return None;
        }
        let signed_max = contract.narrow_max_lanes();
        let effective_max = if contract.dp_world_size >= 4 && signed_max == 32 {
            signed_max.min(contract.dp_world_size.saturating_mul(4))
        } else {
            signed_max
        };
        Some(Self::for_narrow_lanes(
            contract.dp_world_size,
            effective_max,
        ))
    }

    /// Construct a policy for a `world_size`-rank dual-mode package supporting up to
    /// `narrow_max_lanes` concurrent narrow lanes.
    #[must_use]
    pub fn for_narrow_lanes(world_size: usize, narrow_max_lanes: usize) -> Self {
        // Enter Narrow whenever the whole fleet fits the signed narrow lane
        // capacity. Every lane served Narrow avoids the DP4-EP4 floor
        // (replicated attention/head weights, EP dispatch/combine); the
        // measured TP4/DP4-EP4 ratio is 1.33x at C16 and 1.15x at C32
        // (docs/1186 §1), so a fixed entry ceiling below the capacity left a
        // Wide fleet that settled at 17..=24 lanes Wide forever after a burst
        // even though the package can serve it Narrow. The dwell below (not a
        // lane-count gap) is the anti-flap hysteresis; a burst above capacity
        // widens immediately with zero pause.
        let leave_above_lanes = narrow_max_lanes;
        let enter_max_lanes = leave_above_lanes;
        Self {
            world_size,
            enter_max_lanes,
            leave_above_lanes,
            enter_dwell_rounds: DEFAULT_ENTER_DWELL_ROUNDS,
            max_kv_pool_fraction_bps: DEFAULT_MAX_KV_POOL_FRACTION_BPS,
            min_free_pages_per_peer: DEFAULT_MIN_FREE_PAGES_PER_PEER,
        }
    }

    /// True when replicating `active_fleet_pages` onto every rank would exceed the
    /// configured fraction of `pages_per_rank`.
    #[must_use]
    pub fn kv_budget_exceeded(&self, active_fleet_pages: usize, pages_per_rank: usize) -> bool {
        if active_fleet_pages == 0 {
            return false;
        }
        if pages_per_rank == 0 {
            return true;
        }
        let lhs = (active_fleet_pages as u128).saturating_mul(10_000);
        let rhs =
            (pages_per_rank as u128).saturating_mul(u128::from(self.max_kv_pool_fraction_bps));
        lhs > rhs
    }
}

/// Per-wave scheduler snapshot fed into [`DualModeController::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualModeObservation {
    /// Total active requests across the fleet.
    pub active_lanes: usize,
    /// Total unique live KV pages across all active requests.
    pub active_fleet_pages: usize,
    /// Total physical KV pages on a single GPU rank.
    pub pages_per_rank: usize,
    /// Minimum free KV pages currently available on any rank.
    pub min_peer_free_pages: usize,
    /// Remaining Phase-1 whole pages still to mirror for an in-flight `Wide -> Narrow` flip.
    pub pending_mirror_pages: usize,
}

/// Decision emitted by [`DualModeController::observe`] at a wave boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeAction {
    /// Keep executing in the current topology.
    Stay(ExecutionMode),
    /// Immediately switch `Narrow -> Wide` (`0 B`, `0 ms`) before dispatching the wave.
    WidenImmediate { reason: TransitionReason },
    /// Begin overlapped Phase-1 P2P page mirroring while continuing to decode in `Wide`.
    BeginNarrowMirror {
        target_lanes: usize,
        reason: TransitionReason,
    },
    /// Commit `Wide -> Narrow` at this wave boundary (Phase 1 finished; copy Phase 2 tail + state).
    CommitNarrow { reason: TransitionReason },
    /// Cancel an in-flight Phase-1 mirror without interrupting `Wide` decode.
    AbortNarrowMirror { reason: TransitionReason },
}

/// Cumulative telemetry counters for dual-mode serving.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DualModeStats {
    pub narrow_rounds: u64,
    pub wide_rounds: u64,
    pub narrow_to_wide: u64,
    pub wide_to_narrow: u64,
    pub mirror_starts: u64,
    pub mirror_aborts: u64,
    /// `Narrow -> Wide` transitions attributed by cause. These buckets plus
    /// `widen_unclassified` sum to `narrow_to_wide`; a receipt can therefore
    /// name whether lane count, the replicated-KV budget, a tool mask, peer
    /// headroom, a host return, or a missing narrow graph class ejected the
    /// fleet instead of only counting the flips.
    pub widen_lane_count: u64,
    pub widen_kv_budget: u64,
    pub widen_tool_mask: u64,
    pub widen_peer_headroom: u64,
    pub widen_host_return: u64,
    pub widen_graph_class: u64,
    pub widen_cold_prefill: u64,
    pub widen_unclassified: u64,
    /// Most recent `Narrow -> Wide` cause, if the fleet has ever widened.
    pub last_widen_reason: Option<TransitionReason>,
}

impl DualModeStats {
    /// Record one `Narrow -> Wide` transition and its cause.
    pub(crate) fn record_widen(&mut self, reason: TransitionReason) {
        self.narrow_to_wide = self.narrow_to_wide.saturating_add(1);
        let bucket = match reason {
            TransitionReason::LaneCountExceedsNarrowCap => &mut self.widen_lane_count,
            TransitionReason::KvBudgetExceedsNarrowCap => &mut self.widen_kv_budget,
            TransitionReason::ToolMaskRequiresWide => &mut self.widen_tool_mask,
            TransitionReason::PeerHeadroomExhausted => &mut self.widen_peer_headroom,
            TransitionReason::HostReturnRequiresWide => &mut self.widen_host_return,
            TransitionReason::NarrowGraphClassMissing => &mut self.widen_graph_class,
            TransitionReason::HeavyColdPrefillBurst => &mut self.widen_cold_prefill,
            TransitionReason::Steady
            | TransitionReason::LowLoadDwellSatisfied
            | TransitionReason::BurstResumedDuringMirror
            | TransitionReason::Unclassified => &mut self.widen_unclassified,
        };
        *bucket = bucket.saturating_add(1);
        self.last_widen_reason = Some(reason);
    }
}

/// Hysteresis state machine coordinating `Narrow <-> Wide` execution.
#[derive(Debug, Clone)]
pub struct DualModeController {
    policy: DualModePolicy,
    mode: ExecutionMode,
    low_load_dwell: usize,
    mirror_in_flight: bool,
    stats: DualModeStats,
    /// Fleet state from the most recent wave-boundary observation, so a
    /// receipt can price the widen/commit decision that followed it.
    last_observation: Option<DualModeObservation>,
}

impl DualModeController {
    /// Create a controller starting in [`ExecutionMode::Narrow`] when `policy.leave_above_lanes > 0`,
    /// otherwise locked to [`ExecutionMode::Wide`].
    #[must_use]
    pub fn new(policy: DualModePolicy) -> Self {
        let mode = if policy.world_size >= 2 && policy.leave_above_lanes > 0 {
            ExecutionMode::Narrow
        } else {
            ExecutionMode::Wide
        };
        Self {
            policy,
            mode,
            low_load_dwell: 0,
            mirror_in_flight: false,
            stats: DualModeStats::default(),
            last_observation: None,
        }
    }

    #[must_use]
    pub const fn mode(&self) -> ExecutionMode {
        self.mode
    }

    #[must_use]
    pub const fn mirror_in_flight(&self) -> bool {
        self.mirror_in_flight
    }

    #[must_use]
    pub const fn low_load_dwell(&self) -> usize {
        self.low_load_dwell
    }

    /// True when the very next `Wide`-mode observation could initiate or commit
    /// a `Wide -> Narrow` transition and therefore requires full per-lane page/
    /// digest/sampler snapshots and `cached_blocks` in `DualModeRankReport`.
    #[must_use]
    pub const fn needs_wide_transition_snapshot(&self) -> bool {
        let enter_dwell = if self.policy.enter_dwell_rounds == 0 {
            1
        } else {
            self.policy.enter_dwell_rounds
        };
        matches!(self.mode, ExecutionMode::Wide)
            && self.policy.world_size >= 2
            && self.policy.leave_above_lanes > 0
            && (self.mirror_in_flight || self.low_load_dwell.saturating_add(1) >= enter_dwell)
    }

    #[must_use]
    pub const fn stats(&self) -> DualModeStats {
        self.stats
    }

    #[must_use]
    pub const fn last_observation(&self) -> Option<DualModeObservation> {
        self.last_observation
    }

    /// Force an immediate transition to [`ExecutionMode::Wide`] without naming
    /// a cause. Production call sites use [`Self::force_widen_because`] so the
    /// transition is attributed in `/health`.
    pub fn force_widen(&mut self) {
        self.force_widen_because(TransitionReason::Unclassified);
    }

    /// Force an immediate transition to [`ExecutionMode::Wide`] and attribute it.
    pub fn force_widen_because(&mut self, reason: TransitionReason) {
        if self.mode == ExecutionMode::Narrow {
            self.mode = ExecutionMode::Wide;
            self.stats.record_widen(reason);
        }
        self.mirror_in_flight = false;
        self.low_load_dwell = 0;
    }

    /// Defer a `BeginNarrowMirror` trigger when every active lane is currently
    /// mid-prefill (zero decode-ready lanes to mirror yet), keeping
    /// `low_load_dwell` poised right below `enter_dwell_rounds` so the very
    /// next decode-ready round launches Phase 1 without restarting dwell.
    pub fn defer_mirror_start_for_prefill(&mut self) {
        if self.mirror_in_flight {
            self.mirror_in_flight = false;
            self.stats.mirror_starts = self.stats.mirror_starts.saturating_sub(1);
        }
        self.low_load_dwell = self.policy.enter_dwell_rounds.max(1).saturating_sub(1);
    }

    /// Roll back an optimistic `BeginNarrowMirror` trigger when
    /// `plan_wide_to_narrow` fails closed (e.g. `PeerKvExhausted`) before any
    /// Phase-1 DMA is ever launched: undoes the `mirror_starts` increment and
    /// resets `low_load_dwell` without falsely counting an aborted in-flight
    /// mirror.
    pub fn cancel_unstarted_mirror_plan(&mut self) {
        if self.mirror_in_flight {
            self.mirror_in_flight = false;
            self.stats.mirror_starts = self.stats.mirror_starts.saturating_sub(1);
        }
        self.low_load_dwell = 0;
    }

    /// Cancel an in-flight Phase-1 mirror when planning or a mid-mirror arrival
    /// prevents committing `Wide -> Narrow` cleanly.
    pub fn abort_in_flight_mirror(&mut self) {
        if self.mirror_in_flight {
            self.mirror_in_flight = false;
            self.stats.mirror_aborts = self.stats.mirror_aborts.saturating_add(1);
        }
        self.low_load_dwell = 0;
    }

    /// Clear accumulated `Wide -> Narrow` dwell rounds when a non-mirrorable
    /// condition (pending host KV returns or wide-only tool masks) blocks
    /// narrowing while no Phase-1 mirror is in flight.
    pub fn reset_low_load_dwell(&mut self) {
        if !self.mirror_in_flight {
            self.low_load_dwell = 0;
        }
    }

    /// Snap back to [`ExecutionMode::Narrow`] when a Wide burst drains to zero
    /// active lanes (`Done`, `0 B, 0 ms`), so the next low-load arrival starts
    /// straight in Narrow instead of paying Wide prefill + dwell + Phase-1/2
    /// migration pause.
    pub fn reset_to_narrow_on_idle(&mut self) {
        if self.policy.world_size >= 2
            && self.policy.leave_above_lanes > 0
            && self.mode == ExecutionMode::Wide
        {
            self.mode = ExecutionMode::Narrow;
            self.stats.wide_to_narrow = self.stats.wide_to_narrow.saturating_add(1);
        }
        self.mirror_in_flight = false;
        self.low_load_dwell = 0;
    }

    #[must_use]
    pub const fn policy(&self) -> DualModePolicy {
        self.policy
    }

    /// Observe fleet state at one wave boundary and emit the next mode action.
    pub fn observe(&mut self, obs: DualModeObservation) -> ModeAction {
        self.last_observation = Some(obs);
        if self.policy.world_size < 2 || self.policy.leave_above_lanes == 0 {
            self.stats.wide_rounds += 1;
            return ModeAction::Stay(ExecutionMode::Wide);
        }

        let kv_exceeded = self
            .policy
            .kv_budget_exceeded(obs.active_fleet_pages, obs.pages_per_rank);

        match self.mode {
            ExecutionMode::Narrow => {
                self.stats.narrow_rounds += 1;
                if obs.active_lanes > self.policy.leave_above_lanes {
                    self.mode = ExecutionMode::Wide;
                    self.low_load_dwell = 0;
                    self.mirror_in_flight = false;
                    self.stats
                        .record_widen(TransitionReason::LaneCountExceedsNarrowCap);
                    return ModeAction::WidenImmediate {
                        reason: TransitionReason::LaneCountExceedsNarrowCap,
                    };
                }
                if kv_exceeded {
                    self.mode = ExecutionMode::Wide;
                    self.low_load_dwell = 0;
                    self.mirror_in_flight = false;
                    self.stats
                        .record_widen(TransitionReason::KvBudgetExceedsNarrowCap);
                    return ModeAction::WidenImmediate {
                        reason: TransitionReason::KvBudgetExceedsNarrowCap,
                    };
                }
                ModeAction::Stay(ExecutionMode::Narrow)
            }
            ExecutionMode::Wide => {
                self.stats.wide_rounds += 1;
                let headroom_ok = obs.active_lanes == 0
                    || obs.min_peer_free_pages
                        >= obs
                            .pending_mirror_pages
                            .saturating_add(self.policy.min_free_pages_per_peer);

                let ineligible_reason = if obs.active_lanes > self.policy.enter_max_lanes {
                    Some(if self.mirror_in_flight {
                        TransitionReason::BurstResumedDuringMirror
                    } else {
                        TransitionReason::LaneCountExceedsNarrowCap
                    })
                } else if kv_exceeded {
                    Some(TransitionReason::KvBudgetExceedsNarrowCap)
                } else if !headroom_ok {
                    Some(TransitionReason::PeerHeadroomExhausted)
                } else {
                    None
                };

                if let Some(reason) = ineligible_reason {
                    self.low_load_dwell = 0;
                    if self.mirror_in_flight {
                        self.mirror_in_flight = false;
                        self.stats.mirror_aborts += 1;
                        return ModeAction::AbortNarrowMirror { reason };
                    }
                    return ModeAction::Stay(ExecutionMode::Wide);
                }

                if self.mirror_in_flight {
                    if obs.pending_mirror_pages == 0 {
                        self.mirror_in_flight = false;
                        self.low_load_dwell = 0;
                        self.mode = ExecutionMode::Narrow;
                        self.stats.wide_to_narrow += 1;
                        return ModeAction::CommitNarrow {
                            reason: TransitionReason::LowLoadDwellSatisfied,
                        };
                    }
                    return ModeAction::Stay(ExecutionMode::Wide);
                }

                self.low_load_dwell = self.low_load_dwell.saturating_add(1);
                if self.low_load_dwell < self.policy.enter_dwell_rounds.max(1) {
                    return ModeAction::Stay(ExecutionMode::Wide);
                }

                if obs.pending_mirror_pages == 0 {
                    self.low_load_dwell = 0;
                    self.mode = ExecutionMode::Narrow;
                    self.stats.wide_to_narrow += 1;
                    ModeAction::CommitNarrow {
                        reason: TransitionReason::LowLoadDwellSatisfied,
                    }
                } else {
                    self.mirror_in_flight = true;
                    self.stats.mirror_starts += 1;
                    ModeAction::BeginNarrowMirror {
                        target_lanes: obs.active_lanes,
                        reason: TransitionReason::LowLoadDwellSatisfied,
                    }
                }
            }
        }
    }
}

/// Live lane state while running in [`ExecutionMode::Narrow`] (replicated on all `W` ranks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NarrowLaneSnapshot {
    pub lane_id: u64,
    pub narrow_slot: usize,
    pub home_rank_hint: Option<usize>,
    pub whole_blocks: usize,
    pub consumed_tokens: usize,
}

/// One lane's wide ownership assignment produced by [`plan_narrow_to_wide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideLaneOwnership {
    pub lane_id: u64,
    pub owner_rank: usize,
    pub owner_slot: usize,
}

/// Non-owner rank action when widening: drop mutable lane ownership while keeping
/// whole prefix blocks warm in the local prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorRelease {
    pub rank: usize,
    pub lane_id: u64,
    pub retain_prefix_blocks: usize,
}

/// Zero-copy `Narrow -> Wide` transition plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NarrowToWidePlan {
    pub assignments: Vec<WideLaneOwnership>,
    pub releases: Vec<MirrorRelease>,
    pub per_rank_lanes: Vec<usize>,
    pub p2p_bytes: u64,
    pub pause_us: u64,
}

const INLINE_LANE_ID_SLOTS: usize = 128; // 64 lanes at <= 0.5 load factor on stack
const INLINE_SLOT_WORDS: usize = 8; // 512 slots on stack
const INLINE_DENSE_SLOTS: usize = 256; // e.g., DP4 x 64 slots on stack
const DENSE_SLOT_LIMIT: usize = 16_384; // up to DP8 x 2048 slots in a single flat Vec

/// Fast zero-`unsafe` open-addressed `u64` set for duplicate `lane_id` detection,
/// stack-backed up to 64 lanes and single-allocation flat table beyond.
struct LaneIdSet {
    has_zero: bool,
    table: LaneIdTable,
}

enum LaneIdTable {
    Inline {
        buf: [u64; INLINE_LANE_ID_SLOTS],
        mask: usize,
    },
    Heap {
        buf: Vec<u64>,
        mask: usize,
    },
}

impl LaneIdSet {
    fn with_capacity(expected: usize) -> Self {
        let cap = expected
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(16)
            .max(16);
        let table = if cap <= INLINE_LANE_ID_SLOTS {
            LaneIdTable::Inline {
                buf: [0u64; INLINE_LANE_ID_SLOTS],
                mask: cap - 1,
            }
        } else {
            LaneIdTable::Heap {
                buf: vec![0u64; cap],
                mask: cap - 1,
            }
        };
        Self {
            has_zero: false,
            table,
        }
    }

    #[inline]
    fn insert(&mut self, id: u64) -> bool {
        if id == 0 {
            if self.has_zero {
                return false;
            }
            self.has_zero = true;
            return true;
        }
        let (buf, mask) = match &mut self.table {
            LaneIdTable::Inline { buf, mask } => (&mut buf[..*mask + 1], *mask),
            LaneIdTable::Heap { buf, mask } => (buf.as_mut_slice(), *mask),
        };
        let mixed = (id ^ (id >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut idx = ((mixed ^ (mixed >> 27)) as usize) & mask;
        loop {
            let slot = buf[idx];
            if slot == 0 {
                buf[idx] = id;
                return true;
            }
            if slot == id {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Dense `usize -> u32` first-lane-index table for duplicate slot / `(rank, slot)`
/// detection, stack-backed up to 256 entries and falling back to `BTreeMap` for
/// sparse synthetic capacities above [`DENSE_SLOT_LIMIT`].
enum DenseSlotIndex {
    Inline([u32; INLINE_DENSE_SLOTS]),
    Heap(Vec<u32>),
    Sparse(BTreeMap<usize, u32>),
}

impl DenseSlotIndex {
    fn new(table_len: Option<usize>) -> Self {
        match table_len {
            Some(len) if len <= INLINE_DENSE_SLOTS => Self::Inline([u32::MAX; INLINE_DENSE_SLOTS]),
            Some(len) if len <= DENSE_SLOT_LIMIT => Self::Heap(vec![u32::MAX; len]),
            _ => Self::Sparse(BTreeMap::new()),
        }
    }

    #[inline]
    fn insert(&mut self, key: usize, lane_idx: usize) -> Option<usize> {
        let val = lane_idx as u32;
        match self {
            Self::Inline(buf) => {
                let prev = buf[key];
                if prev != u32::MAX {
                    Some(prev as usize)
                } else {
                    buf[key] = val;
                    None
                }
            }
            Self::Heap(buf) => {
                let prev = buf[key];
                if prev != u32::MAX {
                    Some(prev as usize)
                } else {
                    buf[key] = val;
                    None
                }
            }
            Self::Sparse(map) => map.insert(key, val).map(|prev| prev as usize),
        }
    }
}

/// Stack-backed bitset up to 512 slots with `O(1)`-amortized monotonic free-slot
/// scanning via `trailing_zeros`.
#[derive(Clone)]
enum SlotBitset {
    Inline([u64; INLINE_SLOT_WORDS]),
    Heap(Vec<u64>),
}

impl SlotBitset {
    fn new(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        if words <= INLINE_SLOT_WORDS {
            Self::Inline([0u64; INLINE_SLOT_WORDS])
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) -> bool {
        let word = &mut self.words_mut()[bit >> 6];
        let mask = 1u64 << (bit & 63);
        let newly_set = (*word & mask) == 0;
        *word |= mask;
        newly_set
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn contains(&self, bit: usize) -> bool {
        (self.words()[bit >> 6] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    fn find_first_unset_from(&self, start_word: usize, limit: usize) -> Option<(usize, usize)> {
        let words = self.words();
        for (word_idx, &word) in words.iter().enumerate().skip(start_word) {
            let inv = !word;
            if inv != 0 {
                let slot = (word_idx << 6) + (inv.trailing_zeros() as usize);
                return (slot < limit).then_some((slot, word_idx));
            }
        }
        None
    }
}

/// Stack-backed per-rank byte accumulator avoiding heap allocations for `world_size <= 8`.
enum RankBytes {
    Inline([u64; 8], usize),
    Heap(Vec<u64>),
}

impl RankBytes {
    fn new(world_size: usize) -> Self {
        if world_size <= 8 {
            Self::Inline([0u64; 8], world_size)
        } else {
            Self::Heap(vec![0u64; world_size])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline(arr, n) => &arr[..*n],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(arr, n) => &mut arr[..*n],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Plan a zero-copy (`0 B`, `0 ms`) `Narrow -> Wide` ownership split across `world_size` ranks.
///
/// Every active lane is already replicated across all `W` ranks, so each lane keeps its
/// physical KV pages and continuation row in place on one balanced owner rank while the
/// other `W - 1` ranks release mutable ownership and retain immutable prefix blocks.
pub fn plan_narrow_to_wide(
    lanes: &[NarrowLaneSnapshot],
    world_size: usize,
    max_lanes_per_rank: usize,
) -> Result<NarrowToWidePlan, DualModeError> {
    if world_size < 2 {
        return Err(DualModeError::InvalidWorldSize(world_size));
    }
    if max_lanes_per_rank == 0 || lanes.len() > world_size.saturating_mul(max_lanes_per_rank) {
        return Err(DualModeError::WideCapacityExceeded {
            lanes: lanes.len(),
            world_size,
            max_per_rank: max_lanes_per_rank,
        });
    }

    let max_slot_table_len = lanes
        .iter()
        .map(|l| l.narrow_slot)
        .max()
        .and_then(|m| m.checked_add(1));
    let mut seen_ids = LaneIdSet::with_capacity(lanes.len());
    let mut seen_slots = DenseSlotIndex::new(max_slot_table_len);
    for (idx, lane) in lanes.iter().enumerate() {
        if !seen_ids.insert(lane.lane_id) {
            return Err(DualModeError::DuplicateLane(lane.lane_id));
        }
        if let Some(first_idx) = seen_slots.insert(lane.narrow_slot, idx) {
            return Err(DualModeError::DuplicateNarrowSlot {
                slot: lane.narrow_slot,
                first_lane_id: lanes[first_idx].lane_id,
                second_lane_id: lane.lane_id,
            });
        }
    }

    let base = lanes.len() / world_size;
    let extra = lanes.len() % world_size;
    let mut per_rank_lanes = vec![0usize; world_size];
    let mut over_base_used = 0usize;
    let mut owner_by_index = vec![usize::MAX; lanes.len()];

    // Pass 1: honor valid home_rank_hint whenever doing so preserves exact balance
    // (`max_load - min_load <= 1`).
    for (idx, lane) in lanes.iter().enumerate() {
        let Some(hint) = lane.home_rank_hint.filter(|&r| r < world_size) else {
            continue;
        };
        if per_rank_lanes[hint] < base {
            per_rank_lanes[hint] += 1;
            owner_by_index[idx] = hint;
        } else if per_rank_lanes[hint] == base && over_base_used < extra {
            per_rank_lanes[hint] += 1;
            over_base_used += 1;
            owner_by_index[idx] = hint;
        }
    }

    // Pass 2: assign remaining lanes to the least-loaded rank (lowest rank breaks ties).
    for owner_slot in &mut owner_by_index {
        if *owner_slot != usize::MAX {
            continue;
        }
        let target = (0..world_size)
            .min_by_key(|&r| (per_rank_lanes[r], r))
            .expect("world_size >= 2");
        per_rank_lanes[target] += 1;
        *owner_slot = target;
    }

    let mut assignments = Vec::with_capacity(lanes.len());
    let mut releases = Vec::with_capacity(lanes.len().saturating_mul(world_size - 1));
    for (lane, owner_rank) in lanes.iter().zip(owner_by_index) {
        assignments.push(WideLaneOwnership {
            lane_id: lane.lane_id,
            owner_rank,
            owner_slot: lane.narrow_slot,
        });
        for rank in 0..world_size {
            if rank != owner_rank {
                releases.push(MirrorRelease {
                    rank,
                    lane_id: lane.lane_id,
                    retain_prefix_blocks: lane.whole_blocks,
                });
            }
        }
    }

    Ok(NarrowToWidePlan {
        assignments,
        releases,
        per_rank_lanes,
        p2p_bytes: 0,
        pause_us: 0,
    })
}

/// Live lane state owned by one DP rank while running in [`ExecutionMode::Wide`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WideLaneSnapshot {
    pub lane_id: u64,
    pub owner_rank: usize,
    pub owner_slot: usize,
    pub consumed_tokens: usize,
    /// Next decode token carried across the boundary (including after a rejected draft).
    pub pending_token: Option<u32>,
    /// Whether repetition/presence/frequency penalties are active on this lane.
    pub penalties_active: bool,
    /// Cumulative block-chain digests for whole pages `0..floor(consumed_tokens / page_tokens)`.
    pub block_digests: Vec<BlockDigest>,
    /// Owner rank's physical KV page IDs (`ceil(consumed_tokens / page_tokens)` entries).
    pub page_ids: Vec<u32>,
}

/// Phase-2a intra-rank continuation slot relocation needed when two wide ranks
/// used the same physical `owner_slot`.
///
/// Ordering invariant: every `LocalSlotMove` MUST complete and synchronize on
/// its rank (Phase 2a) **before** any [`PeerStateCopy`] executes (Phase 2b).
/// Because Pass 1 keeps every initial `owner_slot` in `assigned_slots`, every
/// `to_slot` is strictly disjoint from all lanes' initial `owner_slot`s; Phase
/// 2a moves can therefore execute in any order on each rank without clobbering
/// another live lane, evacuating `from_slot` so Phase 2b peer writes targeting
/// `dst_slot == from_slot` never race with outgoing reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalSlotMove {
    pub rank: usize,
    pub lane_id: u64,
    pub from_slot: usize,
    pub to_slot: usize,
    pub state_bytes: usize,
    pub histogram_bytes: usize,
}

/// One stream-ordered `cuMemcpyPeerAsync` KV page transfer.
///
/// The wiring allocates a fresh physical page on `dst_rank`, copies `bytes`
/// from `(src_rank, src_page_id)` into it, and binds the allocated physical
/// page ID into `page_tables[narrow_slot][block_index]` before launching the
/// flipped narrow graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerPageCopy {
    pub lane_id: u64,
    pub src_rank: usize,
    pub dst_rank: usize,
    pub block_index: usize,
    pub src_page_id: u32,
    pub bytes: usize,
}

/// One resident whole KV block already cached on `dst_rank` that skips P2P
/// copying and fresh page allocation.
///
/// Wiring invariant: a digest may only be supplied in `peer_cached_blocks[dst_rank]`
/// if `dst_rank` holds a resident physical page for `block_digest` in its local
/// `SessionCache` / `PagePool` that the wiring pins before Phase 1 starts (and
/// unpins cleanly on `AbortNarrowMirror`). Before launching the flipped narrow
/// graph, `dst_rank` MUST bind that pinned resident physical page ID into
/// `page_tables[narrow_slot][block_index]` so the narrow graph reads the cached
/// KV page rather than an unbound slot entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCachedPageBind {
    pub lane_id: u64,
    pub dst_rank: usize,
    pub block_index: usize,
    pub block_digest: BlockDigest,
}

/// One Phase-2b flip-boundary `cuMemcpyPeerAsync` continuation state (+ optional
/// histogram) transfer.
///
/// Ordering invariant: executes **after** the Phase-2a [`LocalSlotMove`]
/// barrier. `src_slot` is the post-move slot on `src_rank` (always equal to
/// `dst_slot == narrow_slot`). Because every colliding lane evacuated its old
/// `owner_slot` in Phase 2a, the Phase-2b read set `{(src_rank, src_slot)}` and
/// write set `{(dst_rank, dst_slot)}` are strictly disjoint and all writes are
/// pairwise disjoint, so all Phase-2b copies are race-free in any order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerStateCopy {
    pub lane_id: u64,
    pub src_rank: usize,
    pub dst_rank: usize,
    /// Post-Phase-2a source slot on `src_rank` (equals `dst_slot == narrow_slot`).
    pub src_slot: usize,
    /// Destination slot on `dst_rank` (equals `narrow_slot`).
    pub dst_slot: usize,
    pub state_bytes: usize,
    pub histogram_bytes: usize,
}

/// Host-staged decode cursor propagated identically to all `W` ranks at the narrow flip boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NarrowLaneCursor {
    pub lane_id: u64,
    pub owner_rank: usize,
    pub narrow_slot: usize,
    pub consumed_tokens: usize,
    pub pending_token: Option<u32>,
}

/// Phase-2c rank-local batched `restore*` sampler-slot hydration record.
///
/// Copying `state_pool[slot]` and KV pages alone does not populate the GPU's
/// internal per-slot sampler tables (`row_generations`, `admission_seed_bits`,
/// `admission_parameters`, `admission_top_k`, `admission_max_new_tokens`,
/// `admission_eos_*`, `admission_grammar_enabled`, and active penalty counts),
/// which are written exclusively by `_admission_copy` / `_admission_finish`
/// inside the rank-local `init*` / `restore*` graphs.
///
/// Every rank — all `W - 1` peer ranks (`rank != owner_rank`) AND `owner_rank`
/// itself (both Phase-2a relocated slots and in-place slots) — therefore
/// executes rank-local `restore*` (~15 µs, `runtime=None`, already exported in
/// ABI-6 packages) from its conflict-free Phase-2a/2b transfer snapshot row at
/// Phase 2c before launching the first `narrow-*` graph. Running `restore*` on
/// in-place owner slots as well resets device `generated = 0` and aligns
/// per-slot Philox RNG counters identically across all `W` ranks so sampling
/// with `temperature > 0` never diverges between `owner_rank` and peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerRestoreSlot {
    pub rank: usize,
    pub lane_id: u64,
    pub narrow_slot: usize,
    pub consumed_tokens: usize,
    /// `true` when this slot is on `owner_rank` and moved from a colliding
    /// `owner_slot` in Phase 2a; `false` for an in-place owner slot or a
    /// newly mirrored peer rank.
    pub relocated_owner: bool,
}

/// Complete two-phase `Wide -> Narrow` mirror plan.
///
/// Execution order required by the runtime wiring:
/// 1. **Phase 1 (overlapped behind live DP4 decode):** pin every resident block
///    named in `phase1_cached_page_binds` in each peer's `SessionCache` so LRU
///    eviction cannot reclaim it, and execute `phase1_page_copies` into newly
///    allocated peer KV pages.
/// 2. **Phase 2a (quiesced flip boundary, intra-rank D2D + cross-rank barrier):**
///    execute `local_slot_moves` on each rank to evacuate colliding `owner_slot`s
///    into unused `to_slot`s (both continuation row and active penalty histogram),
///    then synchronize before Phase 2b.
/// 3. **Phase 2b (quiesced flip boundary, inter-rank P2P):** execute
///    `phase2_tail_page_copies` and `phase2_state_copies` (which read from the
///    post-2a `src_slot == dst_slot == narrow_slot`), and bind every logical block
///    from `phase1_cached_page_binds ∪ phase1_page_copies ∪ phase2_tail_page_copies`
///    into `page_tables[narrow_slot]` on each peer.
/// 4. **Phase 2c (quiesced flip boundary, rank-local `restore*` + cursors):**
///    run one batched rank-local `restore*` covering `phase2_sampler_restores`
///    to initialize GPU sampler slot tables (`row_generations`, sampling params,
///    remaining budget, EOS/grammar flags, and penalty counts), then stage
///    `cursors` (`request_pending_token` / `consumed_tokens`) identically on all
///    `W` ranks.
///
/// `phase2_total_bytes`, `phase2_bottleneck_bytes`, and `phase2_estimated_us`
/// price the inter-rank PCIe P2P traffic; intra-rank Phase-2a HBM D2D moves run
/// at local HBM bandwidth (~1–2 µs per row) and Phase-2c rank-local `restore*`
/// adds ~15 µs per rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WideToNarrowPlan {
    pub cursors: Vec<NarrowLaneCursor>,
    /// Phase-2a intra-rank slot relocations (MUST finish before `phase2_state_copies`).
    pub local_slot_moves: Vec<LocalSlotMove>,
    /// Resident whole KV blocks already cached on peer ranks that skip P2P copy
    /// and page allocation, but MUST be pinned and bound into `page_tables[narrow_slot]`.
    pub phase1_cached_page_binds: Vec<PeerCachedPageBind>,
    /// Overlapped background copies of immutable whole KV pages (runs behind live DP4 decode).
    pub phase1_page_copies: Vec<PeerPageCopy>,
    /// Content-addressed block digests aligned 1:1 with `phase1_page_copies`,
    /// allowing clean `AbortPhase1Mirror` handlers to harvest already-completed
    /// whole VRAM blocks into `DualModePeerBlockCache` for zero-byte reuse.
    pub phase1_page_copy_digests: Vec<BlockDigest>,
    /// Quiesced Phase-2b copies of 0–1 mutable tail page per lane.
    pub phase2_tail_page_copies: Vec<PeerPageCopy>,
    /// Quiesced Phase-2b copies of live continuation rows + optional penalty histograms
    /// (reads post-2a `src_slot == dst_slot == narrow_slot`).
    pub phase2_state_copies: Vec<PeerStateCopy>,
    /// Quiesced Phase-2c rank-local `restore*` sampler-slot hydrations required on
    /// every rank (`owner_rank` — both relocated and in-place — plus all `W - 1`
    /// peers) so sampler tables and Philox RNG counters enter Narrow mode aligned.
    pub phase2_sampler_restores: Vec<SamplerRestoreSlot>,
    /// Whole pages skipped on peer ranks because the exact block digest was already cached locally
    /// (equals `phase1_cached_page_binds.len()`).
    pub prefix_reused_pages: usize,
    /// Additional KV pages allocated on each rank to hold mirrored lanes.
    pub peer_pages_allocated: Vec<usize>,
    pub phase1_total_bytes: u64,
    pub phase1_bottleneck_bytes: u64,
    pub phase1_estimated_us: u64,
    pub phase2_total_bytes: u64,
    pub phase2_bottleneck_bytes: u64,
    pub phase2_estimated_us: u64,
}

/// Plan a deterministic, prefix-deduped, two-phase `Wide -> Narrow` mirror across `world_size` ranks.
///
/// Callers MUST ensure every block digest in `peer_cached_blocks[r]` corresponds
/// to a resident physical page in rank `r`'s `SessionCache` that is pinned before
/// Phase 1 and bound into `page_tables[narrow_slot][block_index]` before narrow
/// execution (recorded explicitly in [`WideToNarrowPlan::phase1_cached_page_binds`]).
///
/// Fails closed with [`DualModeError::PeerKvExhausted`] if any peer rank lacks free pages for
/// its uncached portion of the active fleet.
pub fn plan_wide_to_narrow<S>(
    lanes: &[WideLaneSnapshot],
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    rank_slot_capacity: usize,
    geometry: TransferGeometry,
) -> Result<WideToNarrowPlan, DualModeError>
where
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    if world_size < 2 {
        return Err(DualModeError::InvalidWorldSize(world_size));
    }
    geometry.validate()?;
    if peer_cached_blocks.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: peer_cached_blocks.len(),
            world_size,
        });
    }
    if rank_free_pages.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: rank_free_pages.len(),
            world_size,
        });
    }
    if lanes.len() > rank_slot_capacity {
        return Err(DualModeError::NarrowSlotCapacityExceeded {
            lanes: lanes.len(),
            capacity: rank_slot_capacity,
        });
    }

    let n = lanes.len();
    let dense_rank_slots = world_size.checked_mul(rank_slot_capacity);
    let mut seen_ids = LaneIdSet::with_capacity(n);
    let mut seen_rank_slots = DenseSlotIndex::new(dense_rank_slots);
    let mut tail_lanes = 0usize;
    let mut total_whole_pages = 0usize;
    let mut already_sorted = true;
    let mut prev_sort_key = (0usize, 0usize, 0u64);
    for (idx, lane) in lanes.iter().enumerate() {
        if !seen_ids.insert(lane.lane_id) {
            return Err(DualModeError::DuplicateLane(lane.lane_id));
        }
        if lane.owner_rank >= world_size {
            return Err(DualModeError::InvalidOwnerRank {
                lane_id: lane.lane_id,
                owner_rank: lane.owner_rank,
                world_size,
            });
        }
        if lane.owner_slot >= rank_slot_capacity {
            return Err(DualModeError::InvalidSlot {
                lane_id: lane.lane_id,
                slot: lane.owner_slot,
                capacity: rank_slot_capacity,
            });
        }
        if dense_rank_slots.is_some() {
            let rank_slot_key = lane.owner_rank * rank_slot_capacity + lane.owner_slot;
            if let Some(first_idx) = seen_rank_slots.insert(rank_slot_key, idx) {
                return Err(DualModeError::DuplicateOwnerSlot {
                    rank: lane.owner_rank,
                    slot: lane.owner_slot,
                    first_lane_id: lanes[first_idx].lane_id,
                    second_lane_id: lane.lane_id,
                });
            }
        } else if let Some(first) = lanes[..idx]
            .iter()
            .find(|prev| prev.owner_rank == lane.owner_rank && prev.owner_slot == lane.owner_slot)
        {
            return Err(DualModeError::DuplicateOwnerSlot {
                rank: lane.owner_rank,
                slot: lane.owner_slot,
                first_lane_id: first.lane_id,
                second_lane_id: lane.lane_id,
            });
        }
        let expected_pages = lane.consumed_tokens.div_ceil(geometry.page_tokens);
        let expected_blocks = lane.consumed_tokens / geometry.page_tokens;
        if lane.page_ids.len() != expected_pages || lane.block_digests.len() != expected_blocks {
            return Err(DualModeError::InconsistentLanePages {
                lane_id: lane.lane_id,
                consumed_tokens: lane.consumed_tokens,
                expected_pages,
                actual_pages: lane.page_ids.len(),
                expected_blocks,
                actual_blocks: lane.block_digests.len(),
            });
        }
        total_whole_pages += expected_blocks;
        if expected_pages > expected_blocks {
            tail_lanes += 1;
        }
        let sort_key = (lane.owner_rank, lane.owner_slot, lane.lane_id);
        if idx > 0 && prev_sort_key > sort_key {
            already_sorted = false;
        }
        prev_sort_key = sort_key;
    }

    // Deterministic order for slot assignment: lowest owner_rank, lowest owner_slot, lowest lane_id.
    let mut order: Vec<usize> = (0..n).collect();
    if !already_sorted {
        order.sort_unstable_by_key(|&i| {
            (lanes[i].owner_rank, lanes[i].owner_slot, lanes[i].lane_id)
        });
    }

    // Because `n <= rank_slot_capacity`, by the pigeonhole principle every colliding lane in
    // Pass 2 is guaranteed to find a free slot strictly inside `0..n`. Tracking `0..n` in a
    // stack-backed `SlotBitset` (and spilling only `owner_slot >= n` into an optional set)
    // avoids allocating proportional to `rank_slot_capacity` while preserving exact order.
    let mut assigned_low = SlotBitset::new(n);
    let mut assigned_high: Option<BTreeSet<usize>> = None;
    let mut narrow_slot_for = vec![usize::MAX; n];
    let mut pass1_kept = 0usize;

    // Pass 1: keep one lane per occupied `owner_slot` in place (zero local state move).
    // After Pass 1, every slot left unset in `assigned_low` is strictly disjoint from every
    // lane's initial `owner_slot`.
    for &idx in &order {
        let slot = lanes[idx].owner_slot;
        let newly_claimed = if slot < n {
            assigned_low.insert(slot)
        } else {
            assigned_high.get_or_insert_with(BTreeSet::new).insert(slot)
        };
        if newly_claimed {
            narrow_slot_for[idx] = slot;
            pass1_kept += 1;
        }
    }

    #[cfg(debug_assertions)]
    let original_low = assigned_low.clone();

    // Pass 2 (Phase 2a): assign each colliding lane the smallest fresh slot outside
    // `assigned_low` using an `O(1)`-amortized monotonic `trailing_zeros` cursor.
    let colliding = n - pass1_kept;
    let mut local_slot_moves = Vec::with_capacity(colliding);
    if colliding > 0 {
        let mut next_free_word = 0usize;
        for &idx in &order {
            if narrow_slot_for[idx] != usize::MAX {
                continue;
            }
            let (chosen, word_idx) = assigned_low
                .find_first_unset_from(next_free_word, n)
                .ok_or(DualModeError::NarrowSlotCapacityExceeded {
                    lanes: n,
                    capacity: rank_slot_capacity,
                })?;
            next_free_word = word_idx;
            #[cfg(debug_assertions)]
            debug_assert!(!original_low.contains(chosen));
            assigned_low.insert(chosen);
            narrow_slot_for[idx] = chosen;
            let lane = &lanes[idx];
            let hist_bytes = if lane.penalties_active {
                geometry.histogram_bytes
            } else {
                0
            };
            local_slot_moves.push(LocalSlotMove {
                rank: lane.owner_rank,
                lane_id: lane.lane_id,
                from_slot: lane.owner_slot,
                to_slot: chosen,
                state_bytes: geometry.state_row_bytes,
                histogram_bytes: hist_bytes,
            });
        }
    }

    let peer_sets: Vec<&BTreeSet<BlockDigest>> =
        peer_cached_blocks.iter().map(|s| s.borrow()).collect();
    let all_peer_caches_empty = peer_sets.iter().all(|s| s.is_empty());
    let peer_count = world_size - 1;
    let total_peer_lanes = n.saturating_mul(peer_count);

    let mut cursors = Vec::with_capacity(n);
    let mut phase1_cached_page_binds = Vec::new();
    let mut phase1_page_copies = if all_peer_caches_empty {
        Vec::with_capacity(total_whole_pages.saturating_mul(peer_count))
    } else {
        Vec::new()
    };
    let mut phase1_page_copy_digests = if all_peer_caches_empty {
        Vec::with_capacity(total_whole_pages.saturating_mul(peer_count))
    } else {
        Vec::new()
    };
    let mut phase2_tail_page_copies = Vec::with_capacity(tail_lanes.saturating_mul(peer_count));
    let mut phase2_state_copies = Vec::with_capacity(total_peer_lanes);
    let mut phase2_sampler_restores = Vec::with_capacity(n.saturating_mul(world_size));
    let mut prefix_reused_pages = 0usize;
    let mut peer_pages_allocated = vec![0usize; world_size];
    let mut phase1_tx = RankBytes::new(world_size);
    let mut phase1_rx = RankBytes::new(world_size);
    let mut phase2_tx = RankBytes::new(world_size);
    let mut phase2_rx = RankBytes::new(world_size);
    let mut phase1_total_bytes = 0u64;
    let mut phase2_total_bytes = 0u64;
    let page_bytes_u64 = geometry.page_bytes as u64;

    for &idx in &order {
        let lane = &lanes[idx];
        let narrow_slot = narrow_slot_for[idx];
        debug_assert_ne!(narrow_slot, usize::MAX);
        cursors.push(NarrowLaneCursor {
            lane_id: lane.lane_id,
            owner_rank: lane.owner_rank,
            narrow_slot,
            consumed_tokens: lane.consumed_tokens,
            pending_token: lane.pending_token,
        });
        phase2_sampler_restores.push(SamplerRestoreSlot {
            rank: lane.owner_rank,
            lane_id: lane.lane_id,
            narrow_slot,
            consumed_tokens: lane.consumed_tokens,
            relocated_owner: narrow_slot != lane.owner_slot,
        });

        let whole_pages = lane.consumed_tokens / geometry.page_tokens;
        let has_tail_page = !lane.consumed_tokens.is_multiple_of(geometry.page_tokens);
        let hist_bytes = if lane.penalties_active {
            geometry.histogram_bytes
        } else {
            0
        };
        let state_b = (geometry.state_row_bytes + hist_bytes) as u64;
        let owner_rank = lane.owner_rank;

        for (dst_rank, &peer_set) in peer_sets.iter().enumerate() {
            if dst_rank == owner_rank {
                continue;
            }
            let copied_whole = if peer_set.is_empty() {
                for block_index in 0..whole_pages {
                    phase1_page_copies.push(PeerPageCopy {
                        lane_id: lane.lane_id,
                        src_rank: owner_rank,
                        dst_rank,
                        block_index,
                        src_page_id: lane.page_ids[block_index],
                        bytes: geometry.page_bytes,
                    });
                    phase1_page_copy_digests.push(lane.block_digests[block_index]);
                }
                whole_pages
            } else {
                let mut copied = 0usize;
                for block_index in 0..whole_pages {
                    let block_digest = lane.block_digests[block_index];
                    if peer_set.contains(&block_digest) {
                        phase1_cached_page_binds.push(PeerCachedPageBind {
                            lane_id: lane.lane_id,
                            dst_rank,
                            block_index,
                            block_digest,
                        });
                        prefix_reused_pages += 1;
                        continue;
                    }
                    phase1_page_copies.push(PeerPageCopy {
                        lane_id: lane.lane_id,
                        src_rank: owner_rank,
                        dst_rank,
                        block_index,
                        src_page_id: lane.page_ids[block_index],
                        bytes: geometry.page_bytes,
                    });
                    phase1_page_copy_digests.push(block_digest);
                    copied += 1;
                }
                copied
            };
            if copied_whole > 0 {
                peer_pages_allocated[dst_rank] += copied_whole;
                let copied_b = (copied_whole as u64) * page_bytes_u64;
                phase1_tx.as_mut_slice()[owner_rank] += copied_b;
                phase1_rx.as_mut_slice()[dst_rank] += copied_b;
                phase1_total_bytes += copied_b;
            }

            if has_tail_page {
                phase2_tail_page_copies.push(PeerPageCopy {
                    lane_id: lane.lane_id,
                    src_rank: owner_rank,
                    dst_rank,
                    block_index: whole_pages,
                    src_page_id: lane.page_ids[whole_pages],
                    bytes: geometry.page_bytes,
                });
                peer_pages_allocated[dst_rank] += 1;
                phase2_tx.as_mut_slice()[owner_rank] += page_bytes_u64;
                phase2_rx.as_mut_slice()[dst_rank] += page_bytes_u64;
                phase2_total_bytes += page_bytes_u64;
            }

            // Phase 2b executes after the Phase-2a `local_slot_moves` barrier, so
            // every lane already resides at `narrow_slot` on its `owner_rank`.
            phase2_state_copies.push(PeerStateCopy {
                lane_id: lane.lane_id,
                src_rank: owner_rank,
                dst_rank,
                src_slot: narrow_slot,
                dst_slot: narrow_slot,
                state_bytes: geometry.state_row_bytes,
                histogram_bytes: hist_bytes,
            });
            phase2_sampler_restores.push(SamplerRestoreSlot {
                rank: dst_rank,
                lane_id: lane.lane_id,
                narrow_slot,
                consumed_tokens: lane.consumed_tokens,
                relocated_owner: false,
            });
            phase2_tx.as_mut_slice()[owner_rank] += state_b;
            phase2_rx.as_mut_slice()[dst_rank] += state_b;
            phase2_total_bytes += state_b;
        }
    }

    for (rank, (&needed, &available)) in peer_pages_allocated
        .iter()
        .zip(rank_free_pages.iter())
        .enumerate()
    {
        if needed > available {
            return Err(DualModeError::PeerKvExhausted {
                rank,
                needed,
                available,
            });
        }
    }

    let phase1_bottleneck_bytes = phase1_tx
        .as_slice()
        .iter()
        .chain(phase1_rx.as_slice().iter())
        .copied()
        .max()
        .unwrap_or(0);
    let phase2_bottleneck_bytes = phase2_tx
        .as_slice()
        .iter()
        .chain(phase2_rx.as_slice().iter())
        .copied()
        .max()
        .unwrap_or(0);

    Ok(WideToNarrowPlan {
        cursors,
        local_slot_moves,
        phase1_cached_page_binds,
        phase1_page_copies,
        phase1_page_copy_digests,
        phase2_tail_page_copies,
        phase2_state_copies,
        phase2_sampler_restores,
        prefix_reused_pages,
        peer_pages_allocated,
        phase1_total_bytes,
        phase1_bottleneck_bytes,
        phase1_estimated_us: geometry.bytes_to_us(phase1_bottleneck_bytes),
        phase2_total_bytes,
        phase2_bottleneck_bytes,
        phase2_estimated_us: geometry.bytes_to_us(phase2_bottleneck_bytes),
    })
}

/// One parked `SessionCache` checkpoint resident on a single rank (e.g. parked during a Wide burst).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedCheckpoint {
    pub checkpoint_id: u64,
    pub owner_rank: usize,
    pub parked_tokens: usize,
    pub block_digests: Vec<BlockDigest>,
    /// Exact partial-tail token IDs (`0..page_tokens`) past the last whole
    /// block for non-page-aligned `--exact-continue` and `--reply-continue`
    /// checkpoints whose partial tail KV page is sealed inside `snapshot_row`.
    /// Empty for whole-page-aligned checkpoints.
    pub tail_tokens: Vec<u32>,
    pub page_ids: Vec<u32>,
    pub has_snapshot_row: bool,
}

/// Incremental P2P hydration plan to promote a single-rank parked checkpoint onto all `W` ranks
/// when a returning turn arrives in [`ExecutionMode::Narrow`].
///
/// Just like [`WideToNarrowPlan`], every block in `0..hit_blocks` on each peer rank
/// appears in either `cached_page_binds` (pin the resident `SessionCache` page and
/// bind its physical page ID into the hydrated narrow lane's `page_tables`) or
/// `page_copies` (allocate a fresh peer page, copy via `cuMemcpyPeerAsync`, and bind).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointHydrationPlan {
    pub checkpoint_id: u64,
    pub source_rank: usize,
    pub hit_blocks: usize,
    pub hit_tokens: usize,
    pub cached_page_binds: Vec<PeerCachedPageBind>,
    pub page_copies: Vec<PeerPageCopy>,
    pub snapshot_copies: usize,
    pub prefix_reused_pages: usize,
    pub total_bytes: u64,
    pub bottleneck_bytes: u64,
    pub estimated_us: u64,
}

/// Search parked checkpoints across all `world_size` ranks for the longest exact prefix hit and
/// plan minimal P2P hydration onto the `W - 1` peer ranks.
///
/// Honors `session_cache`'s exactness cap: a match must leave at least one suffix token after
/// the reused prefix, so an exact page-multiple prompt caps hits at `prompt_blocks.len() - 1`.
/// Callers MUST pin every block in `peer_cached_blocks` before hydrating and bind the
/// resident physical page IDs listed in [`CheckpointHydrationPlan::cached_page_binds`] into
/// the returning request's narrow `page_tables` row before launching.
pub fn plan_checkpoint_hydration<C, S>(
    prompt_blocks: &[BlockDigest],
    prompt_tokens: usize,
    checkpoints: &[C],
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    geometry: TransferGeometry,
) -> Result<Option<CheckpointHydrationPlan>, DualModeError>
where
    C: std::borrow::Borrow<ParkedCheckpoint>,
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    plan_checkpoint_hydration_exact(
        prompt_blocks,
        prompt_tokens,
        None,
        checkpoints,
        world_size,
        peer_cached_blocks,
        rank_free_pages,
        geometry,
    )
}

/// Like [`plan_checkpoint_hydration`], additionally verifying exact partial-tail
/// tokens when `prompt_token_ids` is provided so non-page-aligned
/// `--exact-continue` and `--reply-continue` checkpoints hydrate across ranks
/// (reserving `+1` fresh tail page on each peer for `restore*` unpacking).
#[allow(clippy::too_many_arguments)]
pub fn plan_checkpoint_hydration_exact<C, S>(
    prompt_blocks: &[BlockDigest],
    prompt_tokens: usize,
    prompt_token_ids: Option<&[u32]>,
    checkpoints: &[C],
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    geometry: TransferGeometry,
) -> Result<Option<CheckpointHydrationPlan>, DualModeError>
where
    C: std::borrow::Borrow<ParkedCheckpoint>,
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    plan_checkpoint_hydration_exact_with_full_hit(
        prompt_blocks,
        prompt_tokens,
        prompt_token_ids,
        checkpoints,
        world_size,
        peer_cached_blocks,
        rank_free_pages,
        geometry,
        false,
    )
}

/// Validate world-level inputs shared by slice-based and indexed checkpoint
/// hydration lookups.
pub(crate) fn validate_hydration_inputs<S>(
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    geometry: TransferGeometry,
) -> Result<(), DualModeError> {
    if world_size < 2 {
        return Err(DualModeError::InvalidWorldSize(world_size));
    }
    geometry.validate()?;
    if peer_cached_blocks.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: peer_cached_blocks.len(),
            world_size,
        });
    }
    if rank_free_pages.len() != world_size {
        return Err(DualModeError::WorldVectorMismatch {
            actual: rank_free_pages.len(),
            world_size,
        });
    }
    Ok(())
}

/// Validate one [`ParkedCheckpoint`] against `(world_size, page_tokens)`.
pub(crate) fn validate_parked_checkpoint(
    cp: &ParkedCheckpoint,
    world_size: usize,
    page_tokens: usize,
) -> Result<(), DualModeError> {
    if cp.owner_rank >= world_size {
        return Err(DualModeError::InvalidOwnerRank {
            lane_id: cp.checkpoint_id,
            owner_rank: cp.owner_rank,
            world_size,
        });
    }
    let expected_blocks = cp.parked_tokens / page_tokens;
    let expected_tail = cp.parked_tokens % page_tokens;
    let expected_pages = cp.parked_tokens.div_ceil(page_tokens);
    let pages_ok = if expected_tail > 0 && cp.has_snapshot_row {
        // `--exact-continue` / `--reply-continue` entries store only whole
        // pages (`expected_blocks`) while packing the partial tail page inside
        // their snapshot row; also accept `expected_pages` if provided.
        cp.page_ids.len() == expected_blocks || cp.page_ids.len() == expected_pages
    } else {
        cp.page_ids.len() == expected_pages
    };
    let tail_ok = if expected_tail > 0 && cp.has_snapshot_row {
        cp.tail_tokens.len() == expected_tail
    } else {
        cp.tail_tokens.is_empty()
    };
    if cp.block_digests.len() != expected_blocks || !pages_ok || !tail_ok {
        return Err(DualModeError::InconsistentLanePages {
            lane_id: cp.checkpoint_id,
            consumed_tokens: cp.parked_tokens,
            expected_pages,
            actual_pages: cp.page_ids.len(),
            expected_blocks,
            actual_blocks: cp.block_digests.len(),
        });
    }
    Ok(())
}

/// Evaluate whether a pre-validated [`ParkedCheckpoint`] matches the live prompt
/// and can tie or beat `cur_best_tokens`, returning `Some((hit_blocks, hit_tokens))`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn match_parked_checkpoint(
    cp: &ParkedCheckpoint,
    prompt_blocks: &[BlockDigest],
    prompt_tokens: usize,
    prompt_token_ids: Option<&[u32]>,
    max_hit_blocks: usize,
    page_tokens: usize,
    allow_exact_resume: bool,
    cur_best_tokens: usize,
) -> Option<(usize, usize)> {
    if cp.has_snapshot_row {
        // A checkpoint carrying a sealed SWA/DSpark `snapshot_row` can only
        // be restored at the exact token position where `snapshot*` sealed
        // it (`0 < cp.parked_tokens < prompt_tokens`); never truncate a
        // snapshot row or mismatch its partial tail tokens.
        let exceeds_prompt = if allow_exact_resume {
            cp.parked_tokens > prompt_tokens
        } else {
            cp.parked_tokens >= prompt_tokens
        };
        if cp.parked_tokens == 0 || exceeds_prompt || cp.parked_tokens < cur_best_tokens {
            return None;
        }
        let expected_blocks = cp.parked_tokens / page_tokens;
        let expected_tail = cp.parked_tokens % page_tokens;
        if prompt_blocks.len() < expected_blocks {
            return None;
        }
        // Reject mismatches on the unique partial tail and final whole block
        // BEFORE scanning a long shared system+tools prefix (`0..expected_blocks - 1`).
        if expected_tail > 0 {
            let ids = prompt_token_ids?;
            let tail_start = expected_blocks.saturating_mul(page_tokens);
            if ids.len() < cp.parked_tokens
                || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
            {
                return None;
            }
        }
        if expected_blocks > 0
            && (prompt_blocks[expected_blocks - 1] != cp.block_digests[expected_blocks - 1]
                || prompt_blocks[..expected_blocks - 1] != cp.block_digests[..expected_blocks - 1])
        {
            return None;
        }
        Some((expected_blocks, cp.parked_tokens))
    } else {
        if max_hit_blocks == 0 {
            return None;
        }
        let min_needed_blocks = cur_best_tokens.div_ceil(page_tokens);
        let upper = max_hit_blocks.min(cp.block_digests.len());
        if upper < min_needed_blocks {
            return None;
        }
        if min_needed_blocks > 0
            && prompt_blocks[min_needed_blocks - 1] != cp.block_digests[min_needed_blocks - 1]
        {
            return None;
        }
        let matched = prompt_blocks[..upper]
            .iter()
            .zip(cp.block_digests[..upper].iter())
            .take_while(|(a, b)| a == b)
            .count();
        if matched == 0 || matched < min_needed_blocks {
            return None;
        }
        Some((matched, matched.saturating_mul(page_tokens)))
    }
}

/// Cached per-rank missing-block counts for breaking equal-`hit_tokens` ties
/// across distinct owner ranks without rescanning `peer_cached_blocks`.
pub(crate) struct HydrationTieCache {
    hit_blocks: usize,
    missing_per_rank: Vec<usize>,
    total_missing: usize,
}

/// Strict total-order comparator between `best` and a newly matched candidate
/// `(cp, hit_blocks, hit_tokens)`: prefers longer `hit_tokens`, fewer missing
/// peer blocks, lower `owner_rank`, and lower `checkpoint_id`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn checkpoint_beats_current<S>(
    best: Option<(&ParkedCheckpoint, usize, usize)>,
    cp: &ParkedCheckpoint,
    hit_blocks: usize,
    hit_tokens: usize,
    prompt_blocks: &[BlockDigest],
    world_size: usize,
    peer_cached_blocks: &[S],
    cached_missing: &mut Option<HydrationTieCache>,
) -> bool
where
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    match best {
        None => true,
        Some((_, _, cur_tokens)) if hit_tokens > cur_tokens => true,
        Some((_, _, cur_tokens)) if hit_tokens < cur_tokens => false,
        Some((cur_cp, _, _)) if cp.owner_rank == cur_cp.owner_rank => {
            // Identical matched prefix and identical owner rank implies
            // identical `missing_across_peers`; break tie directly on ID.
            cp.checkpoint_id < cur_cp.checkpoint_id
        }
        Some((cur_cp, _, _)) => {
            let cache = match cached_missing {
                Some(entry) if entry.hit_blocks == hit_blocks => entry,
                _ => {
                    let per_rank: Vec<usize> = (0..world_size)
                        .map(|r| {
                            let peer_set = peer_cached_blocks[r].borrow();
                            prompt_blocks[..hit_blocks]
                                .iter()
                                .filter(|d| !peer_set.contains(*d))
                                .count()
                        })
                        .collect();
                    let total: usize = per_rank.iter().sum();
                    cached_missing.insert(HydrationTieCache {
                        hit_blocks,
                        missing_per_rank: per_rank,
                        total_missing: total,
                    })
                }
            };
            let missing_across_peers = cache.total_missing - cache.missing_per_rank[cp.owner_rank];
            let cur_missing = cache.total_missing - cache.missing_per_rank[cur_cp.owner_rank];
            missing_across_peers < cur_missing
                || (missing_across_peers == cur_missing
                    && (cp.owner_rank, cp.checkpoint_id)
                        < (cur_cp.owner_rank, cur_cp.checkpoint_id))
        }
    }
}

/// Materialize the P2P copy and local cache-bind plan for the winning
/// `(cp, hit_blocks, hit_tokens)` checkpoint.
pub(crate) fn build_checkpoint_hydration_plan<S>(
    cp: &ParkedCheckpoint,
    hit_blocks: usize,
    hit_tokens: usize,
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    geometry: TransferGeometry,
) -> Result<CheckpointHydrationPlan, DualModeError>
where
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    let needs_tail_page = hit_tokens > hit_blocks.saturating_mul(geometry.page_tokens);

    let mut cached_page_binds = Vec::new();
    let mut page_copies = Vec::new();
    let mut prefix_reused_pages = 0usize;
    let mut peer_needed = vec![0usize; world_size];
    let mut total_tx = 0u64;
    let mut rx_per_peer = vec![0u64; world_size];
    let mut snapshot_copies = 0usize;

    for dst_rank in 0..world_size {
        if dst_rank == cp.owner_rank {
            continue;
        }
        let peer_set = peer_cached_blocks[dst_rank].borrow();
        for block_index in 0..hit_blocks {
            let block_digest = cp.block_digests[block_index];
            if peer_set.contains(&block_digest) {
                cached_page_binds.push(PeerCachedPageBind {
                    lane_id: cp.checkpoint_id,
                    dst_rank,
                    block_index,
                    block_digest,
                });
                prefix_reused_pages += 1;
                continue;
            }
            page_copies.push(PeerPageCopy {
                lane_id: cp.checkpoint_id,
                src_rank: cp.owner_rank,
                dst_rank,
                block_index,
                src_page_id: cp.page_ids[block_index],
                bytes: geometry.page_bytes,
            });
            peer_needed[dst_rank] += 1;
            let b = geometry.page_bytes as u64;
            total_tx += b;
            rx_per_peer[dst_rank] += b;
        }
        if needs_tail_page {
            // `restore*` unpacks the partial tail KV page from `snapshot_row`
            // into one freshly leased page on each peer rank.
            peer_needed[dst_rank] += 1;
        }
        if cp.has_snapshot_row {
            snapshot_copies += 1;
            let b = geometry.state_row_bytes as u64;
            total_tx += b;
            rx_per_peer[dst_rank] += b;
        }
    }

    for (rank, (&needed, &available)) in peer_needed.iter().zip(rank_free_pages.iter()).enumerate()
    {
        if needed > available {
            return Err(DualModeError::PeerKvExhausted {
                rank,
                needed,
                available,
            });
        }
    }

    let max_rx = rx_per_peer.into_iter().max().unwrap_or(0);
    let bottleneck_bytes = total_tx.max(max_rx);
    Ok(CheckpointHydrationPlan {
        checkpoint_id: cp.checkpoint_id,
        source_rank: cp.owner_rank,
        hit_blocks,
        hit_tokens,
        cached_page_binds,
        page_copies,
        snapshot_copies,
        prefix_reused_pages,
        total_bytes: total_tx,
        bottleneck_bytes,
        estimated_us: geometry.bytes_to_us(bottleneck_bytes),
    })
}

/// Like [`plan_checkpoint_hydration_exact`], optionally admitting exact
/// full-prompt snapshot hits (`cp.parked_tokens == prompt_tokens`) when
/// `allow_exact_resume` is true (packages declaring `narrow-resume*`).
#[allow(clippy::too_many_arguments)]
pub fn plan_checkpoint_hydration_exact_with_full_hit<C, S>(
    prompt_blocks: &[BlockDigest],
    prompt_tokens: usize,
    prompt_token_ids: Option<&[u32]>,
    checkpoints: &[C],
    world_size: usize,
    peer_cached_blocks: &[S],
    rank_free_pages: &[usize],
    geometry: TransferGeometry,
    allow_exact_resume: bool,
) -> Result<Option<CheckpointHydrationPlan>, DualModeError>
where
    C: std::borrow::Borrow<ParkedCheckpoint>,
    S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
{
    validate_hydration_inputs(world_size, peer_cached_blocks, rank_free_pages, geometry)?;
    if prompt_tokens == 0 || (prompt_blocks.is_empty() && prompt_token_ids.is_none()) {
        return Ok(None);
    }

    let max_hit_blocks = if prompt_tokens.is_multiple_of(geometry.page_tokens) {
        prompt_blocks.len().saturating_sub(1)
    } else {
        prompt_blocks.len()
    };

    // Best candidate: `(cp, hit_blocks, hit_tokens)`. Peer-missing counts are
    // computed lazily and cached once per `hit_blocks` across all tied
    // candidates (every candidate tying `hit_tokens` shares the exact prefix
    // `prompt_blocks[..hit_blocks]`, so `missing_across_peers(owner) =
    // total_missing - missing_per_rank[owner]`).
    let mut best: Option<(&ParkedCheckpoint, usize, usize)> = None;
    let mut cached_missing: Option<HydrationTieCache> = None;
    for cp in checkpoints {
        let cp = cp.borrow();
        validate_parked_checkpoint(cp, world_size, geometry.page_tokens)?;

        let cur_best_tokens = best.map_or(0, |(_, _, t)| t);
        let Some((hit_blocks, hit_tokens)) = match_parked_checkpoint(
            cp,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            max_hit_blocks,
            geometry.page_tokens,
            allow_exact_resume,
            cur_best_tokens,
        ) else {
            continue;
        };

        if checkpoint_beats_current(
            best,
            cp,
            hit_blocks,
            hit_tokens,
            prompt_blocks,
            world_size,
            peer_cached_blocks,
            &mut cached_missing,
        ) {
            best = Some((cp, hit_blocks, hit_tokens));
        }
    }

    let Some((cp, hit_blocks, hit_tokens)) = best else {
        return Ok(None);
    };
    build_checkpoint_hydration_plan(
        cp,
        hit_blocks,
        hit_tokens,
        world_size,
        peer_cached_blocks,
        rank_free_pages,
        geometry,
    )
    .map(Some)
}

/// Partition of a package's execution graphs into Wide DP-EP graphs and embedded
/// `narrow-*` TP-Attention + EP-MoE graphs.
///
/// Split speculative shapes are keyed by `(batch, width, drafts)` matching
/// [`ember_core::mtp::SplitSpecGraph::from_name`] (`narrow-packed-proposal{B}x{W}-drafts{D}`
/// and `narrow-packed-verify{B}x{W}-drafts{D}-tokens{P}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NarrowCatalogPartition {
    pub wide_graph_count: usize,
    pub narrow_proposals: BTreeMap<(usize, usize, usize), String>,
    pub narrow_verifiers: BTreeMap<(usize, usize, usize), Vec<String>>,
    pub narrow_width1_graphs: Vec<String>,
    pub narrow_prefill_graphs: Vec<String>,
    pub narrow_other_graphs: Vec<String>,
    pub narrow_max_batch: usize,
}

impl NarrowCatalogPartition {
    /// Total number of `narrow-*` graphs present in the package.
    #[must_use]
    pub fn narrow_graph_count(&self) -> usize {
        let verify_count: usize = self.narrow_verifiers.values().map(Vec::len).sum();
        self.narrow_proposals.len()
            + verify_count
            + self.narrow_width1_graphs.len()
            + self.narrow_prefill_graphs.len()
            + self.narrow_other_graphs.len()
    }

    /// Total number of `narrow-packed-verify*` graphs across all shapes.
    #[must_use]
    pub fn narrow_verifier_count(&self) -> usize {
        self.narrow_verifiers.values().map(Vec::len).sum()
    }

    /// Human-readable one-line summary for `ember inspect` and serve boot logs.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "{} narrow graph(s) (max_batch={}: {} proposal(s), {} verifier(s), {} width-1, {} prefill(s)) · {} wide graph(s)",
            self.narrow_graph_count(),
            self.narrow_max_batch,
            self.narrow_proposals.len(),
            self.narrow_verifier_count(),
            self.narrow_width1_graphs.len(),
            self.narrow_prefill_graphs.len(),
            self.wide_graph_count,
        )
    }

    /// Structured JSON representation for `ember inspect --json` and `/health`.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let shapes: Vec<Value> = self
            .narrow_proposals
            .iter()
            .map(|(&(batch, width, drafts), proposal)| {
                let verifiers = self
                    .narrow_verifiers
                    .get(&(batch, width, drafts))
                    .cloned()
                    .unwrap_or_default();
                serde_json::json!({
                    "batch": batch,
                    "width": width,
                    "drafts": drafts,
                    "proposal": proposal,
                    "verifiers": verifiers,
                })
            })
            .collect();
        serde_json::json!({
            "wide_graphs": self.wide_graph_count,
            "narrow_graphs": self.narrow_graph_count(),
            "narrow_max_batch": self.narrow_max_batch,
            "proposals": self.narrow_proposals.len(),
            "verifiers": self.narrow_verifier_count(),
            "width1_graphs": self.narrow_width1_graphs,
            "prefill_graphs": self.narrow_prefill_graphs,
            "other_graphs": self.narrow_other_graphs,
            "split_shapes": shapes,
        })
    }

    /// Partition and validate a package's execution graph rows against its
    /// [`ParallelismContract`].
    pub fn from_execution_graphs(
        graphs: &[ExecutionGraphRow],
        contract: &ParallelismContract,
    ) -> Result<Self, DualModeError> {
        let mut wide_graph_count = 0usize;
        let mut narrow_proposals: BTreeMap<(usize, usize, usize), String> = BTreeMap::new();
        let mut narrow_verifiers: BTreeMap<(usize, usize, usize), Vec<String>> = BTreeMap::new();
        let mut narrow_width1_graphs = Vec::new();
        let mut narrow_prefill_graphs = Vec::new();
        let mut narrow_other_graphs = Vec::new();
        let mut narrow_max_batch = 0usize;

        for row in graphs {
            let Some(tail) = strip_narrow_graph_prefix(&row.name) else {
                wide_graph_count += 1;
                continue;
            };
            let batch = usize::try_from(row.batch_capacity).unwrap_or(0);
            if ember_core::mtp::is_split_speculative_name(tail) {
                let split = SplitSpecGraph::from_name(tail).ok_or_else(|| {
                    DualModeError::InvalidNarrowCatalog(format!(
                        "malformed narrow split speculative graph name {:?}; expected \
                         narrow-packed-proposal{{B}}x{{W}}-drafts{{D}} or \
                         narrow-packed-verify{{B}}x{{W}}-drafts{{D}}-tokens{{P}}",
                        row.name
                    ))
                })?;
                if batch != 0 && batch != split.graph.batch {
                    return Err(DualModeError::InvalidNarrowCatalog(format!(
                        "narrow graph {} batch_capacity ({batch}) disagrees with name batch {}",
                        row.name, split.graph.batch
                    )));
                }
                if let Some(d) = row.draft_tokens {
                    if d != split.graph.drafts as u64 {
                        return Err(DualModeError::InvalidNarrowCatalog(format!(
                            "narrow graph {} draft_tokens ({d}) disagrees with name drafts {}",
                            row.name, split.graph.drafts
                        )));
                    }
                }
                let shape = (split.graph.batch, split.graph.width, split.graph.drafts);
                narrow_max_batch = narrow_max_batch.max(split.graph.batch);
                match split.phase {
                    SplitPhase::Proposal => {
                        if narrow_proposals.insert(shape, row.name.clone()).is_some() {
                            return Err(DualModeError::InvalidNarrowCatalog(format!(
                                "duplicate narrow proposal shape {}x{}-drafts{} ({})",
                                shape.0, shape.1, shape.2, row.name
                            )));
                        }
                    }
                    SplitPhase::Verify => {
                        let entry = narrow_verifiers.entry(shape).or_default();
                        if entry.iter().any(|existing| existing == &row.name) {
                            return Err(DualModeError::InvalidNarrowCatalog(format!(
                                "duplicate narrow verifier graph {}",
                                row.name
                            )));
                        }
                        entry.push(row.name.clone());
                    }
                }
            } else if let Some(spec) = ember_core::mtp::SpecGraph::from_name(tail) {
                if spec.width == 1 {
                    narrow_max_batch = narrow_max_batch.max(spec.batch.max(batch));
                    narrow_width1_graphs.push(row.name.clone());
                } else {
                    narrow_max_batch = narrow_max_batch.max(spec.batch.max(batch));
                    narrow_other_graphs.push(row.name.clone());
                }
            } else if tail.starts_with("prefill")
                || tail.starts_with("terminal_prefill")
                || tail.starts_with("packed_prefill")
                || tail.starts_with("terminal_packed_prefill")
                || tail.starts_with("packed-prefill")
                || tail.starts_with("packed-terminal-prefill")
            {
                narrow_prefill_graphs.push(row.name.clone());
            } else {
                narrow_other_graphs.push(row.name.clone());
            }
        }

        let partition = Self {
            wide_graph_count,
            narrow_proposals,
            narrow_verifiers,
            narrow_width1_graphs,
            narrow_prefill_graphs,
            narrow_other_graphs,
            narrow_max_batch,
        };

        if let Some(narrow) = contract.narrow_mode {
            if partition.narrow_proposals.is_empty() && partition.narrow_width1_graphs.is_empty() {
                return Err(DualModeError::InvalidNarrowCatalog(
                    "package declares narrow_mode but carries no narrow decode/speculative graphs"
                        .to_string(),
                ));
            }
            let shape_pair_matches = |prop: (usize, usize, usize),
                                      ver: (usize, usize, usize)|
             -> bool {
                prop.0 == ver.0
                    && prop.2 == ver.2
                    && (prop.1 == ver.1 || (ver.1 > prop.1 && prop.1 == prop.2.saturating_add(1)))
            };
            for &shape in partition.narrow_proposals.keys() {
                let has_verifier = partition
                    .narrow_verifiers
                    .keys()
                    .any(|&vshape| shape_pair_matches(shape, vshape));
                if !has_verifier {
                    return Err(DualModeError::InvalidNarrowCatalog(format!(
                        "narrow proposal {}x{}-drafts{} has no matching narrow-packed-verify graph",
                        shape.0, shape.1, shape.2
                    )));
                }
            }
            let mut verifier_width_by_bd: std::collections::BTreeMap<(usize, usize), usize> =
                std::collections::BTreeMap::new();
            for &shape in partition.narrow_verifiers.keys() {
                if let Some(&prev_w) = verifier_width_by_bd.get(&(shape.0, shape.2)) {
                    if prev_w != shape.1 {
                        return Err(DualModeError::InvalidNarrowCatalog(format!(
                            "narrow verifier batch {} drafts {} declares conflicting widths {} and {}",
                            shape.0, shape.2, prev_w, shape.1
                        )));
                    }
                } else {
                    verifier_width_by_bd.insert((shape.0, shape.2), shape.1);
                }
                let has_proposal = partition
                    .narrow_proposals
                    .keys()
                    .any(|&pshape| shape_pair_matches(pshape, shape));
                if !has_proposal {
                    return Err(DualModeError::InvalidNarrowCatalog(format!(
                        "narrow verifier {}x{}-drafts{} has no matching narrow-packed-proposal graph",
                        shape.0, shape.1, shape.2
                    )));
                }
            }
            if partition.narrow_max_batch < narrow.max_lanes {
                return Err(DualModeError::InvalidNarrowCatalog(format!(
                    "narrow graph max batch {} is below declared dp_ep_narrow_lanes {}",
                    partition.narrow_max_batch, narrow.max_lanes
                )));
            }
        }

        Ok(partition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::{EpCodec, EpExpertLayout};

    fn digest(seed: u8) -> BlockDigest {
        let mut out = [0u8; 16];
        out[0] = seed;
        out[15] = seed.wrapping_mul(31).wrapping_add(7);
        out
    }

    fn dual_contract(narrow_lanes: usize) -> ParallelismContract {
        ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_dp_ep_narrow_lanes(narrow_lanes)
        .unwrap()
    }

    fn exec_row(name: &str, batch_capacity: u64, token_capacity: u64) -> ExecutionGraphRow {
        ExecutionGraphRow {
            name: name.to_string(),
            kind: "speculative".to_string(),
            sampling_mode: "stochastic".to_string(),
            batch_capacity,
            token_capacity,
            packed_token_capacity: token_capacity,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: Some(true),
            draft_source: 1,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    #[test]
    fn from_contract_caps_dp4_n32_narrow_ceiling_at_c16_while_keeping_n24_unchanged() {
        let p32 = DualModePolicy::from_contract(&dual_contract(32)).unwrap();
        assert_eq!(p32.enter_max_lanes, 16);
        assert_eq!(p32.leave_above_lanes, 16);
        let mut ctrl = DualModeController::new(p32);
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 16,
                active_fleet_pages: 2_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::Stay(ExecutionMode::Narrow)
        );
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 17,
                active_fleet_pages: 2_200,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );

        let p24 = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
        assert_eq!(p24.enter_max_lanes, 24);
        assert_eq!(p24.leave_above_lanes, 24);

        let p64 = DualModePolicy::from_contract(&dual_contract(64)).unwrap();
        assert_eq!(p64.enter_max_lanes, 64);
        assert_eq!(p64.leave_above_lanes, 64);
    }

    #[test]
    fn controller_widens_immediately_and_narrows_with_hysteresis_and_abort() {
        let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
        assert_eq!(policy.enter_max_lanes, 24);
        assert_eq!(policy.leave_above_lanes, 24);
        let mut ctrl = DualModeController::new(policy);
        assert_eq!(ctrl.mode(), ExecutionMode::Narrow);

        // Up to 24 active lanes stays Narrow.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 24,
                active_fleet_pages: 4_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::Stay(ExecutionMode::Narrow)
        );

        // 25th active lane widens immediately with zero dwell.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 25,
                active_fleet_pages: 4_200,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
        assert_eq!(ctrl.mode(), ExecutionMode::Wide);

        // Dropping to 20 lanes is inside the signed capacity, so it returns to
        // Narrow after the 3-round dwell instead of staying Wide forever.
        for _ in 0..2 {
            assert_eq!(
                ctrl.observe(DualModeObservation {
                    active_lanes: 20,
                    active_fleet_pages: 3_000,
                    pages_per_rank: 80_000,
                    min_peer_free_pages: 70_000,
                    pending_mirror_pages: 600,
                }),
                ModeAction::Stay(ExecutionMode::Wide)
            );
        }
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 20,
                active_fleet_pages: 3_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 600,
            }),
            ModeAction::BeginNarrowMirror {
                target_lanes: 20,
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );
        // A fresh burst before the mirror completes still aborts with zero pause.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 40,
                active_fleet_pages: 6_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 600,
            }),
            ModeAction::AbortNarrowMirror {
                reason: TransitionReason::BurstResumedDuringMirror,
            }
        );
        assert!(!ctrl.mirror_in_flight());
        assert_eq!(ctrl.mode(), ExecutionMode::Wide);

        // Dropping to 8 lanes waits for 3 dwell rounds, then starts overlapped Phase 1 mirror.
        for _ in 0..2 {
            assert_eq!(
                ctrl.observe(DualModeObservation {
                    active_lanes: 8,
                    active_fleet_pages: 1_000,
                    pages_per_rank: 80_000,
                    min_peer_free_pages: 70_000,
                    pending_mirror_pages: 250,
                }),
                ModeAction::Stay(ExecutionMode::Wide)
            );
        }
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 8,
                active_fleet_pages: 1_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 250,
            }),
            ModeAction::BeginNarrowMirror {
                target_lanes: 8,
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );
        assert!(ctrl.mirror_in_flight());

        // A sudden burst during Phase 1 aborts cleanly without ever pausing Wide decode.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 40,
                active_fleet_pages: 6_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 120,
            }),
            ModeAction::AbortNarrowMirror {
                reason: TransitionReason::BurstResumedDuringMirror,
            }
        );
        assert!(!ctrl.mirror_in_flight());
        assert_eq!(ctrl.mode(), ExecutionMode::Wide);

        // Once the burst drains, 3 dwell rounds start Phase 1 and pending==0 commits Narrow.
        for _ in 0..2 {
            assert_eq!(
                ctrl.observe(DualModeObservation {
                    active_lanes: 4,
                    active_fleet_pages: 500,
                    pages_per_rank: 80_000,
                    min_peer_free_pages: 70_000,
                    pending_mirror_pages: 90,
                }),
                ModeAction::Stay(ExecutionMode::Wide)
            );
        }
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 90,
            }),
            ModeAction::BeginNarrowMirror {
                target_lanes: 4,
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );
        // While Phase 1 copies are still running, Wide keeps decoding.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 20,
            }),
            ModeAction::Stay(ExecutionMode::Wide)
        );
        // Phase 1 completes -> CommitNarrow flips cleanly to Narrow.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 4,
                active_fleet_pages: 500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::CommitNarrow {
                reason: TransitionReason::LowLoadDwellSatisfied,
            }
        );
        assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
        assert_eq!(ctrl.stats().narrow_to_wide, 1);
        assert_eq!(ctrl.stats().wide_to_narrow, 1);
        assert_eq!(ctrl.stats().mirror_aborts, 2);
    }

    #[test]
    fn wide_to_narrow_return_uses_the_signed_capacity_not_a_fixed_16_lane_gap() {
        // A burst widened a 24-lane package and then drained to 20 lanes. The
        // package can serve 20 lanes Narrow, so the return must not be pinned
        // to the old 16-lane ceiling.
        let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
        assert_eq!(policy.enter_max_lanes, 24);
        let mut ctrl = DualModeController::new(policy);
        assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 25,
                active_fleet_pages: 4_200,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
        for expected in [
            ModeAction::Stay(ExecutionMode::Wide),
            ModeAction::Stay(ExecutionMode::Wide),
            ModeAction::CommitNarrow {
                reason: TransitionReason::LowLoadDwellSatisfied,
            },
        ] {
            assert_eq!(
                ctrl.observe(DualModeObservation {
                    active_lanes: 20,
                    active_fleet_pages: 3_000,
                    pages_per_rank: 80_000,
                    min_peer_free_pages: 70_000,
                    pending_mirror_pages: 0,
                }),
                expected
            );
        }
        assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
        // At the capacity boundary Narrow is kept; one lane over widens now.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 24,
                active_fleet_pages: 3_600,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::Stay(ExecutionMode::Narrow)
        );
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 25,
                active_fleet_pages: 3_700,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
    }

    #[test]
    fn narrow_entry_ceiling_follows_small_signed_capacities() {
        // The entry ceiling is the signed narrow capacity, not a hard-coded 24:
        // an 8-lane package enters at 8 and never at 9.
        let policy = DualModePolicy::from_contract(&dual_contract(8)).unwrap();
        assert_eq!(policy.enter_max_lanes, 8);
        assert_eq!(policy.leave_above_lanes, 8);
        let mut ctrl = DualModeController::new(policy);
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 9,
                active_fleet_pages: 1_500,
                pages_per_rank: 80_000,
                min_peer_free_pages: 70_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
        for _ in 0..5 {
            assert_eq!(
                ctrl.observe(DualModeObservation {
                    active_lanes: 9,
                    active_fleet_pages: 1_500,
                    pages_per_rank: 80_000,
                    min_peer_free_pages: 70_000,
                    pending_mirror_pages: 0,
                }),
                ModeAction::Stay(ExecutionMode::Wide)
            );
        }
    }

    #[test]
    fn every_forced_widen_records_its_cause_and_only_counts_a_transition() {
        let cases = [
            TransitionReason::ToolMaskRequiresWide,
            TransitionReason::HostReturnRequiresWide,
            TransitionReason::NarrowGraphClassMissing,
            TransitionReason::PeerHeadroomExhausted,
            TransitionReason::HeavyColdPrefillBurst,
        ];
        for reason in cases {
            let mut ctrl =
                DualModeController::new(DualModePolicy::from_contract(&dual_contract(24)).unwrap());
            assert_eq!(ctrl.mode(), ExecutionMode::Narrow);
            ctrl.force_widen_because(reason);
            assert_eq!(ctrl.mode(), ExecutionMode::Wide);
            assert_eq!(ctrl.stats().narrow_to_wide, 1);
            assert_eq!(ctrl.stats().last_widen_reason, Some(reason));
            let bucket = match reason {
                TransitionReason::ToolMaskRequiresWide => ctrl.stats().widen_tool_mask,
                TransitionReason::HostReturnRequiresWide => ctrl.stats().widen_host_return,
                TransitionReason::NarrowGraphClassMissing => ctrl.stats().widen_graph_class,
                TransitionReason::PeerHeadroomExhausted => ctrl.stats().widen_peer_headroom,
                TransitionReason::HeavyColdPrefillBurst => ctrl.stats().widen_cold_prefill,
                other => panic!("unexpected widen reason {other:?}"),
            };
            assert_eq!(bucket, 1);
            // A second force while already Wide is not a transition and adds no count.
            ctrl.force_widen_because(reason);
            assert_eq!(ctrl.stats().narrow_to_wide, 1);
        }
        assert_eq!(
            TransitionReason::NarrowGraphClassMissing.as_str(),
            "narrow_graph_class_missing"
        );
        assert_eq!(
            TransitionReason::HeavyColdPrefillBurst.as_str(),
            "heavy_cold_prefill_burst"
        );
    }

    #[test]
    fn observed_widen_records_reason_and_fleet_observation() {
        let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
        let mut ctrl = DualModeController::new(policy);
        let obs = DualModeObservation {
            active_lanes: 25,
            active_fleet_pages: 4_200,
            pages_per_rank: 80_000,
            min_peer_free_pages: 70_000,
            pending_mirror_pages: 0,
        };
        assert_eq!(
            ctrl.observe(obs),
            ModeAction::WidenImmediate {
                reason: TransitionReason::LaneCountExceedsNarrowCap,
            }
        );
        assert_eq!(ctrl.stats().narrow_to_wide, 1);
        assert_eq!(ctrl.stats().widen_lane_count, 1);
        assert_eq!(ctrl.stats().widen_kv_budget, 0);
        assert_eq!(
            ctrl.stats().last_widen_reason,
            Some(TransitionReason::LaneCountExceedsNarrowCap)
        );
        assert_eq!(ctrl.last_observation(), Some(obs));
    }

    #[test]
    fn long_context_kv_pressure_auto_widens_even_at_low_concurrency() {
        let policy = DualModePolicy::from_contract(&dual_contract(24)).unwrap();
        let mut ctrl = DualModeController::new(policy);

        // 8 long-context sessions using 42,000 fleet pages (> 50% of 80,000 pages/rank)
        // automatically widen to unlock 4x independent KV capacity.
        assert_eq!(
            ctrl.observe(DualModeObservation {
                active_lanes: 8,
                active_fleet_pages: 42_000,
                pages_per_rank: 80_000,
                min_peer_free_pages: 38_000,
                pending_mirror_pages: 0,
            }),
            ModeAction::WidenImmediate {
                reason: TransitionReason::KvBudgetExceedsNarrowCap,
            }
        );
        assert_eq!(ctrl.mode(), ExecutionMode::Wide);
        assert_eq!(ctrl.stats().widen_kv_budget, 1);
        assert_eq!(ctrl.stats().widen_lane_count, 0);
        assert_eq!(
            ctrl.stats().last_widen_reason,
            Some(TransitionReason::KvBudgetExceedsNarrowCap)
        );
    }

    #[test]
    fn narrow_to_wide_is_zero_copy_balanced_and_preserves_prefix_cache() {
        let lanes: Vec<NarrowLaneSnapshot> = (0..10)
            .map(|i| NarrowLaneSnapshot {
                lane_id: 100 + i as u64,
                narrow_slot: i,
                home_rank_hint: Some(i % 4),
                whole_blocks: 32,
                consumed_tokens: 32 * 128 + 17,
            })
            .collect();

        let plan = plan_narrow_to_wide(&lanes, 4, 64).unwrap();
        assert_eq!(plan.p2p_bytes, 0);
        assert_eq!(plan.pause_us, 0);
        assert_eq!(plan.per_rank_lanes, vec![3, 3, 2, 2]);
        assert_eq!(plan.assignments.len(), 10);
        assert_eq!(plan.releases.len(), 30);
        assert!(plan.releases.iter().all(|r| r.retain_prefix_blocks == 32));
        // Every home_rank_hint was balanced so every lane kept its hinted rank.
        for (lane, assign) in lanes.iter().zip(plan.assignments.iter()) {
            assert_eq!(Some(assign.owner_rank), lane.home_rank_hint);
            assert_eq!(assign.owner_slot, lane.narrow_slot);
        }
    }

    #[test]
    fn wide_to_narrow_deconflicts_slots_dedups_shared_prefixes_and_preserves_cursors() {
        // Shared 10-block system prefix already resident on all 4 ranks (e.g. from earlier Narrow work).
        let shared: Vec<BlockDigest> = (1..=10).map(digest).collect();
        let peer_cached: Vec<BTreeSet<BlockDigest>> =
            (0..4).map(|_| shared.iter().copied().collect()).collect();

        // 4 active lanes across 4 DP ranks — ALL FOUR happen to occupy physical slot 0 on their own rank!
        let mut lanes = Vec::new();
        for rank in 0..4usize {
            let mut digests = shared.clone();
            digests.push(digest(50 + rank as u8));
            digests.push(digest(60 + rank as u8));
            let consumed: usize = 12 * 128 + if rank == 2 { 0 } else { 37 }; // rank 2 is exact page multiple
            let pages_len = consumed.div_ceil(128);
            lanes.push(WideLaneSnapshot {
                lane_id: 1_000 + rank as u64,
                owner_rank: rank,
                owner_slot: 0,
                consumed_tokens: consumed,
                pending_token: Some(9_000 + rank as u32), // preserves rejected-draft cursor
                penalties_active: rank == 1,              // only lane 1 carries a penalty histogram
                block_digests: digests,
                page_ids: (0..pages_len as u32)
                    .map(|p| (rank as u32) * 100 + p)
                    .collect(),
            });
        }

        let geom = TransferGeometry::default();
        let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached, &[1000; 4], 577, geom).unwrap();

        // Slot 0 kept in place on rank 0; ranks 1, 2, 3 relocated to distinct free slots (1, 2, 3).
        let assigned_slots: BTreeSet<usize> = plan.cursors.iter().map(|c| c.narrow_slot).collect();
        assert_eq!(assigned_slots.len(), 4);
        assert_eq!(plan.cursors[0].narrow_slot, 0);
        assert_eq!(plan.local_slot_moves.len(), 3);
        assert!(plan.local_slot_moves.iter().all(|m| {
            m.from_slot == 0 && m.to_slot != 0 && m.state_bytes == DEFAULT_STATE_ROW_BYTES
        }));
        assert_eq!(
            plan.local_slot_moves
                .iter()
                .filter(|m| m.histogram_bytes == DEFAULT_ADMISSION_HISTOGRAM_BYTES)
                .count(),
            1
        );

        // Every lane's pending_token and consumed_tokens cursor is preserved verbatim.
        let slot_by_lane: BTreeMap<u64, usize> = plan
            .cursors
            .iter()
            .map(|c| (c.lane_id, c.narrow_slot))
            .collect();
        for (lane, cursor) in lanes.iter().zip(plan.cursors.iter()) {
            assert_eq!(cursor.lane_id, lane.lane_id);
            assert_eq!(cursor.consumed_tokens, lane.consumed_tokens);
            assert_eq!(cursor.pending_token, lane.pending_token);
        }

        // Prefix dedup: 4 lanes * 3 peers * 10 shared blocks = 120 whole pages bound from SessionCache!
        assert_eq!(plan.prefix_reused_pages, 120);
        assert_eq!(plan.phase1_cached_page_binds.len(), 120);
        // Only the 2 unique suffix blocks per lane * 3 peers * 4 lanes = 24 whole pages copied in Phase 1.
        assert_eq!(plan.phase1_page_copies.len(), 24);
        // Phase 2 tail pages: 3 non-aligned lanes * 3 peers = 9 tail pages (rank 2 has no tail).
        assert_eq!(plan.phase2_tail_page_copies.len(), 9);

        // Completeness invariant: on every peer rank, every logical block `0..page_ids.len()`
        // is accounted for in EXACTLY ONE of cached-bind, phase-1 copy, or phase-2 tail copy.
        for lane in &lanes {
            for dst_rank in 0..4 {
                if dst_rank == lane.owner_rank {
                    continue;
                }
                let mut covered: Vec<usize> = Vec::new();
                for bind in &plan.phase1_cached_page_binds {
                    if bind.lane_id == lane.lane_id && bind.dst_rank == dst_rank {
                        assert_eq!(bind.block_digest, lane.block_digests[bind.block_index]);
                        covered.push(bind.block_index);
                    }
                }
                for copy in plan
                    .phase1_page_copies
                    .iter()
                    .chain(plan.phase2_tail_page_copies.iter())
                {
                    if copy.lane_id == lane.lane_id && copy.dst_rank == dst_rank {
                        covered.push(copy.block_index);
                    }
                }
                covered.sort_unstable();
                let expected: Vec<usize> = (0..lane.page_ids.len()).collect();
                assert_eq!(
                    covered, expected,
                    "incomplete or overlapping block coverage for lane {} on peer rank {}",
                    lane.lane_id, dst_rank
                );
            }
        }

        // Phase 2b state rows: 4 lanes * 3 peers = 12 state rows, only 3 carry histogram bytes,
        // and every copy reads the post-2a `src_slot == dst_slot == narrow_slot`.
        assert_eq!(plan.phase2_state_copies.len(), 12);
        for copy in &plan.phase2_state_copies {
            let narrow_slot = slot_by_lane[&copy.lane_id];
            assert_eq!(copy.src_slot, narrow_slot);
            assert_eq!(copy.dst_slot, narrow_slot);
        }
        assert_eq!(
            plan.phase2_state_copies
                .iter()
                .filter(|s| s.histogram_bytes == DEFAULT_ADMISSION_HISTOGRAM_BYTES)
                .count(),
            3
        );
        // Phase 2c sampler-slot restores cover EVERY rank for every lane (4*4 = 16:
        // 4*3 peers + 3 relocated owners + 1 in-place owner on rank 0 slot 0) so
        // `_admission_copy`/`_admission_finish` aligns `row_generations`, sampling
        // params, remaining budget, penalties, and Philox RNG counters across all W ranks.
        assert_eq!(plan.phase2_sampler_restores.len(), 16);
        assert_eq!(
            plan.phase2_sampler_restores
                .iter()
                .filter(|r| r.relocated_owner)
                .count(),
            3
        );
        assert!(
            plan.phase2_sampler_restores.iter().any(|r| r.rank == 0
                && r.lane_id == 1_000
                && r.narrow_slot == 0
                && !r.relocated_owner),
            "in-place owner rank 0 slot 0 must also run Phase-2c restore* to align Philox RNG"
        );
        // Flip boundary pause is sub-millisecond (< 400 us at 48 GB/s PCIe Gen5 P2P!).
        assert!(
            plan.phase2_estimated_us < 400,
            "expected <400 us flip pause, got {} us",
            plan.phase2_estimated_us
        );
    }

    #[test]
    fn wide_to_narrow_phase2a_before_phase2b_is_race_free_under_adversarial_copy_order() {
        // Multi-lane collision graph across 4 ranks:
        // Rank 0: slot 0 (lane 10, stays 0), slot 1 (lane 11, stays 1)
        // Rank 1: slot 0 (lane 20, collides -> moves 0 -> 2, penalties on), slot 3 (lane 21, stays 3)
        // Rank 2: slot 1 (lane 30, collides -> moves 1 -> 4), slot 0 (lane 31, collides -> moves 0 -> 5)
        // Rank 3: slot 3 (lane 40, collides -> moves 3 -> 6, penalties on)
        let specs = [
            (10u64, 0usize, 0usize, false),
            (11, 0, 1, false),
            (20, 1, 0, true),
            (21, 1, 3, false),
            (30, 2, 1, false),
            (31, 2, 0, false),
            (40, 3, 3, true),
        ];
        let lanes: Vec<WideLaneSnapshot> = specs
            .iter()
            .map(
                |&(lane_id, owner_rank, owner_slot, penalties_active)| WideLaneSnapshot {
                    lane_id,
                    owner_rank,
                    owner_slot,
                    consumed_tokens: 150,
                    pending_token: Some(lane_id as u32),
                    penalties_active,
                    block_digests: vec![digest(lane_id as u8)],
                    page_ids: vec![lane_id as u32, lane_id as u32 + 100],
                },
            )
            .collect();

        let empty_cache = vec![BTreeSet::new(); 4];
        let plan = plan_wide_to_narrow(
            &lanes,
            4,
            &empty_cache,
            &[100; 4],
            16,
            TransferGeometry::default(),
        )
        .unwrap();

        // Phase 2a targets are strictly disjoint from all initial `owner_slot`s.
        let initial_slots: BTreeSet<usize> = lanes.iter().map(|l| l.owner_slot).collect();
        for mv in &plan.local_slot_moves {
            assert!(
                !initial_slots.contains(&mv.to_slot),
                "Phase 2a move {:?} wrote into an initial owner_slot",
                mv
            );
        }

        // Phase 2b read set and write set across `(rank, slot)` are strictly disjoint, and
        // every write target `(dst_rank, dst_slot)` is unique.
        let mut reads = BTreeSet::new();
        let mut writes = BTreeSet::new();
        for copy in &plan.phase2_state_copies {
            assert_eq!(copy.src_slot, copy.dst_slot);
            reads.insert((copy.src_rank, copy.src_slot));
            assert!(
                writes.insert((copy.dst_rank, copy.dst_slot)),
                "duplicate Phase 2b write to rank {} slot {}",
                copy.dst_rank,
                copy.dst_slot
            );
        }
        assert!(
            reads.is_disjoint(&writes),
            "Phase 2b read/write hazard on {:?}",
            reads.intersection(&writes).collect::<Vec<_>>()
        );

        // Execute full slot-memory simulation in both forward and reversed order.
        for reverse in [false, true] {
            let mut state_mem: Vec<Vec<Option<u64>>> = vec![vec![None; 16]; 4];
            let mut hist_mem: Vec<Vec<Option<u64>>> = vec![vec![None; 16]; 4];
            for lane in &lanes {
                state_mem[lane.owner_rank][lane.owner_slot] = Some(lane.lane_id);
                if lane.penalties_active {
                    hist_mem[lane.owner_rank][lane.owner_slot] = Some(lane.lane_id * 10);
                }
            }

            // Phase 2a: intra-rank local slot moves (must never clobber an occupied slot).
            let mut moves = plan.local_slot_moves.clone();
            if reverse {
                moves.reverse();
            }
            for mv in moves {
                assert!(
                    state_mem[mv.rank][mv.to_slot].is_none(),
                    "Phase 2a move clobbered rank {} slot {}",
                    mv.rank,
                    mv.to_slot
                );
                let val = state_mem[mv.rank][mv.from_slot].expect("source state populated");
                assert_eq!(val, mv.lane_id);
                state_mem[mv.rank][mv.to_slot] = Some(val);
                if mv.histogram_bytes > 0 {
                    let h = hist_mem[mv.rank][mv.from_slot].expect("source histogram populated");
                    hist_mem[mv.rank][mv.to_slot] = Some(h);
                }
            }

            // Phase 2b: inter-rank P2P state + histogram copies after Phase 2a barrier.
            let mut copies = plan.phase2_state_copies.clone();
            if reverse {
                copies.reverse();
            }
            for copy in copies {
                let val = state_mem[copy.src_rank][copy.src_slot].expect("post-2a source state");
                assert_eq!(val, copy.lane_id);
                state_mem[copy.dst_rank][copy.dst_slot] = Some(val);
                if copy.histogram_bytes > 0 {
                    let h = hist_mem[copy.src_rank][copy.src_slot].expect("post-2a source hist");
                    hist_mem[copy.dst_rank][copy.dst_slot] = Some(h);
                }
            }

            // After Phase 2b, all 4 ranks hold identical uncorrupted state and histogram rows.
            for cursor in &plan.cursors {
                let lane = lanes.iter().find(|l| l.lane_id == cursor.lane_id).unwrap();
                for rank in 0..4 {
                    assert_eq!(
                        state_mem[rank][cursor.narrow_slot],
                        Some(lane.lane_id),
                        "rank {rank} narrow_slot {} mismatch (reverse={reverse})",
                        cursor.narrow_slot
                    );
                    if lane.penalties_active {
                        assert_eq!(
                            hist_mem[rank][cursor.narrow_slot],
                            Some(lane.lane_id * 10),
                            "rank {rank} narrow_slot {} histogram mismatch (reverse={reverse})",
                            cursor.narrow_slot
                        );
                    }
                }
            }
        }

        // Duplicate `(owner_rank, owner_slot)` fails closed in `plan_wide_to_narrow`.
        let dup_wide = vec![
            WideLaneSnapshot {
                lane_id: 1,
                owner_rank: 2,
                owner_slot: 4,
                consumed_tokens: 128,
                pending_token: None,
                penalties_active: false,
                block_digests: vec![digest(1)],
                page_ids: vec![10],
            },
            WideLaneSnapshot {
                lane_id: 2,
                owner_rank: 2,
                owner_slot: 4,
                consumed_tokens: 128,
                pending_token: None,
                penalties_active: false,
                block_digests: vec![digest(2)],
                page_ids: vec![11],
            },
        ];
        assert_eq!(
            plan_wide_to_narrow(
                &dup_wide,
                4,
                &empty_cache,
                &[100; 4],
                16,
                TransferGeometry::default(),
            )
            .unwrap_err(),
            DualModeError::DuplicateOwnerSlot {
                rank: 2,
                slot: 4,
                first_lane_id: 1,
                second_lane_id: 2,
            }
        );

        // Duplicate `narrow_slot` fails closed in `plan_narrow_to_wide`.
        let dup_narrow = vec![
            NarrowLaneSnapshot {
                lane_id: 1,
                narrow_slot: 3,
                home_rank_hint: Some(0),
                whole_blocks: 1,
                consumed_tokens: 128,
            },
            NarrowLaneSnapshot {
                lane_id: 2,
                narrow_slot: 3,
                home_rank_hint: Some(1),
                whole_blocks: 1,
                consumed_tokens: 128,
            },
        ];
        assert_eq!(
            plan_narrow_to_wide(&dup_narrow, 4, 64).unwrap_err(),
            DualModeError::DuplicateNarrowSlot {
                slot: 3,
                first_lane_id: 1,
                second_lane_id: 2,
            }
        );
    }

    #[test]
    fn wide_to_narrow_refuses_fail_closed_when_peer_kv_exhausted() {
        let lane = WideLaneSnapshot {
            lane_id: 7,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 10 * 128 + 12,
            pending_token: Some(42),
            penalties_active: false,
            block_digests: (1..=10).map(digest).collect(),
            page_ids: (0..11).collect(),
        };
        let empty_cache = vec![BTreeSet::new(); 4];
        // Rank 2 only has 5 free pages, needs 11 (10 whole + 1 tail).
        let err = plan_wide_to_narrow(
            &[lane],
            4,
            &empty_cache,
            &[100, 100, 5, 100],
            577,
            TransferGeometry::default(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            DualModeError::PeerKvExhausted {
                rank: 2,
                needed: 11,
                available: 5,
            }
        );
    }

    #[test]
    fn burst_and_return_checkpoint_hydration_reuses_shared_prefix_and_respects_exactness_cap() {
        // Agent A parked a 16,384-token (128-block) conversation on Rank 3 during a Wide burst.
        // The first 40 blocks are a shared repo/system prefix already cached on all 4 ranks.
        let blocks: Vec<BlockDigest> = (0u8..128).map(digest).collect();
        let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..4)
            .map(|_| blocks[..40].iter().copied().collect())
            .collect();
        let cp = ParkedCheckpoint {
            checkpoint_id: 42,
            owner_rank: 3,
            parked_tokens: 128 * 128,
            block_digests: blocks.clone(),
            tail_tokens: Vec::new(),
            page_ids: (0..128).collect(),
            has_snapshot_row: true,
        };

        // Returning turn adds 200 new tokens (total 129 blocks + 72 tokens) -> hits all 128 parked blocks!
        let mut prompt = blocks.clone();
        prompt.push(digest(200));
        let plan = plan_checkpoint_hydration(
            &prompt,
            128 * 128 + 200,
            std::slice::from_ref(&cp),
            4,
            &peer_cached,
            &[5_000; 4],
            TransferGeometry::default(),
        )
        .unwrap()
        .expect("checkpoint hit");

        assert_eq!(plan.source_rank, 3);
        assert_eq!(plan.hit_blocks, 128);
        assert_eq!(plan.hit_tokens, 16_384);
        // 40 shared blocks * 3 peers = 120 reused (bound from SessionCache); 88 unique blocks * 3 peers = 264 copied.
        assert_eq!(plan.prefix_reused_pages, 120);
        assert_eq!(plan.cached_page_binds.len(), 120);
        assert_eq!(plan.page_copies.len(), 264);
        for dst_rank in 0..4 {
            if dst_rank == plan.source_rank {
                continue;
            }
            let mut covered: Vec<usize> = plan
                .cached_page_binds
                .iter()
                .filter(|b| b.dst_rank == dst_rank)
                .map(|b| b.block_index)
                .chain(
                    plan.page_copies
                        .iter()
                        .filter(|c| c.dst_rank == dst_rank)
                        .map(|c| c.block_index),
                )
                .collect();
            covered.sort_unstable();
            assert_eq!(covered, (0..128).collect::<Vec<_>>());
        }
        assert_eq!(plan.snapshot_copies, 3);
        // Total hydration over 48 GB/s PCIe Gen5 P2P is ~0.82 ms (vs multi-second cold prefill!).
        assert!(
            plan.estimated_us < 1_500,
            "expected <1.5 ms hydration, got {} us",
            plan.estimated_us
        );

        // Exactness cap: a snapshot-sealed checkpoint whose `parked_tokens == prompt_tokens`
        // cannot be truncated to 127 blocks (its SWA/DSpark snapshot row is sealed at 128
        // blocks and needs >= 1 suffix token for prefill/sampling), so it returns `None`.
        let exact_sealed = plan_checkpoint_hydration(
            &blocks,
            128 * 128,
            std::slice::from_ref(&cp),
            4,
            &peer_cached,
            &[5_000; 4],
            TransferGeometry::default(),
        )
        .unwrap();
        assert!(exact_sealed.is_none());

        // A shorter prompt that matches only a proper prefix of a snapshot-sealed
        // checkpoint must likewise NOT restore that checkpoint's mismatched snapshot row.
        let partial_sealed = plan_checkpoint_hydration(
            &blocks[..64],
            64 * 128 + 32,
            std::slice::from_ref(&cp),
            4,
            &peer_cached,
            &[5_000; 4],
            TransferGeometry::default(),
        )
        .unwrap();
        assert!(partial_sealed.is_none());

        // Without a snapshot row (KV-only prefix), exact-boundary prompts trim to 127 blocks
        // so >= 1 token remains for prefill/sampling.
        let kv_only_cp = ParkedCheckpoint {
            has_snapshot_row: false,
            ..cp
        };
        let exact_plan = plan_checkpoint_hydration(
            &blocks,
            128 * 128,
            &[kv_only_cp],
            4,
            &peer_cached,
            &[5_000; 4],
            TransferGeometry::default(),
        )
        .unwrap()
        .expect("kv-only exact-boundary hit");
        assert_eq!(exact_plan.hit_blocks, 127);
        assert_eq!(exact_plan.hit_tokens, 127 * 128);
    }

    #[test]
    fn exact_continue_and_reply_continue_non_page_aligned_hydration_verifies_tail_and_headroom() {
        let geom = TransferGeometry {
            page_tokens: 16,
            ..Default::default()
        };
        let prompt_ids: Vec<u32> = (0..52u32).map(|i| 1000 + i).collect();
        let blocks: Vec<BlockDigest> = vec![digest(10), digest(11), digest(12)]; // 3 whole blocks = 48 tokens
        let aligned_cp = ParkedCheckpoint {
            checkpoint_id: 1,
            owner_rank: 1,
            parked_tokens: 32,
            block_digests: blocks[..2].to_vec(),
            tail_tokens: Vec::new(),
            page_ids: vec![10, 11],
            has_snapshot_row: true,
        };
        // Non-page-aligned `--reply-continue` checkpoint at 40 tokens (2 whole blocks + 8 tail tokens).
        let reply_cp = ParkedCheckpoint {
            checkpoint_id: 2,
            owner_rank: 2,
            parked_tokens: 40,
            block_digests: blocks[..2].to_vec(),
            tail_tokens: prompt_ids[32..40].to_vec(),
            page_ids: vec![20, 21], // whole pages only; tail lives inside snapshot_row
            has_snapshot_row: true,
        };
        // All peers already have the 2 whole blocks in `PeerBlockCache`.
        let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..4)
            .map(|_| blocks[..2].iter().copied().collect())
            .collect();

        // 1. With `prompt_token_ids`, the 40-token reply checkpoint beats the 32-token aligned one
        // and transfers ZERO KV pages (only the 1 snapshot row per peer!).
        let plan = plan_checkpoint_hydration_exact(
            &blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            &[aligned_cp.clone(), reply_cp.clone()],
            4,
            &peer_cached,
            &[1; 4], // exactly 1 free page per peer for `restore*` tail unpacking
            geom,
        )
        .unwrap()
        .expect("non-page-aligned reply checkpoint must hydrate");
        assert_eq!(plan.checkpoint_id, 2);
        assert_eq!(plan.source_rank, 2);
        assert_eq!(plan.hit_blocks, 2);
        assert_eq!(plan.hit_tokens, 40);
        assert_eq!(plan.page_copies.len(), 0);
        assert_eq!(plan.cached_page_binds.len(), 6); // 2 blocks * 3 peers
        assert_eq!(plan.snapshot_copies, 3);

        // 2. Zero free pages on a peer rejects the non-aligned checkpoint because `restore*`
        // needs 1 fresh page to unpack the partial tail!
        let err = plan_checkpoint_hydration_exact(
            &blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            std::slice::from_ref(&reply_cp),
            4,
            &peer_cached,
            &[0, 1, 1, 1],
            geom,
        )
        .expect_err("peer 0 lacks the 1 tail unpack page");
        assert_eq!(
            err,
            DualModeError::PeerKvExhausted {
                rank: 0,
                needed: 1,
                available: 0,
            }
        );

        // 3. Tail divergence skips `reply_cp` and falls back cleanly to `aligned_cp` (32 tokens).
        let mut diverged_ids = prompt_ids.clone();
        diverged_ids[35] ^= 0x5555;
        let fallback = plan_checkpoint_hydration_exact(
            &blocks,
            diverged_ids.len(),
            Some(&diverged_ids),
            &[aligned_cp.clone(), reply_cp.clone()],
            4,
            &peer_cached,
            &[4; 4],
            geom,
        )
        .unwrap()
        .expect("tail mismatch must fall back to aligned checkpoint");
        assert_eq!(fallback.checkpoint_id, 1);
        assert_eq!(fallback.hit_tokens, 32);

        // 4. Legacy `plan_checkpoint_hydration` (`prompt_token_ids = None`) skips non-aligned
        // `reply_cp` without erroring `InconsistentLanePages` and matches `aligned_cp`.
        let legacy = plan_checkpoint_hydration(
            &blocks,
            prompt_ids.len(),
            &[aligned_cp, reply_cp],
            4,
            &peer_cached,
            &[4; 4],
            geom,
        )
        .unwrap()
        .expect("legacy lookup must match aligned without erroring on non-aligned");
        assert_eq!(legacy.checkpoint_id, 1);
        assert_eq!(legacy.hit_tokens, 32);
    }

    #[test]
    fn narrow_catalog_partition_validates_split_pairing_and_lane_coverage() {
        let contract = dual_contract(24);
        let graphs = vec![
            exec_row("packed-proposal16x8-drafts7", 16, 16),
            exec_row("packed-verify16x8-drafts7-tokens64", 16, 64),
            exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
            exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
            exec_row("narrow-packed-proposal8x8-drafts7", 8, 8),
            exec_row("narrow-packed-verify8x8-drafts7-tokens32", 8, 32),
            exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
            exec_row("narrow-packed-verify24x8-drafts7-tokens96", 24, 96),
            exec_row("narrow-speculative24x1", 24, 24),
            exec_row("narrow-terminal_prefill4096", 1, 4096),
        ];
        let part = NarrowCatalogPartition::from_execution_graphs(&graphs, &contract).unwrap();
        assert_eq!(part.wide_graph_count, 2);
        assert_eq!(part.narrow_graph_count(), 8);
        assert_eq!(part.narrow_proposals.len(), 3);
        assert_eq!(part.narrow_verifiers.len(), 3);
        assert_eq!(part.narrow_verifier_count(), 3);
        assert_eq!(part.narrow_width1_graphs.len(), 1);
        assert_eq!(part.narrow_prefill_graphs.len(), 1);
        assert_eq!(part.narrow_max_batch, 24);
        assert!(part.summary().contains("max_batch=24"));
        assert_eq!(part.to_json()["narrow_graphs"], 8);

        // Missing `-drafts{D}` fails closed (catches drift from ABI-6 `SplitSpecGraph` naming).
        let legacy_bad = vec![
            exec_row("narrow-packed-proposal24x8", 24, 24),
            exec_row("narrow-packed-verify24x8-tokens96", 24, 96),
        ];
        assert!(NarrowCatalogPartition::from_execution_graphs(&legacy_bad, &contract).is_err());

        // Mismatched draft count between proposal and verifier fails closed.
        let draft_mismatch = vec![
            exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
            exec_row("narrow-packed-verify24x8-drafts5-tokens96", 24, 96),
        ];
        assert!(NarrowCatalogPartition::from_execution_graphs(&draft_mismatch, &contract).is_err());

        // Missing verifier for a narrow proposal fails closed.
        let orphan = vec![
            exec_row("narrow-packed-proposal24x8-drafts7", 24, 24),
            exec_row("narrow-packed-proposal1x8-drafts7", 1, 1),
            exec_row("narrow-packed-verify1x8-drafts7-tokens8", 1, 8),
        ];
        assert!(NarrowCatalogPartition::from_execution_graphs(&orphan, &contract).is_err());

        // Narrow max batch below declared `dp_ep_narrow_lanes` fails closed.
        let under_cap = vec![
            exec_row("narrow-packed-proposal8x8-drafts7", 8, 8),
            exec_row("narrow-packed-verify8x8-drafts7-tokens32", 8, 32),
        ];
        assert!(NarrowCatalogPartition::from_execution_graphs(&under_cap, &contract).is_err());
    }

    #[test]
    fn plan_checkpoint_hydration_lazy_cached_tie_break_matches_reference_oracle() {
        let geom = TransferGeometry {
            page_tokens: 4,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let d = |v: u8| -> BlockDigest { [v; 16] };
        let head = [d(1), d(2), d(3), d(4)];
        let prompt_blocks = [d(1), d(2), d(3), d(4), d(5), d(6)];
        let prompt_ids: Vec<u32> = (0..26u32).collect(); // 6 whole blocks + 2 tail tokens

        // Peer sets: rank 2 misses the most head blocks (so owning on rank 2 minimizes
        // `missing_across_peers` across the other 3 ranks!).
        let peer_sets: Vec<BTreeSet<BlockDigest>> = vec![
            [d(1), d(2), d(3), d(4)].into_iter().collect(),
            [d(1), d(2), d(3)].into_iter().collect(),
            [d(1)].into_iter().collect(),
            [d(1), d(2), d(3), d(4)].into_iter().collect(),
        ];
        let free = [100usize; 4];

        // 1. All `!has_snapshot_row` tie at 4 blocks (16 tokens): rank 2 wins on lowest
        //    `missing_across_peers`, and lower `checkpoint_id` wins on same rank.
        let tied_nosnap = vec![
            ParkedCheckpoint {
                checkpoint_id: 10,
                owner_rank: 0,
                parked_tokens: 20,
                block_digests: vec![head[0], head[1], head[2], head[3], d(90)],
                tail_tokens: Vec::new(),
                page_ids: vec![0, 1, 2, 3, 4],
                has_snapshot_row: false,
            },
            ParkedCheckpoint {
                checkpoint_id: 20,
                owner_rank: 2,
                parked_tokens: 20,
                block_digests: vec![head[0], head[1], head[2], head[3], d(91)],
                tail_tokens: Vec::new(),
                page_ids: vec![0, 1, 2, 3, 4],
                has_snapshot_row: false,
            },
            ParkedCheckpoint {
                checkpoint_id: 5,
                owner_rank: 2,
                parked_tokens: 20,
                block_digests: vec![head[0], head[1], head[2], head[3], d(92)],
                tail_tokens: Vec::new(),
                page_ids: vec![0, 1, 2, 3, 4],
                has_snapshot_row: false,
            },
        ];
        let p = plan_checkpoint_hydration_exact_with_full_hit(
            &prompt_blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            &tied_nosnap,
            4,
            &peer_sets,
            &free,
            geom,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p.checkpoint_id, 5);
        assert_eq!(p.source_rank, 2);
        assert_eq!(p.hit_tokens, 16);

        // 2. Mixed snapshot with partial tail (18 tokens = 4*4 + 2) beats `!has_snapshot_row`
        //    4-block match (16 tokens), while 5-block `!has_snapshot_row` (20 tokens) beats 18.
        let mut mixed = tied_nosnap.clone();
        mixed.push(ParkedCheckpoint {
            checkpoint_id: 30,
            owner_rank: 3,
            parked_tokens: 18,
            block_digests: head.to_vec(),
            tail_tokens: vec![16, 17],
            page_ids: vec![0, 1, 2, 3],
            has_snapshot_row: true,
        });
        // Shorter interior-mismatching snapshot with matching tail & last block must be skipped.
        mixed.push(ParkedCheckpoint {
            checkpoint_id: 31,
            owner_rank: 1,
            parked_tokens: 22,
            block_digests: vec![head[0], d(99), head[2], head[3], d(5)],
            tail_tokens: vec![20, 21],
            page_ids: vec![0, 1, 2, 3, 4],
            has_snapshot_row: true,
        });
        let p_snap = plan_checkpoint_hydration_exact_with_full_hit(
            &prompt_blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            &mixed,
            4,
            &peer_sets,
            &free,
            geom,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p_snap.checkpoint_id, 30);
        assert_eq!(p_snap.hit_tokens, 18);

        mixed.push(ParkedCheckpoint {
            checkpoint_id: 40,
            owner_rank: 0,
            parked_tokens: 24,
            block_digests: vec![head[0], head[1], head[2], head[3], d(5), d(99)],
            tail_tokens: Vec::new(),
            page_ids: vec![0, 1, 2, 3, 4, 5],
            has_snapshot_row: false,
        });
        let p_longer = plan_checkpoint_hydration_exact_with_full_hit(
            &prompt_blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            &mixed,
            4,
            &peer_sets,
            &free,
            geom,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p_longer.checkpoint_id, 40);
        assert_eq!(p_longer.hit_tokens, 20);

        // 3. Invalid trailing checkpoint still raises `InvalidOwnerRank` even after earlier match.
        mixed.push(ParkedCheckpoint {
            checkpoint_id: 99,
            owner_rank: 4,
            parked_tokens: 4,
            block_digests: vec![d(1)],
            tail_tokens: Vec::new(),
            page_ids: vec![0],
            has_snapshot_row: true,
        });
        assert!(matches!(
            plan_checkpoint_hydration_exact_with_full_hit(
                &prompt_blocks,
                prompt_ids.len(),
                Some(&prompt_ids),
                &mixed,
                4,
                &peer_sets,
                &free,
                geom,
                true,
            ),
            Err(DualModeError::InvalidOwnerRank {
                lane_id: 99,
                owner_rank: 4,
                world_size: 4
            })
        ));
    }

    fn bench_digest_u64(v: u64) -> BlockDigest {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&v.to_le_bytes());
        out[8..].copy_from_slice(&v.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
        out
    }

    fn fnv_u64(mut h: u64, v: u64) -> u64 {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    fn fingerprint_wide_to_narrow(plan: &WideToNarrowPlan) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h = fnv_u64(h, plan.cursors.len() as u64);
        for c in &plan.cursors {
            h = fnv_u64(h, c.lane_id);
            h = fnv_u64(h, c.owner_rank as u64);
            h = fnv_u64(h, c.narrow_slot as u64);
            h = fnv_u64(h, c.consumed_tokens as u64);
            h = fnv_u64(h, u64::from(c.pending_token.unwrap_or(u32::MAX)));
        }
        h = fnv_u64(h, plan.local_slot_moves.len() as u64);
        for m in &plan.local_slot_moves {
            h = fnv_u64(h, m.rank as u64);
            h = fnv_u64(h, m.lane_id);
            h = fnv_u64(h, m.from_slot as u64);
            h = fnv_u64(h, m.to_slot as u64);
            h = fnv_u64(h, m.histogram_bytes as u64);
        }
        h = fnv_u64(h, plan.phase1_cached_page_binds.len() as u64);
        for b in &plan.phase1_cached_page_binds {
            h = fnv_u64(h, b.lane_id);
            h = fnv_u64(h, b.dst_rank as u64);
            h = fnv_u64(h, b.block_index as u64);
            h = fnv_u64(
                h,
                u64::from_le_bytes(b.block_digest[..8].try_into().unwrap()),
            );
        }
        h = fnv_u64(h, plan.phase1_page_copies.len() as u64);
        for c in &plan.phase1_page_copies {
            h = fnv_u64(h, c.lane_id);
            h = fnv_u64(h, c.src_rank as u64);
            h = fnv_u64(h, c.dst_rank as u64);
            h = fnv_u64(h, c.block_index as u64);
            h = fnv_u64(h, u64::from(c.src_page_id));
        }
        h = fnv_u64(h, plan.phase2_tail_page_copies.len() as u64);
        for c in &plan.phase2_tail_page_copies {
            h = fnv_u64(h, c.lane_id);
            h = fnv_u64(h, c.dst_rank as u64);
            h = fnv_u64(h, u64::from(c.src_page_id));
        }
        h = fnv_u64(h, plan.phase2_state_copies.len() as u64);
        for s in &plan.phase2_state_copies {
            h = fnv_u64(h, s.lane_id);
            h = fnv_u64(h, s.dst_rank as u64);
            h = fnv_u64(h, s.src_slot as u64);
            h = fnv_u64(h, s.dst_slot as u64);
            h = fnv_u64(h, s.histogram_bytes as u64);
        }
        h = fnv_u64(h, plan.phase2_sampler_restores.len() as u64);
        for r in &plan.phase2_sampler_restores {
            h = fnv_u64(h, r.rank as u64);
            h = fnv_u64(h, r.lane_id);
            h = fnv_u64(h, r.narrow_slot as u64);
            h = fnv_u64(h, u64::from(r.relocated_owner));
        }
        h = fnv_u64(h, plan.prefix_reused_pages as u64);
        for &p in &plan.peer_pages_allocated {
            h = fnv_u64(h, p as u64);
        }
        h = fnv_u64(h, plan.phase1_total_bytes);
        h = fnv_u64(h, plan.phase1_bottleneck_bytes);
        h = fnv_u64(h, plan.phase1_estimated_us);
        h = fnv_u64(h, plan.phase2_total_bytes);
        h = fnv_u64(h, plan.phase2_bottleneck_bytes);
        fnv_u64(h, plan.phase2_estimated_us)
    }

    fn fingerprint_narrow_to_wide(plan: &NarrowToWidePlan) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for a in &plan.assignments {
            h = fnv_u64(h, a.lane_id);
            h = fnv_u64(h, a.owner_rank as u64);
            h = fnv_u64(h, a.owner_slot as u64);
        }
        for r in &plan.releases {
            h = fnv_u64(h, r.rank as u64);
            h = fnv_u64(h, r.lane_id);
            h = fnv_u64(h, r.retain_prefix_blocks as u64);
        }
        for &c in &plan.per_rank_lanes {
            h = fnv_u64(h, c as u64);
        }
        h
    }

    fn build_wide_bench_fixture(
        n_lanes: usize,
        world_size: usize,
        whole_blocks: usize,
        cache_hit_pct: usize,
    ) -> (
        Vec<WideLaneSnapshot>,
        Vec<BTreeSet<BlockDigest>>,
        Vec<usize>,
    ) {
        let per_rank = n_lanes / world_size;
        let mut lanes = Vec::with_capacity(n_lanes);
        let mut peer_sets = vec![BTreeSet::new(); world_size];
        // Deliberately unsorted across ranks/slots with 75% slot collision across ranks.
        for i in 0..n_lanes {
            let idx = (i * 37 + 11) % n_lanes;
            let owner_rank = idx % world_size;
            let owner_slot = idx / world_size;
            let lane_id = 10_000 + idx as u64;
            let has_tail = idx.is_multiple_of(2);
            let consumed_tokens = whole_blocks * DEFAULT_PAGE_TOKENS + usize::from(has_tail) * 37;
            let mut digests = Vec::with_capacity(whole_blocks);
            for b in 0..whole_blocks {
                let d = if b < (whole_blocks * cache_hit_pct) / 100 {
                    // Shared prefix blocks cached on peers
                    let sd = bench_digest_u64(1 + (b as u64) + ((idx % 4) as u64) * 64);
                    for set in &mut peer_sets {
                        set.insert(sd);
                    }
                    sd
                } else {
                    bench_digest_u64(100_000 + (idx as u64) * 1024 + b as u64)
                };
                digests.push(d);
            }
            let page_count = whole_blocks + usize::from(has_tail);
            let page_ids = (0..page_count).map(|p| (idx * 64 + p + 1) as u32).collect();
            lanes.push(WideLaneSnapshot {
                lane_id,
                owner_rank,
                owner_slot,
                consumed_tokens,
                pending_token: Some((idx as u32) + 5),
                penalties_active: idx.is_multiple_of(3),
                block_digests: digests,
                page_ids,
            });
        }
        debug_assert!(per_rank * world_size == n_lanes);
        let free = vec![n_lanes * (whole_blocks + 2); world_size];
        (lanes, peer_sets, free)
    }

    #[test]
    #[ignore = "microbenchmark for copied-binary 3-run A/B comparison of dual-mode transition planners"]
    fn bench_dual_mode_plan_transitions() {
        use std::hint::black_box;
        use std::time::Instant;

        let geom = TransferGeometry::default();
        let cases: &[(&str, usize, usize, usize, usize, usize)] = &[
            ("w2n_c64_b16_hit50", 64, 4, 16, 50, 2_000),
            ("w2n_c256_b8_hit50", 256, 4, 8, 50, 500),
            ("w2n_c512_b2_hit0", 512, 4, 2, 0, 400),
            ("w2n_c512_b16_hit0", 512, 4, 16, 0, 200),
        ];

        for &(label, n_lanes, world, blocks, hit_pct, iters) in cases {
            let (lanes, peer_sets, free) =
                build_wide_bench_fixture(n_lanes, world, blocks, hit_pct);
            let mut last_fp = 0u64;
            for _ in 0..5 {
                let p =
                    plan_wide_to_narrow(&lanes, world, &peer_sets, &free, n_lanes, geom).unwrap();
                last_fp = fingerprint_wide_to_narrow(&p);
                black_box(p);
            }
            let t0 = Instant::now();
            let mut sink = 0u64;
            for _ in 0..iters {
                let p = plan_wide_to_narrow(
                    black_box(&lanes),
                    world,
                    black_box(&peer_sets),
                    black_box(&free),
                    n_lanes,
                    geom,
                )
                .unwrap();
                sink = sink.wrapping_add(
                    (p.phase1_page_copies.len() as u64)
                        ^ p.phase1_total_bytes
                        ^ (p.local_slot_moves.len() as u64),
                );
                black_box(p);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            black_box(sink);
            eprintln!("BENCH {label} us={us:.4} hash={last_fp:016x}");
        }

        // plan_narrow_to_wide at C512 (DP4)
        let n_lanes = 512usize;
        let narrow_lanes: Vec<NarrowLaneSnapshot> = (0..n_lanes)
            .map(|i| {
                let idx = (i * 41 + 7) % n_lanes;
                NarrowLaneSnapshot {
                    lane_id: 20_000 + idx as u64,
                    narrow_slot: idx,
                    whole_blocks: 8 + (idx % 16),
                    consumed_tokens: (8 + (idx % 16)) * DEFAULT_PAGE_TOKENS + 32,
                    home_rank_hint: if idx.is_multiple_of(3) {
                        Some(idx % 4)
                    } else {
                        None
                    },
                }
            })
            .collect();
        let mut last_n2w_fp = 0u64;
        for _ in 0..10 {
            let p = plan_narrow_to_wide(&narrow_lanes, 4, 128).unwrap();
            last_n2w_fp = fingerprint_narrow_to_wide(&p);
            black_box(p);
        }
        let iters_n2w = 4_000usize;
        let t0 = Instant::now();
        let mut sink = 0u64;
        for _ in 0..iters_n2w {
            let p = plan_narrow_to_wide(black_box(&narrow_lanes), 4, 128).unwrap();
            sink = sink.wrapping_add(p.assignments.len() as u64 ^ p.releases.len() as u64);
            black_box(p);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters_n2w as f64;
        black_box(sink);
        eprintln!("BENCH n2w_c512_dp4 us={us:.4} hash={last_n2w_fp:016x}");
    }

    /// Verbatim pre-optimization `plan_narrow_to_wide` oracle (`BTreeSet`/`BTreeMap`).
    fn legacy_plan_narrow_to_wide(
        lanes: &[NarrowLaneSnapshot],
        world_size: usize,
        max_lanes_per_rank: usize,
    ) -> Result<NarrowToWidePlan, DualModeError> {
        if world_size < 2 {
            return Err(DualModeError::InvalidWorldSize(world_size));
        }
        if max_lanes_per_rank == 0 || lanes.len() > world_size.saturating_mul(max_lanes_per_rank) {
            return Err(DualModeError::WideCapacityExceeded {
                lanes: lanes.len(),
                world_size,
                max_per_rank: max_lanes_per_rank,
            });
        }

        let mut seen_ids = BTreeSet::new();
        let mut seen_slots: BTreeMap<usize, u64> = BTreeMap::new();
        for lane in lanes {
            if !seen_ids.insert(lane.lane_id) {
                return Err(DualModeError::DuplicateLane(lane.lane_id));
            }
            if let Some(first_lane_id) = seen_slots.insert(lane.narrow_slot, lane.lane_id) {
                return Err(DualModeError::DuplicateNarrowSlot {
                    slot: lane.narrow_slot,
                    first_lane_id,
                    second_lane_id: lane.lane_id,
                });
            }
        }

        let base = lanes.len() / world_size;
        let extra = lanes.len() % world_size;
        let mut per_rank_lanes = vec![0usize; world_size];
        let mut over_base_used = 0usize;
        let mut owner_by_index: Vec<Option<usize>> = vec![None; lanes.len()];

        for (idx, lane) in lanes.iter().enumerate() {
            let Some(hint) = lane.home_rank_hint.filter(|&r| r < world_size) else {
                continue;
            };
            if per_rank_lanes[hint] < base {
                per_rank_lanes[hint] += 1;
                owner_by_index[idx] = Some(hint);
            } else if per_rank_lanes[hint] == base && over_base_used < extra {
                per_rank_lanes[hint] += 1;
                over_base_used += 1;
                owner_by_index[idx] = Some(hint);
            }
        }

        for owner_slot in &mut owner_by_index {
            if owner_slot.is_some() {
                continue;
            }
            let target = (0..world_size)
                .min_by_key(|&r| (per_rank_lanes[r], r))
                .expect("world_size >= 2");
            per_rank_lanes[target] += 1;
            *owner_slot = Some(target);
        }

        let mut assignments = Vec::with_capacity(lanes.len());
        let mut releases = Vec::with_capacity(lanes.len().saturating_mul(world_size - 1));
        for (lane, owner) in lanes.iter().zip(owner_by_index.into_iter()) {
            let owner_rank = owner.expect("every lane assigned");
            assignments.push(WideLaneOwnership {
                lane_id: lane.lane_id,
                owner_rank,
                owner_slot: lane.narrow_slot,
            });
            for rank in 0..world_size {
                if rank != owner_rank {
                    releases.push(MirrorRelease {
                        rank,
                        lane_id: lane.lane_id,
                        retain_prefix_blocks: lane.whole_blocks,
                    });
                }
            }
        }

        Ok(NarrowToWidePlan {
            assignments,
            releases,
            per_rank_lanes,
            p2p_bytes: 0,
            pause_us: 0,
        })
    }

    /// Verbatim pre-optimization `plan_wide_to_narrow` oracle (`BTreeSet`/`BTreeMap` + linear scan).
    fn legacy_plan_wide_to_narrow<S>(
        lanes: &[WideLaneSnapshot],
        world_size: usize,
        peer_cached_blocks: &[S],
        rank_free_pages: &[usize],
        rank_slot_capacity: usize,
        geometry: TransferGeometry,
    ) -> Result<WideToNarrowPlan, DualModeError>
    where
        S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
    {
        if world_size < 2 {
            return Err(DualModeError::InvalidWorldSize(world_size));
        }
        geometry.validate()?;
        if peer_cached_blocks.len() != world_size {
            return Err(DualModeError::WorldVectorMismatch {
                actual: peer_cached_blocks.len(),
                world_size,
            });
        }
        if rank_free_pages.len() != world_size {
            return Err(DualModeError::WorldVectorMismatch {
                actual: rank_free_pages.len(),
                world_size,
            });
        }
        if lanes.len() > rank_slot_capacity {
            return Err(DualModeError::NarrowSlotCapacityExceeded {
                lanes: lanes.len(),
                capacity: rank_slot_capacity,
            });
        }

        let mut seen_ids = BTreeSet::new();
        let mut seen_rank_slots: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for lane in lanes {
            if !seen_ids.insert(lane.lane_id) {
                return Err(DualModeError::DuplicateLane(lane.lane_id));
            }
            if lane.owner_rank >= world_size {
                return Err(DualModeError::InvalidOwnerRank {
                    lane_id: lane.lane_id,
                    owner_rank: lane.owner_rank,
                    world_size,
                });
            }
            if lane.owner_slot >= rank_slot_capacity {
                return Err(DualModeError::InvalidSlot {
                    lane_id: lane.lane_id,
                    slot: lane.owner_slot,
                    capacity: rank_slot_capacity,
                });
            }
            if let Some(first_lane_id) =
                seen_rank_slots.insert((lane.owner_rank, lane.owner_slot), lane.lane_id)
            {
                return Err(DualModeError::DuplicateOwnerSlot {
                    rank: lane.owner_rank,
                    slot: lane.owner_slot,
                    first_lane_id,
                    second_lane_id: lane.lane_id,
                });
            }
            let expected_pages = lane.consumed_tokens.div_ceil(geometry.page_tokens);
            let expected_blocks = lane.consumed_tokens / geometry.page_tokens;
            if lane.page_ids.len() != expected_pages || lane.block_digests.len() != expected_blocks
            {
                return Err(DualModeError::InconsistentLanePages {
                    lane_id: lane.lane_id,
                    consumed_tokens: lane.consumed_tokens,
                    expected_pages,
                    actual_pages: lane.page_ids.len(),
                    expected_blocks,
                    actual_blocks: lane.block_digests.len(),
                });
            }
        }

        let mut order: Vec<usize> = (0..lanes.len()).collect();
        order.sort_by_key(|&i| (lanes[i].owner_rank, lanes[i].owner_slot, lanes[i].lane_id));

        let mut assigned_slots: BTreeSet<usize> = BTreeSet::new();
        let mut narrow_slot_for: Vec<Option<usize>> = vec![None; lanes.len()];
        for &idx in &order {
            let slot = lanes[idx].owner_slot;
            if assigned_slots.insert(slot) {
                narrow_slot_for[idx] = Some(slot);
            }
        }

        let mut local_slot_moves = Vec::new();
        for &idx in &order {
            if narrow_slot_for[idx].is_some() {
                continue;
            }
            let chosen = (0..rank_slot_capacity)
                .find(|s| !assigned_slots.contains(s))
                .ok_or(DualModeError::NarrowSlotCapacityExceeded {
                    lanes: lanes.len(),
                    capacity: rank_slot_capacity,
                })?;
            assigned_slots.insert(chosen);
            narrow_slot_for[idx] = Some(chosen);
            let lane = &lanes[idx];
            let hist_bytes = if lane.penalties_active {
                geometry.histogram_bytes
            } else {
                0
            };
            local_slot_moves.push(LocalSlotMove {
                rank: lane.owner_rank,
                lane_id: lane.lane_id,
                from_slot: lane.owner_slot,
                to_slot: chosen,
                state_bytes: geometry.state_row_bytes,
                histogram_bytes: hist_bytes,
            });
        }

        let mut cursors = Vec::with_capacity(lanes.len());
        let mut phase1_cached_page_binds = Vec::new();
        let mut phase1_page_copies = Vec::new();
        let mut phase1_page_copy_digests = Vec::new();
        let mut phase2_tail_page_copies = Vec::new();
        let mut phase2_state_copies = Vec::new();
        let mut phase2_sampler_restores = Vec::new();
        let mut prefix_reused_pages = 0usize;
        let mut peer_pages_allocated = vec![0usize; world_size];
        let mut phase1_tx = vec![0u64; world_size];
        let mut phase1_rx = vec![0u64; world_size];
        let mut phase2_tx = vec![0u64; world_size];
        let mut phase2_rx = vec![0u64; world_size];
        let mut phase1_total_bytes = 0u64;
        let mut phase2_total_bytes = 0u64;

        for &idx in &order {
            let lane = &lanes[idx];
            let narrow_slot = narrow_slot_for[idx].expect("every lane assigned a narrow slot");
            cursors.push(NarrowLaneCursor {
                lane_id: lane.lane_id,
                owner_rank: lane.owner_rank,
                narrow_slot,
                consumed_tokens: lane.consumed_tokens,
                pending_token: lane.pending_token,
            });
            phase2_sampler_restores.push(SamplerRestoreSlot {
                rank: lane.owner_rank,
                lane_id: lane.lane_id,
                narrow_slot,
                consumed_tokens: lane.consumed_tokens,
                relocated_owner: narrow_slot != lane.owner_slot,
            });
            let whole_pages = lane.consumed_tokens / geometry.page_tokens;
            let has_tail_page = !lane.consumed_tokens.is_multiple_of(geometry.page_tokens);
            let hist_bytes = if lane.penalties_active {
                geometry.histogram_bytes
            } else {
                0
            };
            for dst_rank in 0..world_size {
                if dst_rank == lane.owner_rank {
                    continue;
                }
                for block_index in 0..whole_pages {
                    let block_digest = lane.block_digests[block_index];
                    if peer_cached_blocks[dst_rank]
                        .borrow()
                        .contains(&block_digest)
                    {
                        phase1_cached_page_binds.push(PeerCachedPageBind {
                            lane_id: lane.lane_id,
                            dst_rank,
                            block_index,
                            block_digest,
                        });
                        prefix_reused_pages += 1;
                        continue;
                    }
                    phase1_page_copies.push(PeerPageCopy {
                        lane_id: lane.lane_id,
                        src_rank: lane.owner_rank,
                        dst_rank,
                        block_index,
                        src_page_id: lane.page_ids[block_index],
                        bytes: geometry.page_bytes,
                    });
                    phase1_page_copy_digests.push(block_digest);
                    peer_pages_allocated[dst_rank] += 1;
                    let b = geometry.page_bytes as u64;
                    phase1_tx[lane.owner_rank] += b;
                    phase1_rx[dst_rank] += b;
                    phase1_total_bytes += b;
                }
                if has_tail_page {
                    phase2_tail_page_copies.push(PeerPageCopy {
                        lane_id: lane.lane_id,
                        src_rank: lane.owner_rank,
                        dst_rank,
                        block_index: whole_pages,
                        src_page_id: lane.page_ids[whole_pages],
                        bytes: geometry.page_bytes,
                    });
                    peer_pages_allocated[dst_rank] += 1;
                    let b = geometry.page_bytes as u64;
                    phase2_tx[lane.owner_rank] += b;
                    phase2_rx[dst_rank] += b;
                    phase2_total_bytes += b;
                }
                phase2_state_copies.push(PeerStateCopy {
                    lane_id: lane.lane_id,
                    src_rank: lane.owner_rank,
                    dst_rank,
                    src_slot: narrow_slot,
                    dst_slot: narrow_slot,
                    state_bytes: geometry.state_row_bytes,
                    histogram_bytes: hist_bytes,
                });
                phase2_sampler_restores.push(SamplerRestoreSlot {
                    rank: dst_rank,
                    lane_id: lane.lane_id,
                    narrow_slot,
                    consumed_tokens: lane.consumed_tokens,
                    relocated_owner: false,
                });
                let state_b = (geometry.state_row_bytes + hist_bytes) as u64;
                phase2_tx[lane.owner_rank] += state_b;
                phase2_rx[dst_rank] += state_b;
                phase2_total_bytes += state_b;
            }
        }

        for (rank, (&needed, &available)) in peer_pages_allocated
            .iter()
            .zip(rank_free_pages.iter())
            .enumerate()
        {
            if needed > available {
                return Err(DualModeError::PeerKvExhausted {
                    rank,
                    needed,
                    available,
                });
            }
        }

        let phase1_bottleneck_bytes = phase1_tx
            .iter()
            .chain(phase1_rx.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let phase2_bottleneck_bytes = phase2_tx
            .iter()
            .chain(phase2_rx.iter())
            .copied()
            .max()
            .unwrap_or(0);

        Ok(WideToNarrowPlan {
            cursors,
            local_slot_moves,
            phase1_cached_page_binds,
            phase1_page_copies,
            phase1_page_copy_digests,
            phase2_tail_page_copies,
            phase2_state_copies,
            phase2_sampler_restores,
            prefix_reused_pages,
            peer_pages_allocated,
            phase1_total_bytes,
            phase1_bottleneck_bytes,
            phase1_estimated_us: geometry.bytes_to_us(phase1_bottleneck_bytes),
            phase2_total_bytes,
            phase2_bottleneck_bytes,
            phase2_estimated_us: geometry.bytes_to_us(phase2_bottleneck_bytes),
        })
    }

    #[test]
    fn differential_parity_dual_mode_planners_match_legacy_across_regimes_and_errors() {
        let geom = TransferGeometry::default();
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || -> u64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };

        // 1. Randomized valid fleets spanning inline/heap LaneIdSet, inline/heap SlotBitset (>512),
        //    inline/heap/sparse DenseSlotIndex, world_size in {2, 4, 8, 12}, 0..100% cache hits,
        //    and extreme lane IDs (0 and u64::MAX).
        for &(world, n_lanes, cap, hit_pct, sparse_slots) in &[
            (2usize, 0usize, 16usize, 0usize, false),
            (4, 1, 64, 50, false),
            (4, 64, 64, 50, false),
            (4, 65, 65, 100, false),
            (4, 256, 256, 50, false),
            (4, 512, 512, 0, false),
            (8, 540, 540, 25, false),     // > 512 lanes -> SlotBitset::Heap
            (12, 72, 72, 50, false),      // > 8 ranks -> RankBytes::Heap
            (4, 24, 1_000_000, 50, true), // sparse slots >= n and > DENSE_SLOT_LIMIT
        ] {
            let mut lanes = Vec::with_capacity(n_lanes);
            let mut peer_sets = vec![BTreeSet::new(); world];
            let mut used_rank_slots = BTreeSet::new();
            for i in 0..n_lanes {
                let rank = (next_u64() as usize) % world;
                let mut slot = if sparse_slots && i.is_multiple_of(3) {
                    cap - 1 - (i % 7)
                } else {
                    (next_u64() as usize) % cap.min(n_lanes.max(1))
                };
                while !used_rank_slots.insert((rank, slot)) {
                    slot = (slot + 1) % cap;
                }
                let lane_id = match i {
                    0 => 0,
                    1 => u64::MAX,
                    _ => 100 + (i as u64) * 17,
                };
                let whole = (next_u64() as usize) % 6;
                let has_tail = (next_u64() & 1) == 0;
                let consumed_tokens =
                    whole * geom.page_tokens + usize::from(has_tail) * ((i % 127) + 1);
                let mut digests = Vec::with_capacity(whole);
                for b in 0..whole {
                    let d = if (next_u64() as usize) % 100 < hit_pct {
                        let sd = bench_digest_u64(1 + ((b + i) as u64 % 8));
                        peer_sets[(rank + 1) % world].insert(sd);
                        sd
                    } else {
                        bench_digest_u64(50_000 + (i as u64) * 32 + b as u64)
                    };
                    digests.push(d);
                }
                let page_ids = (0..whole + usize::from(has_tail))
                    .map(|p| (i * 16 + p) as u32)
                    .collect();
                lanes.push(WideLaneSnapshot {
                    lane_id,
                    owner_rank: rank,
                    owner_slot: slot,
                    consumed_tokens,
                    pending_token: ((next_u64() & 1) == 0).then_some(i as u32),
                    penalties_active: (next_u64() & 1) == 0,
                    block_digests: digests,
                    page_ids,
                });
            }
            let free = vec![n_lanes * 8 + 16; world];
            let opt = plan_wide_to_narrow(&lanes, world, &peer_sets, &free, cap, geom);
            let legacy = legacy_plan_wide_to_narrow(&lanes, world, &peer_sets, &free, cap, geom);
            assert_eq!(
                opt, legacy,
                "plan_wide_to_narrow mismatch world={world} n={n_lanes} cap={cap}"
            );

            // Also verify already-sorted input path matches legacy bit-for-bit.
            let mut sorted_lanes = lanes.clone();
            sorted_lanes.sort_by_key(|l| (l.owner_rank, l.owner_slot, l.lane_id));
            let opt_s = plan_wide_to_narrow(&sorted_lanes, world, &peer_sets, &free, cap, geom);
            let leg_s =
                legacy_plan_wide_to_narrow(&sorted_lanes, world, &peer_sets, &free, cap, geom);
            assert_eq!(opt_s, leg_s, "sorted plan_wide_to_narrow mismatch");

            // Narrow -> Wide parity (including sparse high narrow_slot > DENSE_SLOT_LIMIT).
            let narrow: Vec<NarrowLaneSnapshot> = (0..n_lanes)
                .map(|i| NarrowLaneSnapshot {
                    lane_id: match i {
                        0 => 0,
                        1 => u64::MAX,
                        _ => 500 + (i as u64) * 13,
                    },
                    narrow_slot: if sparse_slots {
                        DENSE_SLOT_LIMIT + i * 3
                    } else {
                        (i * 37 + 5) % n_lanes.max(1)
                    },
                    whole_blocks: i % 8,
                    consumed_tokens: (i % 8) * geom.page_tokens + 11,
                    home_rank_hint: match i % 5 {
                        0 => Some(i % world),
                        1 => Some(world + 3), // out-of-range hint ignored
                        _ => None,
                    },
                })
                .collect();
            let max_per_rank = n_lanes.div_ceil(world).max(1);
            let opt_n2w = plan_narrow_to_wide(&narrow, world, max_per_rank);
            let leg_n2w = legacy_plan_narrow_to_wide(&narrow, world, max_per_rank);
            assert_eq!(
                opt_n2w, leg_n2w,
                "plan_narrow_to_wide mismatch world={world} n={n_lanes}"
            );
        }

        // 2. Error-path and precedence parity across every validation error variant.
        let peer_empty = vec![BTreeSet::new(); 4];
        let free_ok = vec![1024usize; 4];
        let mk_lane = |lane_id: u64, owner_rank: usize, owner_slot: usize| WideLaneSnapshot {
            lane_id,
            owner_rank,
            owner_slot,
            consumed_tokens: geom.page_tokens,
            pending_token: None,
            penalties_active: false,
            block_digests: vec![bench_digest_u64(lane_id)],
            page_ids: vec![1],
        };

        // Duplicate lane_id = 0 takes precedence over invalid owner_rank on the duplicate lane.
        let dup_zero = vec![mk_lane(0, 0, 0), mk_lane(0, 99, 99)];
        assert_eq!(
            plan_wide_to_narrow(&dup_zero, 4, &peer_empty, &free_ok, 16, geom),
            legacy_plan_wide_to_narrow(&dup_zero, 4, &peer_empty, &free_ok, 16, geom)
        );
        // Duplicate (owner_rank, owner_slot) in dense, sparse (>DENSE_SLOT_LIMIT), and overflow regimes.
        let dup_rs = vec![mk_lane(10, 1, 3), mk_lane(20, 1, 3)];
        for cap in [16usize, 100_000, usize::MAX] {
            assert_eq!(
                plan_wide_to_narrow(&dup_rs, 4, &peer_empty, &free_ok, cap, geom),
                legacy_plan_wide_to_narrow(&dup_rs, 4, &peer_empty, &free_ok, cap, geom),
                "dup_rs mismatch cap={cap}"
            );
        }
        // PeerKvExhausted reports exact lowest exhausted rank.
        let low_free = vec![100, 0, 0, 100];
        let two = vec![mk_lane(1, 0, 0), mk_lane(2, 1, 0)];
        assert_eq!(
            plan_wide_to_narrow(&two, 4, &peer_empty, &low_free, 16, geom),
            legacy_plan_wide_to_narrow(&two, 4, &peer_empty, &low_free, 16, geom)
        );
        // Duplicate narrow slot in both dense and sparse (> DENSE_SLOT_LIMIT) regimes.
        for slot in [7usize, DENSE_SLOT_LIMIT + 77] {
            let dup_ns = vec![
                NarrowLaneSnapshot {
                    lane_id: 1,
                    narrow_slot: slot,
                    home_rank_hint: None,
                    whole_blocks: 1,
                    consumed_tokens: 128,
                },
                NarrowLaneSnapshot {
                    lane_id: 2,
                    narrow_slot: slot,
                    home_rank_hint: None,
                    whole_blocks: 1,
                    consumed_tokens: 128,
                },
            ];
            assert_eq!(
                plan_narrow_to_wide(&dup_ns, 4, 8),
                legacy_plan_narrow_to_wide(&dup_ns, 4, 8),
                "dup_ns mismatch slot={slot}"
            );
        }
        // Duplicate lane_id = 0 in plan_narrow_to_wide.
        let dup_n2w_zero = vec![
            NarrowLaneSnapshot {
                lane_id: 0,
                narrow_slot: 0,
                home_rank_hint: None,
                whole_blocks: 1,
                consumed_tokens: 128,
            },
            NarrowLaneSnapshot {
                lane_id: 0,
                narrow_slot: 1,
                home_rank_hint: None,
                whole_blocks: 1,
                consumed_tokens: 128,
            },
        ];
        assert_eq!(
            plan_narrow_to_wide(&dup_n2w_zero, 4, 8),
            legacy_plan_narrow_to_wide(&dup_n2w_zero, 4, 8)
        );
    }

    #[test]
    fn narrow_catalog_partition_accepts_sa_extended_verifiers_and_rejects_conflicting_widths() {
        let contract = dual_contract(1);
        let mk = |name: &str, batch: u64, width: u64, packed: u64, drafts: u64| {
            let mut row = exec_row(name, batch, width);
            row.packed_token_capacity = packed;
            row.draft_tokens = Some(drafts);
            row.verify_tokens = Some(width);
            row
        };
        let ok = vec![
            mk("narrow-packed-proposal1x6-drafts5", 1, 6, 1, 5),
            mk("narrow-packed-verify1x16-drafts5-tokens6", 1, 16, 6, 5),
            mk("narrow-packed-verify1x16-drafts5-tokens16", 1, 16, 16, 5),
        ];
        let part = NarrowCatalogPartition::from_execution_graphs(&ok, &contract)
            .expect("SA-extended narrow proposal/verify pair must validate");
        assert_eq!(part.narrow_max_batch, 1);

        let conflict = vec![
            mk("narrow-packed-proposal1x6-drafts5", 1, 6, 1, 5),
            mk("narrow-packed-verify1x6-drafts5-tokens6", 1, 6, 6, 5),
            mk("narrow-packed-verify1x16-drafts5-tokens16", 1, 16, 16, 5),
        ];
        assert!(
            NarrowCatalogPartition::from_execution_graphs(&conflict, &contract).is_err(),
            "conflicting narrow verifier widths for (B=1, D=5) must fail closed"
        );
    }
}
