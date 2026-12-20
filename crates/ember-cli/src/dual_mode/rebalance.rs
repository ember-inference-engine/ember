//! Sub-millisecond live PCIe P2P lane migration across DP-EP Wide ranks
//! (`david/ember#2334`).
//!
//! Because Ember hosts all `W` DP-Attention + EP-MoE ranks inside one process
//! (`RankWorld`), every live decoding lane owns its client `LaneSink` socket
//! directly and shares identical DeepSeek-V4.1 8-plane MLA KV page geometry
//! (`113,920 B / 128-tok page` = `890 B/tok`) and sealed continuation rows
//! (`3,043,840 B / slot`) across all `W` GPUs via [`PeerMemoryTable`].
//!
//! Migrating a live 4k-token lane across PCIe Gen4 x16 (`27–28 GB/s`) transfers
//! at most `3.56 MiB` KV + `3.04 MiB` sealed continuation state (`~0.24 ms`),
//! and `< 0.15 ms` when the shared system preamble already exists on the
//! destination rank and is satisfied via local GDDR7 D2D (`~1,800 GB/s`,
//! `0 B` PCIe P2P) using [`BlockDigest`] deduplication.
//!
//! This module provides three composable building blocks:
//!
//! 1. **Shared `BlockDigest`-deduped KV page transfer**
//!    ([`plan_digest_deduped_lane_pages`] / [`execute_digest_deduped_lane_pages`]):
//!    reusable by both live Wide lane migration and Wide P2P prefix hydration.
//! 2. **Deterministic Wide rebalance planner** ([`plan_wide_rebalance`]):
//!    handles three triggers under a hard per-step P2P byte cap and anti-thrash
//!    cooldowns:
//!    - [`WideRebalanceReason::BucketDrop`]: eliminates DP-EP lockstep batch
//!      padding (`B=128 -> 64`, `B=64 -> 32`, `B=32 -> 16`, etc.) when stragglers
//!      skew active lane counts across ranks.
//!    - [`WideRebalanceReason::PrefillEvacuation`]: elastic single-node
//!      `1P+3D` / `2P+2D` disaggregation — evacuates active decode lanes off a
//!      rank with heavy queued/active prefill onto sibling decode ranks.
//!    - [`WideRebalanceReason::KvPressure`]: relieves a KV-pressured rank
//!      before pool exhaustion without raising the lockstep decode bucket.
//! 3. **Coalesced P2P + local-D2D executor** ([`execute_wide_rebalance_p2p`]):
//!    runs over any [`PeerCopyBackend`] (`CudaPeerBackend` on live GPUs,
//!    `MockVramPeerBackend` in bit-exact 4-rank tests).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{ensure, Result};

use crate::session_cache::BlockDigest;

use super::transfer::{
    coalesce_local_page_copies, coalesce_peer_page_copies, PeerCopyBackend, PeerMemoryTable,
    ResolvedPageCopy,
};
use super::{
    TransferGeometry, DEFAULT_ADMISSION_HISTOGRAM_BYTES, DEFAULT_PAGE_BYTES, DEFAULT_PAGE_TOKENS,
    DEFAULT_STATE_ROW_BYTES, MEASURED_PCIE_GEN4_PEER_GB_S,
};

/// Default minimum Wide steps between consecutive rebalance events.
pub const DEFAULT_WIDE_REBALANCE_COOLDOWN_ROUNDS: u64 = 16;
/// Default minimum Wide steps before the same lane may be migrated a second time.
pub const DEFAULT_PER_LANE_MIGRATION_COOLDOWN_ROUNDS: u64 = 32;
/// Hard per-step PCIe P2P byte cap (`48 MiB` ≈ `1.7 ms` at `28 GB/s`), large
/// enough to cover live `b595` `256->128` (`11` moves) and `64->32` (`9` moves)
/// bucket drops when shared system preambles hit `BlockDigest` local D2D dedup.
pub const DEFAULT_MAX_REBALANCE_BYTES_PER_STEP: usize = 48 * 1024 * 1024;
/// Single-lane long-context PCIe P2P byte cap (`192 MiB` ≈ `6.9 ms` at
/// `28 GB/s`), allowing one long-context lane (`64k–215k` tokens, e.g. live
/// `omp` agentic turns generating `9k–15k` tokens over `260–515 s`) to migrate
/// solo for `BucketDrop`, `PrefillEvacuation`, or `KvPressure` while keeping
/// multi-lane steps capped at [`DEFAULT_MAX_REBALANCE_BYTES_PER_STEP`].
pub const DEFAULT_MAX_SINGLE_LANE_REBALANCE_BYTES: usize = 192 * 1024 * 1024;
/// Minimum remaining decode budget required before a solo lane may exceed
/// `max_bytes_per_step` up to `max_single_lane_bytes` (so a `2–6.9 ms` P2P
/// transfer amortizes over `>= 32` remaining decode tokens).
pub const DEFAULT_SINGLE_LANE_OVERSIZE_MIN_BUDGET: u32 = 32;
/// Minimum remaining decode budget required before migrating a live lane.
pub const DEFAULT_MIN_REMAINING_BUDGET: u32 = 8;
/// Default queued prefill token threshold that triggers elastic `1P+3D`/`2P+2D`
/// decode evacuation off the prefilling rank.
pub const DEFAULT_PREFILL_EVACUATION_MIN_TOKENS: usize = 4_096;
/// Heavy prefill token threshold (`16k` remaining uncached tokens) above which
/// multi-lane `PrefillEvacuation` may also use `max_single_lane_bytes` (paying
/// `<= 6.9 ms` once to avoid `>= 150–400 ms` of coexec/prefill contention).
pub const DEFAULT_HEAVY_PREFILL_EVACUATION_MIN_TOKENS: usize = 16_384;
/// Maximum destination rank request-slot utilization (basis points, `75%`)
/// permitted after absorbing a `PrefillEvacuation` lane. Prevents elastic
/// `1P+3D` from draining a rank to `0` while sibling ranks are pinned near
/// `max_batch` (which otherwise sacrifices `1/W` of fleet decode capacity and
/// stalls queued clients).
pub const DEFAULT_PREFILL_EVACUATION_MAX_DST_UTIL_BPS: u32 = 7_500;
/// Default low-free-KV watermark (`15%`, 1,500 bps) for `KvPressure` relief.
pub const DEFAULT_KV_PRESSURE_LOW_BPS: u32 = 1_500;
/// Default donor free-KV floor (`35%`, 3,500 bps) for `KvPressure` relief.
pub const DEFAULT_KV_PRESSURE_DONOR_BPS: u32 = 3_500;
/// Maximum number of lanes migrated in a single Wide rebalance step (`12` covers
/// live `b595` `[131,127,136,116]` `256->128` 11-move and `[29,41,32,14]`
/// `64->32` 9-move skew events, `c132911`).
pub const DEFAULT_MAX_LANES_PER_STEP: usize = 12;
/// Minimum target Wide bucket for pure `BucketDrop` rebalancing.
///
/// DeepSeek V4.1 captures Wide `b6` and `b8` speculative graphs
/// (`packed-proposal{6,8}x6`, `packed-verify{6,8}x6-*`) alongside `b16+`.
/// While Narrow TP4-EP4 takes over at `<= 16` fleet lanes, the `17..32`
/// Wide drain tail spent `233.4 s` pinned in `b16` (`p48/p64`, `39–45 ms/rnd`)
/// on skewed states such as `[3, 11, 2, 4]` and `[3, 10, 2, 3]` on `e8b17a30`.
/// Lowering the floor to `6` enables `b16 -> b8` (`25..32` fleet lanes) and
/// `b16 -> b6` (`17..24` fleet lanes) for a one-time `< 1.7 ms` P2P move while
/// never churning below `b6`.
pub const DEFAULT_MIN_BUCKET_DROP_TARGET: usize = 6;

/// How a [`BlockDigest`] hit already resident on `dst_rank` is materialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DigestDedupMode {
    /// Bind the existing `dst_rank` physical page directly without copying
    /// (zero-copy pin-bind for `LiveMirror` or Wide P2P prefix hydration).
    ZeroCopyBind,
    /// Copy the already-resident `dst_rank` physical page into the lane's fresh
    /// `dst_rank` `PageLease` via local GDDR7 `cuMemcpyDtoDAsync` (`~1,800 GB/s`,
    /// `0 B` PCIe P2P, zero cross-entry pin lifetime coupling).
    LocalD2dIntoLease,
}

/// Logical plan partitioning one lane's completed whole KV pages (`0..whole_blocks`)
/// into zero-copy binds, local D2D copies, and coalesced remote PCIe P2P copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DigestDedupPlan {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) dst_rank: usize,
    /// `(block_index, dst_resident_phys_page_id, digest)` for [`DigestDedupMode::ZeroCopyBind`].
    pub(crate) zero_copy_binds: Vec<(usize, u32, BlockDigest)>,
    /// `(src_resident_dst_rank_page_id, dst_lease_page_id)` for [`DigestDedupMode::LocalD2dIntoLease`].
    pub(crate) local_d2d_pairs: Vec<(u32, u32)>,
    /// Remote PCIe P2P copies for blocks absent from `dst_rank`.
    pub(crate) remote_p2p_copies: Vec<ResolvedPageCopy>,
    /// Number of completed whole blocks deduplicated locally on `dst_rank`.
    pub(crate) dedup_hit_blocks: usize,
    /// Number of completed whole blocks requiring remote PCIe P2P copy.
    pub(crate) remote_p2p_blocks: usize,
}

/// Partition one lane's whole KV blocks (`0..whole_blocks`) against `dst_rank`'s
/// resident `BlockDigest -> phys_page_id` map.
///
/// - In [`DigestDedupMode::ZeroCopyBind`], `dst_lease_pages` need only provide
///   fresh page IDs for remote misses (indexed by `block_index`, or `dst_lease_pages[b]`
///   when `b` is a miss).
/// - In [`DigestDedupMode::LocalD2dIntoLease`], `dst_lease_pages` supplies the
///   destination `PageLease` physical page ID for every block `0..whole_blocks`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_digest_deduped_lane_pages(
    lane_id: u64,
    src_rank: usize,
    dst_rank: usize,
    src_page_ids: &[u32],
    whole_block_digests: &[BlockDigest],
    dst_lease_pages: &[u32],
    dst_resident_pages: &BTreeMap<BlockDigest, u32>,
    mode: DigestDedupMode,
) -> Result<DigestDedupPlan> {
    let whole_blocks = whole_block_digests.len();
    ensure!(
        src_rank != dst_rank,
        "lane {lane_id}: src_rank and dst_rank must differ (got {src_rank})"
    );
    ensure!(
        src_page_ids.len() >= whole_blocks,
        "lane {lane_id}: src_page_ids len {} < whole_blocks {whole_blocks}",
        src_page_ids.len()
    );
    ensure!(
        dst_lease_pages.len() >= whole_blocks,
        "lane {lane_id}: dst_lease_pages len {} < whole_blocks {whole_blocks}",
        dst_lease_pages.len()
    );

    let mut zero_copy_binds = Vec::new();
    let mut local_d2d_pairs = Vec::new();
    let mut remote_p2p_copies = Vec::new();

    for (block_index, &digest) in whole_block_digests.iter().enumerate() {
        if let Some(&resident_phys) = dst_resident_pages.get(&digest) {
            match mode {
                DigestDedupMode::ZeroCopyBind => {
                    zero_copy_binds.push((block_index, resident_phys, digest));
                }
                DigestDedupMode::LocalD2dIntoLease => {
                    local_d2d_pairs.push((resident_phys, dst_lease_pages[block_index]));
                }
            }
        } else {
            remote_p2p_copies.push(ResolvedPageCopy {
                lane_id,
                src_rank,
                dst_rank,
                block_index,
                src_page_id: src_page_ids[block_index],
                dst_page_id: dst_lease_pages[block_index],
            });
        }
    }

    let dedup_hit_blocks = match mode {
        DigestDedupMode::ZeroCopyBind => zero_copy_binds.len(),
        DigestDedupMode::LocalD2dIntoLease => local_d2d_pairs.len(),
    };
    let remote_p2p_blocks = remote_p2p_copies.len();

    Ok(DigestDedupPlan {
        lane_id,
        src_rank,
        dst_rank,
        zero_copy_binds,
        local_d2d_pairs,
        remote_p2p_copies,
        dedup_hit_blocks,
        remote_p2p_blocks,
    })
}

/// Byte and DMA-op receipt returned by [`execute_digest_deduped_lane_pages`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DigestDedupTransferStats {
    pub(crate) p2p_bytes: usize,
    pub(crate) local_d2d_bytes: usize,
    pub(crate) dedup_saved_p2p_bytes: usize,
    pub(crate) p2p_ops: usize,
    pub(crate) local_d2d_ops: usize,
}

/// Execute one [`DigestDedupPlan`] on `dst_rank`'s `stream` using coalesced
/// local GDDR7 D2D runs and coalesced PCIe P2P runs. Does not synchronize
/// `stream` so callers can batch multiple lanes behind one `stream_sync`.
pub(crate) fn execute_digest_deduped_lane_pages<B: PeerCopyBackend>(
    plan: &DigestDedupPlan,
    memory: &PeerMemoryTable,
    stream: u64,
    backend: &B,
) -> Result<DigestDedupTransferStats> {
    let mut stats = DigestDedupTransferStats {
        dedup_saved_p2p_bytes: plan
            .dedup_hit_blocks
            .saturating_mul(memory.total_page_bytes()),
        ..Default::default()
    };

    if !plan.local_d2d_pairs.is_empty() {
        let local_ops = coalesce_local_page_copies(&plan.local_d2d_pairs, plan.dst_rank, memory)?;
        for op in &local_ops {
            backend.copy_dtod_async(plan.dst_rank, stream, op.dst_va, op.src_va, op.bytes)?;
            stats.local_d2d_bytes = stats.local_d2d_bytes.saturating_add(op.bytes);
            stats.local_d2d_ops += 1;
        }
    }

    if !plan.remote_p2p_copies.is_empty() {
        let peer_ops = coalesce_peer_page_copies(&plan.remote_p2p_copies, memory)?;
        for op in &peer_ops {
            backend.copy_peer_async(
                op.dst_rank,
                stream,
                op.dst_va,
                op.dst_ctx,
                op.src_va,
                op.src_ctx,
                op.bytes,
            )?;
            stats.p2p_bytes = stats.p2p_bytes.saturating_add(op.bytes);
            stats.p2p_ops += 1;
        }
    }

    Ok(stats)
}

/// Policy knobs controlling deterministic live Wide lane rebalancing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WideRebalancePolicy {
    pub(crate) enabled: bool,
    pub(crate) cooldown_rounds: u64,
    pub(crate) per_lane_cooldown_rounds: u64,
    pub(crate) max_bytes_per_step: usize,
    /// Upper PCIe P2P byte bound for a solo long-context lane migration (or a
    /// heavy-prefill evacuation) when `max_single_lane_bytes > max_bytes_per_step`.
    pub(crate) max_single_lane_bytes: usize,
    /// Minimum `remaining_budget` required before a solo lane may exceed
    /// `max_bytes_per_step` up to `max_single_lane_bytes`.
    pub(crate) single_lane_oversize_min_budget: u32,
    pub(crate) max_lanes_per_step: usize,
    /// Minimum target bucket for pure `BucketDrop` moves (avoids low-ROI
    /// churn below Wide DP4-EP4's `~32 ms` weight-bandwidth floor at `B<=16`).
    pub(crate) min_bucket_drop_target: usize,
    pub(crate) min_remaining_budget: u32,
    /// Whether `PrefillEvacuation` (elastic `1P+3D`) is permitted. Live serving
    /// enables this automatically when the loaded package declares wide
    /// `coexec_prefill` support (`ep_coexec_prefill_max_tokens > 0` and wide
    /// `coexec_prefill*` graphs); packages without `coexec_prefill` keep
    /// `BucketDrop` and `KvPressure` active while skipping `PrefillEvacuation`.
    pub(crate) prefill_evacuation_enabled: bool,
    pub(crate) prefill_evacuation_min_tokens: usize,
    /// Upper bound (basis points, `0..=10_000`) on destination rank
    /// request-slot utilization after absorbing an evacuated decode lane.
    pub(crate) prefill_evacuation_max_dst_util_bps: u32,
    pub(crate) kv_pressure_low_bps: u32,
    pub(crate) kv_pressure_donor_bps: u32,
    /// Minimum free KV pages that must remain on `dst_rank` after receiving a
    /// migrated lane (safety margin for subsequent decode page growth).
    pub(crate) min_dst_free_kv_pages_after: usize,
    pub(crate) geometry: TransferGeometry,
}

impl Default for WideRebalancePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            cooldown_rounds: DEFAULT_WIDE_REBALANCE_COOLDOWN_ROUNDS,
            per_lane_cooldown_rounds: DEFAULT_PER_LANE_MIGRATION_COOLDOWN_ROUNDS,
            max_bytes_per_step: DEFAULT_MAX_REBALANCE_BYTES_PER_STEP,
            max_single_lane_bytes: DEFAULT_MAX_SINGLE_LANE_REBALANCE_BYTES,
            single_lane_oversize_min_budget: DEFAULT_SINGLE_LANE_OVERSIZE_MIN_BUDGET,
            max_lanes_per_step: DEFAULT_MAX_LANES_PER_STEP,
            min_bucket_drop_target: DEFAULT_MIN_BUCKET_DROP_TARGET,
            min_remaining_budget: DEFAULT_MIN_REMAINING_BUDGET,
            prefill_evacuation_enabled: true,
            prefill_evacuation_min_tokens: DEFAULT_PREFILL_EVACUATION_MIN_TOKENS,
            prefill_evacuation_max_dst_util_bps: DEFAULT_PREFILL_EVACUATION_MAX_DST_UTIL_BPS,
            kv_pressure_low_bps: DEFAULT_KV_PRESSURE_LOW_BPS,
            kv_pressure_donor_bps: DEFAULT_KV_PRESSURE_DONOR_BPS,
            min_dst_free_kv_pages_after: 16,
            geometry: TransferGeometry {
                page_bytes: DEFAULT_PAGE_BYTES,
                page_tokens: DEFAULT_PAGE_TOKENS,
                state_row_bytes: DEFAULT_STATE_ROW_BYTES,
                histogram_bytes: DEFAULT_ADMISSION_HISTOGRAM_BYTES,
                peer_bandwidth_gb_s: MEASURED_PCIE_GEN4_PEER_GB_S,
            },
        }
    }
}

impl WideRebalancePolicy {
    /// Per-lane P2P byte cap for a solo migration (`moves.is_empty()` or 1-lane
    /// `KvPressure`), lifting the cap from `max_bytes_per_step` up to
    /// `max_single_lane_bytes` when the lane carries enough remaining decode
    /// budget to amortize the one-time transfer (or unconditionally when
    /// `ignore_budget_gate` is set for pool-safety `KvPressure` relief).
    #[inline]
    #[must_use]
    pub(crate) fn single_lane_byte_cap(
        &self,
        remaining_budget: u32,
        ignore_budget_gate: bool,
    ) -> usize {
        if self.max_single_lane_bytes > self.max_bytes_per_step
            && (ignore_budget_gate || remaining_budget >= self.single_lane_oversize_min_budget)
        {
            self.max_single_lane_bytes
        } else {
            self.max_bytes_per_step
        }
    }
}

#[inline]
#[must_use]
fn is_heavy_prefill_rank(queued_prefill_tokens: usize, policy: &WideRebalancePolicy) -> bool {
    policy.prefill_evacuation_enabled
        && queued_prefill_tokens >= policy.prefill_evacuation_min_tokens
}

#[inline]
#[must_use]
fn is_evacuated_prefill_rank(
    active_decode_lanes: usize,
    queued_prefill_tokens: usize,
    policy: &WideRebalancePolicy,
) -> bool {
    active_decode_lanes == 0 && is_heavy_prefill_rank(queued_prefill_tokens, policy)
}

/// Prometheus / `/health` labels for [`WideRebalanceReason`], in fixed index
/// order matching [`WideRebalanceReason::index`].
pub(crate) const WIDE_REBALANCE_REASON_LABELS: [&str; 4] = [
    "bucket_drop",
    "bucket_drop_progress",
    "prefill_evacuation",
    "kv_pressure",
];

/// Why [`plan_wide_rebalance`] emitted a live migration plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WideRebalanceReason {
    /// Drops the fleet lockstep CUDA graph bucket (`bucket_before -> bucket_after`).
    BucketDrop {
        bucket_before: usize,
        bucket_after: usize,
    },
    /// Makes bounded multi-step progress toward dropping the fleet lockstep
    /// CUDA graph bucket (`bucket_before -> target_bucket`) when clearing all
    /// excess in a single step exceeds `max_lanes_per_step` or
    /// `max_bytes_per_step`.
    BucketDropProgress {
        bucket_before: usize,
        target_bucket: usize,
    },
    /// Elastic single-node `1P+3D` / `2P+2D` disaggregation: evacuates decode
    /// lanes off a rank carrying heavy queued/active prefill.
    PrefillEvacuation { prefill_rank: usize },
    /// Relieves a KV-pressured rank onto a high-headroom sibling rank without
    /// increasing the fleet lockstep batch bucket.
    KvPressure { pressured_rank: usize },
}

impl WideRebalanceReason {
    /// Fixed slot index into `WIDE_REBALANCE_REASON_LABELS` and per-reason
    /// atomic counters.
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::BucketDrop { .. } => 0,
            Self::BucketDropProgress { .. } => 1,
            Self::PrefillEvacuation { .. } => 2,
            Self::KvPressure { .. } => 3,
        }
    }
}

/// One live decoding lane eligible for cross-rank PCIe P2P migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MigrationCandidate {
    pub(crate) lane_id: u64,
    pub(crate) src_slot: usize,
    pub(crate) consumed_tokens: usize,
    pub(crate) remaining_budget: u32,
    pub(crate) penalties_active: bool,
    /// Wide step on which this lane was last migrated (`None` if never migrated).
    pub(crate) last_migrated_step: Option<u64>,
    /// Digests of completed whole KV blocks (`0..consumed_tokens / page_tokens`).
    pub(crate) whole_block_digests: Vec<BlockDigest>,
    /// Total physical KV pages needed on `dst_rank` (`consumed_tokens.div_ceil(page_tokens)`).
    pub(crate) total_pages: usize,
}

#[inline]
#[must_use]
fn free_kv_bps_of(free_kv_pages: usize, total_kv_pages: usize) -> u32 {
    if total_kv_pages == 0 {
        return 10_000;
    }
    let num = (free_kv_pages as u128).saturating_mul(10_000);
    let bps = num / (total_kv_pages as u128);
    u32::try_from(bps).unwrap_or(10_000).min(10_000)
}

/// Lightweight `Copy` per-rank scalar summary exchanged in Phase 0 of
/// `try_wide_rebalance_step` so balanced Wide waves return immediately with
/// zero `BlockDigest` hashing/cloning, zero `BTreeSet` cloning, and zero
/// `lane_last_migrated` mutex contention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WideRankLoadSummary {
    pub(crate) rank: usize,
    pub(crate) active_decode_lanes: usize,
    pub(crate) eligible_decode_lanes: usize,
    pub(crate) queued_prefill_tokens: usize,
    pub(crate) free_kv_pages: usize,
    pub(crate) total_kv_pages: usize,
    pub(crate) free_request_slots: usize,
    pub(crate) request_slot_capacity: usize,
    /// Conflict-free physical transfer snapshot rows immediately available on
    /// this rank (unpinned/reclaimable hot ring rows plus idle carved overflow
    /// `transfer_row`, if any). Bounds per-rank outgoing/incoming moves per
    /// rebalance step so plans never exceed physical transfer rows and abort
    /// in Stage 1.
    pub(crate) available_tx_rows: usize,
}

impl WideRankLoadSummary {
    #[must_use]
    pub(crate) fn free_kv_bps(&self) -> u32 {
        free_kv_bps_of(self.free_kv_pages, self.total_kv_pages)
    }
}

/// Phase-0 scalar pre-check outcome indicating whether any rebalance trigger
/// can fire and which ranks may act as migration sources or destinations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WideRebalancePhase0 {
    pub(crate) triggered: bool,
    pub(crate) source_rank_mask: u64,
    pub(crate) dst_rank_mask: u64,
}

impl WideRebalancePhase0 {
    #[inline]
    #[must_use]
    pub(crate) fn is_source(&self, rank: usize) -> bool {
        if rank >= 64 {
            self.triggered
        } else {
            (self.source_rank_mask & (1u64 << rank)) != 0
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_dst(&self, rank: usize) -> bool {
        if rank >= 64 {
            self.triggered
        } else {
            (self.dst_rank_mask & (1u64 << rank)) != 0
        }
    }
}

#[inline]
fn rank_bit(rank: usize) -> u64 {
    if rank < 64 {
        1u64 << rank
    } else {
        u64::MAX
    }
}

/// Per-rank Wide load, KV headroom, prefill pressure, and migratable lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WideRankLoadSnapshot {
    pub(crate) rank: usize,
    /// Total active decode lanes currently executing on this rank (including
    /// any non-migratable lanes such as image/prefill lanes).
    pub(crate) active_decode_lanes: usize,
    /// Queued or in-flight prefill tokens on this rank (drives `PrefillEvacuation`).
    pub(crate) queued_prefill_tokens: usize,
    pub(crate) free_kv_pages: usize,
    pub(crate) total_kv_pages: usize,
    pub(crate) free_request_slots: usize,
    /// Total request-slot capacity on this rank (`max_batch`). Used with
    /// `free_request_slots` so `PrefillEvacuation` destination utilization
    /// accounts for held `done` and active prefill slots in addition to
    /// `active_decode_lanes`. When `0` (legacy/synthetic snapshots), callers
    /// fall back to `active_decode_lanes + free_request_slots`.
    pub(crate) request_slot_capacity: usize,
    /// Conflict-free physical transfer snapshot rows immediately available on
    /// this rank for Stage 1a/1b sealing and restore staging.
    pub(crate) available_tx_rows: usize,
    /// Resident whole-block digests already cached on this rank (`SessionCache`
    /// and `DualModePeerBlockCache`), shared via [`Arc`] so Phase 1 never
    /// deep-clones the resident `BTreeSet`.
    pub(crate) resident_digests: Arc<BTreeSet<BlockDigest>>,
    /// Eligible live decoding lanes on this rank.
    pub(crate) candidates: Vec<MigrationCandidate>,
}

impl WideRankLoadSnapshot {
    #[must_use]
    pub(crate) fn free_kv_bps(&self) -> u32 {
        free_kv_bps_of(self.free_kv_pages, self.total_kv_pages)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn summary(
        &self,
        current_step: u64,
        policy: &WideRebalancePolicy,
    ) -> WideRankLoadSummary {
        WideRankLoadSummary {
            rank: self.rank,
            active_decode_lanes: self.active_decode_lanes,
            eligible_decode_lanes: self
                .candidates
                .iter()
                .filter(|cand| candidate_eligible(cand, current_step, policy))
                .count(),
            queued_prefill_tokens: self.queued_prefill_tokens,
            free_kv_pages: self.free_kv_pages,
            total_kv_pages: self.total_kv_pages,
            free_request_slots: self.free_request_slots,
            request_slot_capacity: self.request_slot_capacity,
            available_tx_rows: self.available_tx_rows,
        }
    }
}

/// One planned live lane migration from `src_rank` to `dst_rank`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlannedLaneMigration {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) src_slot: usize,
    pub(crate) dst_rank: usize,
    pub(crate) total_pages: usize,
    pub(crate) dedup_hit_blocks: usize,
    pub(crate) remote_p2p_blocks: usize,
    pub(crate) penalties_active: bool,
    /// Estimated net remote PCIe P2P bytes (deduped whole KV blocks + sealed
    /// continuation state row + conditional histogram row).
    pub(crate) estimated_p2p_bytes: usize,
}

/// Complete deterministic migration plan agreed across all `W` Wide ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WideRebalancePlan {
    pub(crate) step: u64,
    pub(crate) reason: WideRebalanceReason,
    pub(crate) moves: Vec<PlannedLaneMigration>,
    pub(crate) total_estimated_p2p_bytes: usize,
    pub(crate) estimated_p2p_ms: u32,
    pub(crate) post_rank_lanes: Vec<usize>,
}

/// Smallest captured wide batch bucket `>= lanes` from sorted `wide_buckets`.
/// Returns `0` for `lanes == 0`, and falls back to `lanes` if `lanes` exceeds
/// the largest bucket (or if `wide_buckets` is empty).
#[must_use]
pub(crate) fn bucket_for_lanes(lanes: usize, wide_buckets: &[usize]) -> usize {
    if lanes == 0 {
        return 0;
    }
    wide_buckets
        .iter()
        .copied()
        .find(|&b| b >= lanes)
        .unwrap_or(lanes)
}

/// Estimate net PCIe P2P bytes for moving `cand` onto `dst_rank` given `dst`'s
/// resident `BlockDigest` set and `geometry`.
#[must_use]
pub(crate) fn estimate_migration_p2p_bytes(
    cand: &MigrationCandidate,
    dst_resident: &BTreeSet<BlockDigest>,
    geometry: &TransferGeometry,
) -> (usize, usize, usize) {
    let dedup_hits = cand
        .whole_block_digests
        .iter()
        .filter(|d| dst_resident.contains(*d))
        .count();
    let remote_blocks = cand.whole_block_digests.len().saturating_sub(dedup_hits);
    let kv_bytes = remote_blocks.saturating_mul(geometry.page_bytes);
    let hist_bytes = if cand.penalties_active {
        geometry.histogram_bytes
    } else {
        0
    };
    let total = kv_bytes
        .saturating_add(geometry.state_row_bytes)
        .saturating_add(hist_bytes);
    (total, dedup_hits, remote_blocks)
}

fn candidate_eligible(
    cand: &MigrationCandidate,
    current_step: u64,
    policy: &WideRebalancePolicy,
) -> bool {
    if cand.remaining_budget < policy.min_remaining_budget {
        return false;
    }
    if let Some(last) = cand.last_migrated_step {
        if current_step.saturating_sub(last) < policy.per_lane_cooldown_rounds {
            return false;
        }
    }
    true
}

fn estimate_p2p_ms_rounded(bytes: usize, bw_gb_s: f64) -> u32 {
    if bytes == 0 || bw_gb_s <= 0.0 {
        return 0;
    }
    let ms = (bytes as f64) / (bw_gb_s * 1.0e6);
    ms.ceil().clamp(0.0, u32::MAX as f64) as u32
}

/// Evaluate the exact necessary scalar preconditions of [`plan_wide_rebalance`]
/// over `W` lightweight [`WideRankLoadSummary`] records with zero heap
/// allocations on in-order inputs.
///
/// Soundness & exact planner-parity invariants:
/// 1. Whenever [`plan_wide_rebalance`] can return `Some(plan)` on the full
///    snapshots corresponding to `summaries`, this function MUST return
///    `triggered == true`, with every potential source rank marked in
///    `source_rank_mask` and every potential destination rank marked in
///    `dst_rank_mask`.
/// 2. Whenever `triggered == true`, stripping `candidates` on non-source ranks
///    and `resident_digests` on non-destination ranks MUST yield the exact same
///    `plan_wide_rebalance` result as the full snapshots. In particular, if the
///    heaviest eligible `PrefillEvacuation` rank or lowest-KV `KvPressure` rank
///    passes its `max_by`/`min_by` filter but fails downstream destination
///    capacity, it is still marked in `source_rank_mask` whenever another
///    trigger fires so Phase 1 never masks it and falls through to a secondary
///    rank.
#[must_use]
pub(crate) fn wide_rebalance_phase0(
    summaries: &[WideRankLoadSummary],
    wide_buckets: &[usize],
    current_step: u64,
    last_rebalance_step: Option<u64>,
    policy: &WideRebalancePolicy,
) -> WideRebalancePhase0 {
    let w = summaries.len();
    if !policy.enabled || w < 2 {
        return WideRebalancePhase0::default();
    }
    if let Some(last) = last_rebalance_step {
        if current_step.saturating_sub(last) < policy.cooldown_rounds {
            return WideRebalancePhase0::default();
        }
    }

    let in_order = summaries.iter().enumerate().all(|(idx, s)| s.rank == idx);
    let mut sorted_buf: Vec<WideRankLoadSummary>;
    let ordered: &[WideRankLoadSummary] = if in_order {
        summaries
    } else {
        sorted_buf = summaries.to_vec();
        sorted_buf.sort_by_key(|s| s.rank);
        if sorted_buf.iter().enumerate().any(|(idx, s)| s.rank != idx) {
            return WideRebalancePhase0::default();
        }
        &sorted_buf
    };

    let mut total_lanes = 0usize;
    let mut max_before = 0usize;
    for s in ordered {
        total_lanes = total_lanes.saturating_add(s.active_decode_lanes);
        max_before = max_before.max(s.active_decode_lanes);
    }
    if total_lanes == 0 {
        return WideRebalancePhase0::default();
    }
    let bucket_before = bucket_for_lanes(max_before, wide_buckets);

    let mut out = WideRebalancePhase0::default();

    // Priority 1: BucketDrop / BucketDropProgress necessary conditions.
    let min_possible_max = total_lanes.div_ceil(w);
    let ideal_bucket = bucket_for_lanes(min_possible_max, wide_buckets);
    if ideal_bucket < bucket_before && policy.max_lanes_per_step > 0 {
        for &target_bucket in wide_buckets {
            if target_bucket < min_possible_max
                || target_bucket < policy.min_bucket_drop_target
                || target_bucket >= bucket_before
            {
                continue;
            }
            let mut excess = 0usize;
            let mut dst_cap = 0usize;
            let mut srcs_have_eligible = true;
            let mut any_src_tx = false;
            let mut any_dst_tx = false;
            let mut src_mask = 0u64;
            let mut dst_mask = 0u64;
            for s in ordered {
                if s.active_decode_lanes > target_bucket {
                    let over = s.active_decode_lanes - target_bucket;
                    if s.eligible_decode_lanes < over {
                        srcs_have_eligible = false;
                        break;
                    }
                    excess = excess.saturating_add(over);
                    any_src_tx |= s.available_tx_rows > 0;
                    src_mask |= rank_bit(s.rank);
                } else if s.active_decode_lanes < target_bucket
                    && !is_evacuated_prefill_rank(
                        s.active_decode_lanes,
                        s.queued_prefill_tokens,
                        policy,
                    )
                    && s.free_request_slots > 0
                    && s.free_kv_pages >= policy.min_dst_free_kv_pages_after
                {
                    let room = (target_bucket - s.active_decode_lanes).min(s.free_request_slots);
                    dst_cap = dst_cap.saturating_add(room);
                    any_dst_tx |= s.available_tx_rows > 0;
                    dst_mask |= rank_bit(s.rank);
                }
            }
            if srcs_have_eligible && excess > 0 && dst_cap >= excess && any_src_tx && any_dst_tx {
                out.triggered = true;
                out.source_rank_mask |= src_mask;
                out.dst_rank_mask |= dst_mask;
            }
        }
    }

    // Priority 2: PrefillEvacuation necessary conditions.
    let mut blocked_prefill_src: Option<usize> = None;
    if policy.prefill_evacuation_enabled {
        let has_clean = ordered
            .iter()
            .any(|s| s.queued_prefill_tokens < policy.prefill_evacuation_min_tokens);
        if has_clean {
            if let Some(prefill_src) = ordered
                .iter()
                .filter(|s| {
                    s.queued_prefill_tokens >= policy.prefill_evacuation_min_tokens
                        && s.active_decode_lanes > 0
                        && s.active_decode_lanes <= policy.max_lanes_per_step
                        && s.available_tx_rows >= s.active_decode_lanes
                        && s.eligible_decode_lanes >= s.active_decode_lanes
                })
                .max_by(|a, b| {
                    a.queued_prefill_tokens
                        .cmp(&b.queued_prefill_tokens)
                        .then_with(|| b.rank.cmp(&a.rank))
                })
            {
                let mut clean_absorb = 0usize;
                let mut pe_dst_mask = 0u64;
                let max_util_bps = u128::from(policy.prefill_evacuation_max_dst_util_bps);
                for s in ordered {
                    if s.rank == prefill_src.rank
                        || s.queued_prefill_tokens >= policy.prefill_evacuation_min_tokens
                        || s.free_request_slots <= 1
                        || s.available_tx_rows == 0
                        || s.free_kv_pages < policy.min_dst_free_kv_pages_after
                    {
                        continue;
                    }
                    let dst_cap = s
                        .request_slot_capacity
                        .max(s.active_decode_lanes.saturating_add(s.free_request_slots));
                    let max_take = (s.free_request_slots - 1).min(s.available_tx_rows);
                    let mut absorbable = 0usize;
                    for k in 1..=max_take {
                        if bucket_for_lanes(s.active_decode_lanes + k, wide_buckets) > bucket_before
                        {
                            break;
                        }
                        let free_after = s.free_request_slots - k;
                        let used_after = dst_cap.saturating_sub(free_after);
                        if (used_after as u128).saturating_mul(10_000)
                            > (dst_cap as u128).saturating_mul(max_util_bps)
                        {
                            break;
                        }
                        absorbable = k;
                    }
                    if absorbable > 0 {
                        clean_absorb = clean_absorb.saturating_add(absorbable);
                        pe_dst_mask |= rank_bit(s.rank);
                    }
                }
                if clean_absorb >= prefill_src.active_decode_lanes {
                    out.triggered = true;
                    out.source_rank_mask |= rank_bit(prefill_src.rank);
                    out.dst_rank_mask |= pe_dst_mask;
                } else {
                    // Retain the blocked heaviest prefill rank if another
                    // trigger activates Phase 1 so `plan_prefill_evacuation`
                    // still selects `prefill_src` (and declines cleanly) rather
                    // than masking it and falling through to a lighter prefill
                    // rank that happens to be in `source_rank_mask`.
                    blocked_prefill_src = Some(prefill_src.rank);
                }
            }
        }
    }

    // Priority 3: KvPressure necessary conditions.
    let mut blocked_pressured_src: Option<usize> = None;
    if let Some(pressured) = ordered
        .iter()
        .filter(|s| {
            s.free_kv_bps() < policy.kv_pressure_low_bps
                && s.active_decode_lanes > 0
                && s.available_tx_rows > 0
                && s.eligible_decode_lanes > 0
        })
        .min_by(|a, b| {
            a.free_kv_bps()
                .cmp(&b.free_kv_bps())
                .then_with(|| a.rank.cmp(&b.rank))
        })
    {
        let mut kv_dst_mask = 0u64;
        for s in ordered {
            if s.rank == pressured.rank
                || s.free_kv_bps() < policy.kv_pressure_donor_bps
                || s.free_request_slots == 0
                || s.available_tx_rows == 0
                || s.free_kv_pages < policy.min_dst_free_kv_pages_after
            {
                continue;
            }
            if bucket_for_lanes(s.active_decode_lanes + 1, wide_buckets) <= bucket_before {
                kv_dst_mask |= rank_bit(s.rank);
            }
        }
        if kv_dst_mask != 0 {
            out.triggered = true;
            out.source_rank_mask |= rank_bit(pressured.rank);
            out.dst_rank_mask |= kv_dst_mask;
        } else {
            // Symmetric non-masking guard for custom policies where
            // `kv_pressure_donor_bps <= kv_pressure_low_bps`.
            blocked_pressured_src = Some(pressured.rank);
        }
    }

    if out.triggered {
        if let Some(rank) = blocked_prefill_src {
            out.source_rank_mask |= rank_bit(rank);
        }
        if let Some(rank) = blocked_pressured_src {
            out.source_rank_mask |= rank_bit(rank);
        }
    }

    out
}

/// Deterministically plan zero or more live P2P lane migrations across `W` Wide
/// ranks at `current_step`.
///
/// Every rank passes identical sorted `snapshots` (one per rank `0..W`),
/// `wide_buckets` (sorted ascending captured wide batch widths), `current_step`,
/// `last_rebalance_step`, and `policy`, yielding the exact same plan on all `W`
/// ranks with zero leader-election divergence.
#[must_use]
pub(crate) fn plan_wide_rebalance(
    snapshots: &[WideRankLoadSnapshot],
    wide_buckets: &[usize],
    current_step: u64,
    last_rebalance_step: Option<u64>,
    policy: &WideRebalancePolicy,
) -> Option<WideRebalancePlan> {
    if !policy.enabled || snapshots.len() < 2 {
        return None;
    }
    if let Some(last) = last_rebalance_step {
        if current_step.saturating_sub(last) < policy.cooldown_rounds {
            return None;
        }
    }

    let w = snapshots.len();
    let mut ordered: Vec<&WideRankLoadSnapshot> = snapshots.iter().collect();
    ordered.sort_by_key(|s| s.rank);
    if ordered.iter().enumerate().any(|(idx, s)| s.rank != idx) {
        return None;
    }

    let total_lanes: usize = ordered.iter().map(|s| s.active_decode_lanes).sum();
    if total_lanes == 0 {
        return None;
    }

    // Priority 1: BucketDrop (eliminates lockstep wide batch padding).
    if let Some(plan) = plan_bucket_drop(&ordered, wide_buckets, current_step, policy) {
        return Some(plan);
    }

    // Priority 2: PrefillEvacuation (elastic single-node 1P+3D / 2P+2D).
    if let Some(plan) = plan_prefill_evacuation(&ordered, wide_buckets, current_step, policy, w) {
        return Some(plan);
    }

    // Priority 3: KvPressure relief (prevents KV pool exhaustion without raising bucket).
    plan_kv_pressure(&ordered, wide_buckets, current_step, policy, w)
}

fn plan_bucket_drop(
    ordered: &[&WideRankLoadSnapshot],
    wide_buckets: &[usize],
    current_step: u64,
    policy: &WideRebalancePolicy,
) -> Option<WideRebalancePlan> {
    if policy.max_lanes_per_step == 0 {
        return None;
    }
    let w = ordered.len();
    let max_before = ordered
        .iter()
        .map(|s| s.active_decode_lanes)
        .max()
        .unwrap_or(0);
    let bucket_before = bucket_for_lanes(max_before, wide_buckets);
    let total_lanes: usize = ordered.iter().map(|s| s.active_decode_lanes).sum();
    let min_possible_max = total_lanes.div_ceil(w);
    let ideal_bucket = bucket_for_lanes(min_possible_max, wide_buckets);
    if ideal_bucket >= bucket_before {
        return None;
    }

    // Try strictly smaller buckets from smallest (`>= min_bucket_drop_target`
    // and `>= min_possible_max`) up to `< bucket_before`. Pick the smallest
    // bucket achievable in a single step (`BucketDrop`); if every target
    // exceeds `(max_lanes_per_step, max_bytes_per_step)`, fall back to bounded
    // progressive progress (`BucketDropProgress`) targeting the largest
    // reachable `< bucket_before` cliff so the fleet reaches its next speedup
    // bucket in the fewest steps instead of stalling.
    let candidate_targets: Vec<usize> = wide_buckets
        .iter()
        .copied()
        .filter(|&b| {
            b >= min_possible_max && b >= policy.min_bucket_drop_target && b < bucket_before
        })
        .collect();

    let mut best_progress: Option<WideRebalancePlan> = None;

    for target_bucket in candidate_targets {
        let mut initial_excess = 0usize;
        let mut initial_dst_cap = 0usize;
        let mut cand_dsts: Vec<usize> = Vec::new();
        for (idx, s) in ordered.iter().enumerate() {
            if s.active_decode_lanes > target_bucket {
                initial_excess =
                    initial_excess.saturating_add(s.active_decode_lanes - target_bucket);
            } else if s.active_decode_lanes < target_bucket
                && !is_evacuated_prefill_rank(
                    s.active_decode_lanes,
                    s.queued_prefill_tokens,
                    policy,
                )
                && s.free_request_slots > 0
                && s.free_kv_pages >= policy.min_dst_free_kv_pages_after
            {
                let room = (target_bucket - s.active_decode_lanes).min(s.free_request_slots);
                initial_dst_cap = initial_dst_cap.saturating_add(room);
                cand_dsts.push(idx);
            }
        }
        if initial_excess == 0 || initial_dst_cap < initial_excess {
            continue;
        }
        // Structural feasibility pre-check: every overloaded rank must hold at
        // least `over = active - target_bucket` eligible candidates that can
        // individually fit (KV headroom + `<= single_lane_byte_cap`) onto at
        // least one non-evacuated destination rank. Prevents `BucketDropProgress`
        // from spending P2P bytes on a drop that a blocked sibling or truly
        // oversized / short-tail lane makes impossible to complete.
        let all_srcs_feasible = ordered.iter().all(|s| {
            if s.active_decode_lanes <= target_bucket {
                return true;
            }
            let over = s.active_decode_lanes - target_bucket;
            if s.candidates.len() < over {
                return false;
            }
            let mut fitting = 0usize;
            for cand in &s.candidates {
                if !candidate_eligible(cand, current_step, policy) {
                    continue;
                }
                let single_cap = policy.single_lane_byte_cap(cand.remaining_budget, false);
                let fits_some_dst = cand_dsts.iter().any(|&dst_rank| {
                    ordered[dst_rank].free_kv_pages
                        >= cand
                            .total_pages
                            .saturating_add(policy.min_dst_free_kv_pages_after)
                        && estimate_migration_p2p_bytes(
                            cand,
                            &ordered[dst_rank].resident_digests,
                            &policy.geometry,
                        )
                        .0 <= single_cap
                });
                if fits_some_dst {
                    fitting += 1;
                    if fitting >= over {
                        return true;
                    }
                }
            }
            false
        });
        if !all_srcs_feasible {
            continue;
        }

        let mut counts: Vec<usize> = ordered.iter().map(|s| s.active_decode_lanes).collect();
        let mut free_slots: Vec<usize> = ordered.iter().map(|s| s.free_request_slots).collect();
        let mut free_kv: Vec<usize> = ordered.iter().map(|s| s.free_kv_pages).collect();
        let mut tx_rows: Vec<usize> = ordered.iter().map(|s| s.available_tx_rows).collect();
        let mut used_lanes: BTreeSet<u64> = BTreeSet::new();
        let mut moves: Vec<PlannedLaneMigration> = Vec::new();
        let mut total_bytes = 0usize;

        let mut feasible = true;
        let mut stopped_by_step_budget = false;
        while counts.iter().any(|&c| c > target_bucket) {
            if moves.len() >= policy.max_lanes_per_step {
                feasible = false;
                stopped_by_step_budget = true;
                break;
            }
            // Pick most-overloaded source rank with at least one remaining
            // transfer snapshot row (deterministic lowest rank tie-break).
            let Some(src_rank) = (0..w)
                .filter(|&r| counts[r] > target_bucket && tx_rows[r] > 0)
                .max_by(|&a, &b| counts[a].cmp(&counts[b]).then_with(|| b.cmp(&a)))
            else {
                feasible = false;
                stopped_by_step_budget = true;
                break;
            };

            // Choose cheapest `(candidate, dst_rank)` keeping `dst_rank` <= `target_bucket`,
            // preserving evacuated active-prefill ranks (`0` decode lanes + heavy prefill)
            // and preferring clean destinations ahead of heavy-prefill destinations.
            let mut best: Option<(bool, usize, usize, u64, PlannedLaneMigration)> = None;
            let mut any_blocked_only_by_step_budget = false;
            for cand in &ordered[src_rank].candidates {
                if used_lanes.contains(&cand.lane_id)
                    || !candidate_eligible(cand, current_step, policy)
                {
                    continue;
                }
                let single_cap = policy.single_lane_byte_cap(cand.remaining_budget, false);
                let step_cap = if moves.is_empty() {
                    single_cap
                } else {
                    policy.max_bytes_per_step
                };
                for dst_rank in 0..w {
                    if dst_rank == src_rank
                        || counts[dst_rank] >= target_bucket
                        || is_evacuated_prefill_rank(
                            ordered[dst_rank].active_decode_lanes,
                            ordered[dst_rank].queued_prefill_tokens,
                            policy,
                        )
                    {
                        continue;
                    }
                    if free_slots[dst_rank] == 0 {
                        continue;
                    }
                    if free_kv[dst_rank]
                        < cand
                            .total_pages
                            .saturating_add(policy.min_dst_free_kv_pages_after)
                    {
                        continue;
                    }
                    let (est_bytes, dedup_hits, remote_blocks) = estimate_migration_p2p_bytes(
                        cand,
                        &ordered[dst_rank].resident_digests,
                        &policy.geometry,
                    );
                    if tx_rows[dst_rank] == 0 {
                        if est_bytes <= single_cap {
                            any_blocked_only_by_step_budget = true;
                        }
                        continue;
                    }
                    if total_bytes.saturating_add(est_bytes) > step_cap {
                        if est_bytes <= single_cap {
                            any_blocked_only_by_step_budget = true;
                        }
                        continue;
                    }
                    let dst_heavy_prefill =
                        is_heavy_prefill_rank(ordered[dst_rank].queued_prefill_tokens, policy);
                    let key = (dst_heavy_prefill, est_bytes, counts[dst_rank], cand.lane_id);
                    let replace =
                        best.as_ref()
                            .is_none_or(|(b_heavy, b_bytes, b_dst_cnt, b_id, _)| {
                                key < (*b_heavy, *b_bytes, *b_dst_cnt, *b_id)
                            });
                    if replace {
                        best = Some((
                            dst_heavy_prefill,
                            est_bytes,
                            counts[dst_rank],
                            cand.lane_id,
                            PlannedLaneMigration {
                                lane_id: cand.lane_id,
                                src_rank,
                                src_slot: cand.src_slot,
                                dst_rank,
                                total_pages: cand.total_pages,
                                dedup_hit_blocks: dedup_hits,
                                remote_p2p_blocks: remote_blocks,
                                penalties_active: cand.penalties_active,
                                estimated_p2p_bytes: est_bytes,
                            },
                        ));
                    }
                }
            }

            let Some((_, _, _, _, mv)) = best else {
                feasible = false;
                stopped_by_step_budget = any_blocked_only_by_step_budget;
                break;
            };
            counts[mv.src_rank] -= 1;
            counts[mv.dst_rank] += 1;
            free_slots[mv.dst_rank] -= 1;
            free_kv[mv.dst_rank] = free_kv[mv.dst_rank].saturating_sub(mv.total_pages);
            tx_rows[mv.src_rank] = tx_rows[mv.src_rank].saturating_sub(1);
            tx_rows[mv.dst_rank] = tx_rows[mv.dst_rank].saturating_sub(1);
            total_bytes = total_bytes.saturating_add(mv.estimated_p2p_bytes);
            used_lanes.insert(mv.lane_id);
            moves.push(mv);
        }

        let max_after = counts.iter().copied().max().unwrap_or(0);
        let bucket_after = bucket_for_lanes(max_after, wide_buckets);
        if feasible && !moves.is_empty() && bucket_after < bucket_before {
            return Some(WideRebalancePlan {
                step: current_step,
                reason: WideRebalanceReason::BucketDrop {
                    bucket_before,
                    bucket_after,
                },
                moves,
                total_estimated_p2p_bytes: total_bytes,
                estimated_p2p_ms: estimate_p2p_ms_rounded(
                    total_bytes,
                    policy.geometry.peer_bandwidth_gb_s,
                ),
                post_rank_lanes: counts,
            });
        }
        if stopped_by_step_budget && !moves.is_empty() {
            let reason = if bucket_after < bucket_before {
                WideRebalanceReason::BucketDrop {
                    bucket_before,
                    bucket_after,
                }
            } else {
                WideRebalanceReason::BucketDropProgress {
                    bucket_before,
                    target_bucket,
                }
            };
            best_progress = Some(WideRebalancePlan {
                step: current_step,
                reason,
                moves,
                total_estimated_p2p_bytes: total_bytes,
                estimated_p2p_ms: estimate_p2p_ms_rounded(
                    total_bytes,
                    policy.geometry.peer_bandwidth_gb_s,
                ),
                post_rank_lanes: counts,
            });
        }
    }

    best_progress
}

fn plan_prefill_evacuation(
    ordered: &[&WideRankLoadSnapshot],
    wide_buckets: &[usize],
    current_step: u64,
    policy: &WideRebalancePolicy,
    w: usize,
) -> Option<WideRebalancePlan> {
    if !policy.prefill_evacuation_enabled {
        return None;
    }
    // Identify heaviest prefill rank that still carries active decode lanes AND
    // can be completely drained to `0` decode lanes in one bounded step,
    // provided at least one sibling rank has zero heavy prefill (so we form
    // genuine elastic `1P+3D` / `2P+2D` rather than partial slow-bleed or
    // evacuating when all ranks prefill).
    let has_clean_decode_rank = ordered
        .iter()
        .any(|s| s.queued_prefill_tokens < policy.prefill_evacuation_min_tokens);
    if !has_clean_decode_rank {
        return None;
    }

    let prefill_rank = ordered
        .iter()
        .filter(|s| {
            s.queued_prefill_tokens >= policy.prefill_evacuation_min_tokens
                && s.active_decode_lanes > 0
                && s.active_decode_lanes <= policy.max_lanes_per_step
                && s.available_tx_rows >= s.active_decode_lanes
                // A lane in cooldown or below `min_remaining_budget` cannot be
                // evacuated, so require `active_decode_lanes` *eligible*
                // candidates (not merely raw candidates). Selecting a blocked
                // heaviest prefill rank here would return `None` from the
                // all-or-nothing evacuation instead of falling through to a
                // lighter prefill rank or `KvPressure`, and would diverge from
                // Phase 0, which filters on `eligible_decode_lanes`.
                && s.candidates
                    .iter()
                    .filter(|cand| candidate_eligible(cand, current_step, policy))
                    .count()
                    >= s.active_decode_lanes
        })
        .max_by(|a, b| {
            a.queued_prefill_tokens
                .cmp(&b.queued_prefill_tokens)
                .then_with(|| b.rank.cmp(&a.rank))
        })?
        .rank;

    let max_before = ordered
        .iter()
        .map(|s| s.active_decode_lanes)
        .max()
        .unwrap_or(0);
    let bucket_before = bucket_for_lanes(max_before, wide_buckets);

    let mut counts: Vec<usize> = ordered.iter().map(|s| s.active_decode_lanes).collect();
    let mut free_slots: Vec<usize> = ordered.iter().map(|s| s.free_request_slots).collect();
    let mut free_kv: Vec<usize> = ordered.iter().map(|s| s.free_kv_pages).collect();
    let mut tx_rows: Vec<usize> = ordered.iter().map(|s| s.available_tx_rows).collect();
    let slot_caps: Vec<usize> = ordered
        .iter()
        .map(|s| {
            s.request_slot_capacity
                .max(s.active_decode_lanes.saturating_add(s.free_request_slots))
        })
        .collect();
    let mut used_lanes: BTreeSet<u64> = BTreeSet::new();
    let mut moves: Vec<PlannedLaneMigration> = Vec::new();
    let mut total_bytes = 0usize;
    let single_lane_evac = ordered[prefill_rank].active_decode_lanes == 1;
    let heavy_prefill =
        ordered[prefill_rank].queued_prefill_tokens >= DEFAULT_HEAVY_PREFILL_EVACUATION_MIN_TOKENS;
    let max_eligible_budget = ordered[prefill_rank]
        .candidates
        .iter()
        .filter(|cand| candidate_eligible(cand, current_step, policy))
        .map(|cand| cand.remaining_budget)
        .max()
        .unwrap_or(0);
    let allow_oversize_evac = (single_lane_evac || heavy_prefill)
        && policy.max_single_lane_bytes > policy.max_bytes_per_step
        && max_eligible_budget >= policy.single_lane_oversize_min_budget;

    while counts[prefill_rank] > 0
        && moves.len() < policy.max_lanes_per_step
        && tx_rows[prefill_rank] > 0
    {
        let mut best: Option<(usize, usize, u64, PlannedLaneMigration)> = None;
        for cand in &ordered[prefill_rank].candidates {
            if used_lanes.contains(&cand.lane_id) || !candidate_eligible(cand, current_step, policy)
            {
                continue;
            }
            for dst_rank in 0..w {
                if dst_rank == prefill_rank {
                    continue;
                }
                if ordered[dst_rank].queued_prefill_tokens >= policy.prefill_evacuation_min_tokens {
                    continue;
                }
                if free_slots[dst_rank] <= 1 || tx_rows[dst_rank] == 0 {
                    continue;
                }
                // Preserve sibling request-slot headroom so elastic 1P+3D never
                // pins sibling ranks at `max_batch` and surrenders 1/W of fleet
                // concurrency under saturation.
                let free_after = free_slots[dst_rank] - 1;
                let dst_cap = slot_caps[dst_rank];
                let used_after = dst_cap.saturating_sub(free_after);
                if (used_after as u128).saturating_mul(10_000)
                    > (dst_cap as u128)
                        .saturating_mul(u128::from(policy.prefill_evacuation_max_dst_util_bps))
                {
                    continue;
                }
                // Do not push the clean decode ranks into a strictly wider bucket
                // than the current fleet bucket.
                if bucket_for_lanes(counts[dst_rank] + 1, wide_buckets) > bucket_before {
                    continue;
                }
                if free_kv[dst_rank]
                    < cand
                        .total_pages
                        .saturating_add(policy.min_dst_free_kv_pages_after)
                {
                    continue;
                }
                let (est_bytes, dedup_hits, remote_blocks) = estimate_migration_p2p_bytes(
                    cand,
                    &ordered[dst_rank].resident_digests,
                    &policy.geometry,
                );
                let lane_byte_cap = if allow_oversize_evac
                    && (est_bytes <= policy.max_bytes_per_step
                        || cand.remaining_budget >= policy.single_lane_oversize_min_budget)
                {
                    policy.max_single_lane_bytes
                } else {
                    policy.max_bytes_per_step
                };
                if total_bytes.saturating_add(est_bytes) > lane_byte_cap {
                    continue;
                }
                let key = (est_bytes, counts[dst_rank], cand.lane_id);
                let replace = best
                    .as_ref()
                    .is_none_or(|(b_bytes, b_cnt, b_id, _)| key < (*b_bytes, *b_cnt, *b_id));
                if replace {
                    best = Some((
                        est_bytes,
                        counts[dst_rank],
                        cand.lane_id,
                        PlannedLaneMigration {
                            lane_id: cand.lane_id,
                            src_rank: prefill_rank,
                            src_slot: cand.src_slot,
                            dst_rank,
                            total_pages: cand.total_pages,
                            dedup_hit_blocks: dedup_hits,
                            remote_p2p_blocks: remote_blocks,
                            penalties_active: cand.penalties_active,
                            estimated_p2p_bytes: est_bytes,
                        },
                    ));
                }
            }
        }
        let Some((_, _, _, mv)) = best else {
            break;
        };
        counts[mv.src_rank] -= 1;
        counts[mv.dst_rank] += 1;
        free_slots[mv.dst_rank] -= 1;
        free_kv[mv.dst_rank] = free_kv[mv.dst_rank].saturating_sub(mv.total_pages);
        tx_rows[mv.src_rank] = tx_rows[mv.src_rank].saturating_sub(1);
        tx_rows[mv.dst_rank] = tx_rows[mv.dst_rank].saturating_sub(1);
        total_bytes = total_bytes.saturating_add(mv.estimated_p2p_bytes);
        used_lanes.insert(mv.lane_id);
        moves.push(mv);
    }

    // All-or-nothing: only commit `PrefillEvacuation` when `prefill_rank`
    // actually reaches `0` active decode lanes (true `1P+3D` isolation).
    if moves.is_empty() || counts[prefill_rank] != 0 {
        return None;
    }

    Some(WideRebalancePlan {
        step: current_step,
        reason: WideRebalanceReason::PrefillEvacuation { prefill_rank },
        moves,
        total_estimated_p2p_bytes: total_bytes,
        estimated_p2p_ms: estimate_p2p_ms_rounded(total_bytes, policy.geometry.peer_bandwidth_gb_s),
        post_rank_lanes: counts,
    })
}

fn plan_kv_pressure(
    ordered: &[&WideRankLoadSnapshot],
    wide_buckets: &[usize],
    current_step: u64,
    policy: &WideRebalancePolicy,
    w: usize,
) -> Option<WideRebalancePlan> {
    let pressured_rank = ordered
        .iter()
        .filter(|s| {
            s.free_kv_bps() < policy.kv_pressure_low_bps
                && s.active_decode_lanes > 0
                && s.available_tx_rows > 0
                // Match Phase 0's `eligible_decode_lanes > 0`: a rank whose
                // lanes are all in cooldown or below the remaining-budget floor
                // has nothing migratable, so skip it rather than selecting it
                // and returning `None` instead of relieving the next pressured
                // rank with an eligible lane.
                && s.candidates
                    .iter()
                    .any(|cand| candidate_eligible(cand, current_step, policy))
        })
        .min_by(|a, b| {
            a.free_kv_bps()
                .cmp(&b.free_kv_bps())
                .then_with(|| a.rank.cmp(&b.rank))
        })?
        .rank;

    let max_before = ordered
        .iter()
        .map(|s| s.active_decode_lanes)
        .max()
        .unwrap_or(0);
    let bucket_before = bucket_for_lanes(max_before, wide_buckets);

    let mut counts: Vec<usize> = ordered.iter().map(|s| s.active_decode_lanes).collect();
    let mut best: Option<(bool, usize, usize, u64, PlannedLaneMigration)> = None;

    for cand in &ordered[pressured_rank].candidates {
        if !candidate_eligible(cand, current_step, policy) {
            continue;
        }
        let single_cap = policy.single_lane_byte_cap(cand.remaining_budget, true);
        for dst_rank in 0..w {
            if dst_rank == pressured_rank {
                continue;
            }
            if ordered[dst_rank].free_kv_bps() < policy.kv_pressure_donor_bps {
                continue;
            }
            if ordered[dst_rank].free_request_slots == 0 || ordered[dst_rank].available_tx_rows == 0
            {
                continue;
            }
            if bucket_for_lanes(counts[dst_rank] + 1, wide_buckets) > bucket_before {
                continue;
            }
            if ordered[dst_rank].free_kv_pages
                < cand
                    .total_pages
                    .saturating_add(policy.min_dst_free_kv_pages_after)
            {
                continue;
            }
            let (est_bytes, dedup_hits, remote_blocks) = estimate_migration_p2p_bytes(
                cand,
                &ordered[dst_rank].resident_digests,
                &policy.geometry,
            );
            if est_bytes > single_cap {
                continue;
            }
            // Prefer clean (non-heavy-prefill) donors ahead of heavy-prefill
            // ranks, then prefer moving the lane that frees the most KV pages
            // within budget, tie-breaking on lowest net P2P bytes then lane_id.
            let dst_heavy_prefill =
                is_heavy_prefill_rank(ordered[dst_rank].queued_prefill_tokens, policy);
            let pages_neg = usize::MAX - cand.total_pages;
            let key = (dst_heavy_prefill, pages_neg, est_bytes, cand.lane_id);
            let replace = best
                .as_ref()
                .is_none_or(|(b_heavy, b_pn, b_bytes, b_id, _)| {
                    key < (*b_heavy, *b_pn, *b_bytes, *b_id)
                });
            if replace {
                best = Some((
                    dst_heavy_prefill,
                    pages_neg,
                    est_bytes,
                    cand.lane_id,
                    PlannedLaneMigration {
                        lane_id: cand.lane_id,
                        src_rank: pressured_rank,
                        src_slot: cand.src_slot,
                        dst_rank,
                        total_pages: cand.total_pages,
                        dedup_hit_blocks: dedup_hits,
                        remote_p2p_blocks: remote_blocks,
                        penalties_active: cand.penalties_active,
                        estimated_p2p_bytes: est_bytes,
                    },
                ));
            }
        }
    }

    let (_, _, _, _, mv) = best?;
    counts[mv.src_rank] -= 1;
    counts[mv.dst_rank] += 1;
    let total_bytes = mv.estimated_p2p_bytes;
    Some(WideRebalancePlan {
        step: current_step,
        reason: WideRebalanceReason::KvPressure { pressured_rank },
        moves: vec![mv],
        total_estimated_p2p_bytes: total_bytes,
        estimated_p2p_ms: estimate_p2p_ms_rounded(total_bytes, policy.geometry.peer_bandwidth_gb_s),
        post_rank_lanes: counts,
    })
}

/// Concrete device-address specification for one incoming lane migration on
/// `dst_rank` after `src_rank` has sealed `src_tx_snap_row` via `snapshot*` and
/// `dst_rank` has allocated `dst_lease_pages`, `dst_slot`, and `dst_tx_snap_row`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedMigrationTransfer {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) src_slot: usize,
    pub(crate) dst_rank: usize,
    pub(crate) dst_slot: usize,
    /// Snapshot-ring transfer row sealed on `src_rank` via `snapshot*`.
    pub(crate) src_tx_snap_row: usize,
    /// Temporary snapshot-ring transfer row reserved on `dst_rank` for `restore*`.
    pub(crate) dst_tx_snap_row: usize,
    pub(crate) penalties_active: bool,
    pub(crate) page_plan: DigestDedupPlan,
}

/// Verified byte and op accounting from [`execute_wide_rebalance_p2p`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WideRebalanceTransferReport {
    pub(crate) lanes_transferred: usize,
    pub(crate) p2p_bytes: usize,
    pub(crate) local_d2d_bytes: usize,
    pub(crate) dedup_saved_p2p_bytes: usize,
    pub(crate) histogram_elided_bytes: usize,
    pub(crate) p2p_ops: usize,
    pub(crate) local_d2d_ops: usize,
}

/// Execute all incoming [`ResolvedMigrationTransfer`]s destined for `local_rank`
/// on `stream`, synchronizing `stream` before returning.
///
/// Copies:
/// 1. `BlockDigest`-deduped whole KV pages via coalesced local GDDR7 D2D
///    (`0 B` PCIe P2P) + missing whole KV pages via coalesced PCIe P2P.
///    (Any partial tail page is packed inside the sealed `src_tx_snap_row`
///    and unpacked by `dst_rank`'s `restore*`.)
/// 2. Sealed continuation row (`src_tx_snap_row -> dst_tx_snap_row`, `3.04 MiB`).
/// 3. Optional `histogram_pool` row (`517 KiB`) ONLY when `penalties_active` is
///    true; neutral-penalty lanes skip the P2P copy entirely.
pub(crate) fn execute_wide_rebalance_p2p<B: PeerCopyBackend>(
    local_rank: usize,
    transfers: &[ResolvedMigrationTransfer],
    memory: &PeerMemoryTable,
    stream: u64,
    backend: &B,
) -> Result<WideRebalanceTransferReport> {
    let mut report = WideRebalanceTransferReport::default();

    for tx in transfers {
        ensure!(
            tx.dst_rank == local_rank,
            "execute_wide_rebalance_p2p(rank={local_rank}) received transfer for dst_rank={}",
            tx.dst_rank
        );
        ensure!(
            tx.src_rank != local_rank,
            "execute_wide_rebalance_p2p(rank={local_rank}) received self-migration for lane {}",
            tx.lane_id
        );

        let kv_stats = execute_digest_deduped_lane_pages(&tx.page_plan, memory, stream, backend)?;
        report.p2p_bytes = report.p2p_bytes.saturating_add(kv_stats.p2p_bytes);
        report.local_d2d_bytes = report
            .local_d2d_bytes
            .saturating_add(kv_stats.local_d2d_bytes);
        report.dedup_saved_p2p_bytes = report
            .dedup_saved_p2p_bytes
            .saturating_add(kv_stats.dedup_saved_p2p_bytes);
        report.p2p_ops = report.p2p_ops.saturating_add(kv_stats.p2p_ops);
        report.local_d2d_ops = report.local_d2d_ops.saturating_add(kv_stats.local_d2d_ops);

        // Sealed continuation state row (`snapshot*` output -> `restore*` input).
        let (src_state_va, src_state_ctx, state_bytes) =
            memory.state_row_va(tx.src_rank, tx.src_tx_snap_row)?;
        let (dst_state_va, dst_state_ctx, _) =
            memory.state_row_va(tx.dst_rank, tx.dst_tx_snap_row)?;
        backend.copy_peer_async(
            tx.dst_rank,
            stream,
            dst_state_va,
            dst_state_ctx,
            src_state_va,
            src_state_ctx,
            state_bytes,
        )?;
        report.p2p_bytes = report.p2p_bytes.saturating_add(state_bytes);
        report.p2p_ops += 1;

        // Conditional penalty histogram row (neutral penalties elide 517 KiB P2P).
        if let Some((src_hist_va, src_hist_ctx, hist_bytes)) =
            memory.histogram_row_va(tx.src_rank, tx.src_slot)?
        {
            if tx.penalties_active {
                let (dst_hist_va, dst_hist_ctx, _) = memory
                    .histogram_row_va(tx.dst_rank, tx.dst_slot)?
                    .expect("same PeerMemoryTable validates matching histogram_pool");
                backend.copy_peer_async(
                    tx.dst_rank,
                    stream,
                    dst_hist_va,
                    dst_hist_ctx,
                    src_hist_va,
                    src_hist_ctx,
                    hist_bytes,
                )?;
                report.p2p_bytes = report.p2p_bytes.saturating_add(hist_bytes);
                report.p2p_ops += 1;
            } else {
                report.histogram_elided_bytes =
                    report.histogram_elided_bytes.saturating_add(hist_bytes);
            }
        }

        report.lanes_transferred += 1;
    }

    if report.p2p_ops > 0 || report.local_d2d_ops > 0 {
        backend.stream_sync(local_rank, stream)?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::session::KvPlane;

    fn test_digest(seed: u64) -> BlockDigest {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&seed.to_le_bytes());
        out[8..].copy_from_slice(&(seed ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
        out
    }

    fn make_candidate(
        lane_id: u64,
        src_slot: usize,
        whole_blocks: usize,
        shared_prefix_blocks: usize,
        remaining_budget: u32,
        penalties_active: bool,
    ) -> MigrationCandidate {
        let mut digests = Vec::with_capacity(whole_blocks);
        for b in 0..whole_blocks {
            if b < shared_prefix_blocks {
                digests.push(test_digest(10_000 + b as u64));
            } else {
                digests.push(test_digest(lane_id * 1_000 + b as u64));
            }
        }
        MigrationCandidate {
            lane_id,
            src_slot,
            consumed_tokens: whole_blocks * DEFAULT_PAGE_TOKENS + 37,
            remaining_budget,
            penalties_active,
            last_migrated_step: None,
            whole_block_digests: digests,
            total_pages: whole_blocks + 1,
        }
    }

    fn make_rank(
        rank: usize,
        active: usize,
        free_kv: usize,
        total_kv: usize,
        queued_prefill: usize,
        shared_prefix_blocks: usize,
        candidates: Vec<MigrationCandidate>,
    ) -> WideRankLoadSnapshot {
        let resident_digests = (0..shared_prefix_blocks)
            .map(|b| test_digest(10_000 + b as u64))
            .collect();
        WideRankLoadSnapshot {
            rank,
            active_decode_lanes: active,
            queued_prefill_tokens: queued_prefill,
            free_kv_pages: free_kv,
            total_kv_pages: total_kv,
            free_request_slots: 64usize.saturating_sub(active),
            request_slot_capacity: 64,
            available_tx_rows: usize::MAX,
            resident_digests: Arc::new(resident_digests),
            candidates,
        }
    }

    fn dsv41_synthetic_memory(world: usize, pages: u64, slots: usize) -> PeerMemoryTable {
        let page_bytes = 512u64; // compact per-plane width for fast byte-exact MockVram tests
        let state_stride = 4096u64;
        let hist_stride = 1024u64;
        let ranks = (0..world)
            .map(|r| {
                let base = ((r + 1) as u64) << 40;
                let kv_planes = (0..8u64)
                    .map(|p| KvPlane {
                        va: base + (p + 1) * 0x0100_0000,
                        page_bytes,
                        pages,
                        ..Default::default()
                    })
                    .collect();
                PeerRankMemory {
                    rank: r,
                    context: (r + 1) as u64,
                    kv_planes,
                    state_pool: PeerRowPool {
                        base_va: base + 0x2000_0000,
                        row_stride: state_stride,
                        rows: slots + 16,
                    },
                    state_block_rows: 1,
                    histogram_pool: Some(PeerRowPool {
                        base_va: base + 0x3000_0000,
                        row_stride: hist_stride,
                        rows: slots,
                    }),
                }
            })
            .collect();
        PeerMemoryTable::new(ranks).expect("synthetic 4-rank PeerMemoryTable")
    }

    #[test]
    fn bucket_drop_migrates_cheapest_deduped_lanes_and_drops_b64_to_b32() {
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128];
        let policy = WideRebalancePolicy::default();
        // Rank 0 has 34 lanes (forcing B=64 across all 4 GPUs!), Ranks 1-3 have 20, 22, 24.
        // Moving 2 cheapest lanes off Rank 0 drops fleet max from 34 (B=64) to 32 (B=32)!
        let r0_cands = vec![
            // Heavy 200-block lane (no shared prefix) — should NOT be picked.
            make_candidate(101, 0, 200, 0, 128, true),
            // Short 32-block lane with 24 shared prefix blocks — super cheap net P2P!
            make_candidate(102, 1, 32, 24, 64, false),
            // Short 16-block lane with 16 shared prefix blocks — 0 KV P2P bytes!
            make_candidate(103, 2, 16, 16, 64, false),
            // Almost finished lane (remaining_budget=3 < 8) — ineligible!
            make_candidate(104, 3, 4, 4, 3, false),
        ];
        let snaps = vec![
            make_rank(0, 34, 4000, 8000, 0, 24, r0_cands),
            make_rank(1, 20, 5000, 8000, 0, 24, vec![]),
            make_rank(2, 22, 5000, 8000, 0, 24, vec![]),
            make_rank(3, 24, 5000, 8000, 0, 24, vec![]),
        ];

        let plan = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("must emit BucketDrop plan");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 64,
                bucket_after: 32
            }
        );
        assert_eq!(plan.moves.len(), 2);
        // Cheapest first: lane 103 (0 remote KV blocks -> 3.04 MiB state only), then lane 102 (8 remote KV blocks).
        assert_eq!(plan.moves[0].lane_id, 103);
        assert_eq!(plan.moves[0].dedup_hit_blocks, 16);
        assert_eq!(plan.moves[0].remote_p2p_blocks, 0);
        assert_eq!(plan.moves[0].estimated_p2p_bytes, DEFAULT_STATE_ROW_BYTES);
        assert_eq!(plan.moves[0].dst_rank, 1);

        assert_eq!(plan.moves[1].lane_id, 102);
        assert_eq!(plan.moves[1].dedup_hit_blocks, 24);
        assert_eq!(plan.moves[1].remote_p2p_blocks, 8);
        assert_eq!(
            plan.moves[1].estimated_p2p_bytes,
            8 * DEFAULT_PAGE_BYTES + DEFAULT_STATE_ROW_BYTES
        );
        assert_eq!(plan.post_rank_lanes, vec![32, 22, 22, 24]);
        assert!(plan.total_estimated_p2p_bytes < 8 * 1024 * 1024);
        assert!(plan.estimated_p2p_ms <= 1);
    }

    #[test]
    fn bucket_drop_progresses_under_byte_cap_and_aborts_if_structurally_infeasible() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy {
            max_bytes_per_step: 4 * 1024 * 1024, // Fits 1 lane (~2.90 MiB), but Rank 0 needs 2 moves.
            ..Default::default()
        };
        let r0_cands = vec![
            make_candidate(201, 0, 16, 16, 64, false),
            make_candidate(202, 1, 16, 16, 64, false),
        ];
        let snaps = vec![
            make_rank(0, 34, 4000, 8000, 0, 16, r0_cands),
            make_rank(1, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        let prog = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("step-budget-capped 64->32 drop must emit bounded BucketDropProgress");
        assert_eq!(
            prog.reason,
            WideRebalanceReason::BucketDropProgress {
                bucket_before: 64,
                target_bucket: 32
            }
        );
        assert_eq!(prog.moves.len(), 1);
        assert_eq!(prog.post_rank_lanes, vec![33, 21, 20, 20]);
        assert!(prog.total_estimated_p2p_bytes <= policy.max_bytes_per_step);

        // Structural infeasibility (only 1 eligible candidate on Rank 0 when 2
        // excess lanes must move to reach B=32) must STILL abort cleanly with
        // zero wasted P2P bytes.
        let r0_one = vec![make_candidate(201, 0, 16, 16, 64, false)];
        let snaps_infeasible = vec![
            make_rank(0, 34, 4000, 8000, 0, 16, r0_one),
            make_rank(1, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&snaps_infeasible, &buckets, 100, None, &policy).is_none(),
            "must NOT spend P2P bytes when src runs out of eligible lanes before reaching B=32"
        );

        // Regression test (rev #10045 note 1 + Row 5 long-context single-lane cap):
        // - A 76k long-context lane (`600` unshared blocks ≈ `68 MiB`, `budget = 64 >= 32`)
        //   exceeds `max_bytes_per_step` (`48 MiB`) but fits `max_single_lane_bytes` (`192 MiB`),
        //   so `BucketDropProgress` moves the cheap sibling first (`34 -> 33`) and then moves
        //   the `68 MiB` lane solo (`33 -> 32`) on the next step to complete the `64 -> 32` drop.
        // - A truly oversized lane (`2,000` unshared blocks ≈ `228 MiB > 192 MiB`) OR an
        //   oversized short-tail lane (`600` blocks ≈ `68 MiB`, `budget = 16 < 32`) can NEVER
        //   fit even solo, so `BucketDropProgress` must NOT spend P2P bytes moving the cheap
        //   sibling toward an impossible `B=32` drop.
        let default_policy = WideRebalancePolicy::default();
        let r0_longctx = vec![
            make_candidate(211, 0, 16, 16, 64, false), // ~2.90 MiB
            make_candidate(212, 1, 600, 0, 64, false), // ~68 MiB (<= 192 MiB solo cap, budget >= 32)
        ];
        let snaps_longctx = vec![
            make_rank(0, 34, 4000, 8000, 0, 16, r0_longctx),
            make_rank(1, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        let step1 = plan_wide_rebalance(&snaps_longctx, &buckets, 100, None, &default_policy)
            .expect("long-context 68 MiB lane with budget>=32 must allow BucketDropProgress");
        assert_eq!(
            step1.reason,
            WideRebalanceReason::BucketDropProgress {
                bucket_before: 64,
                target_bucket: 32
            }
        );
        assert_eq!(step1.moves.len(), 1);
        assert_eq!(step1.moves[0].lane_id, 211);
        assert_eq!(step1.post_rank_lanes, vec![33, 21, 20, 20]);

        let snaps_longctx_step2 = vec![
            make_rank(
                0,
                33,
                4000,
                8000,
                0,
                16,
                vec![make_candidate(212, 1, 600, 0, 64, false)],
            ),
            make_rank(1, 21, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        let step2 = plan_wide_rebalance(
            &snaps_longctx_step2,
            &buckets,
            100 + default_policy.cooldown_rounds,
            Some(100),
            &default_policy,
        )
        .expect("solo 68 MiB long-context lane must complete BucketDrop 64->32");
        assert_eq!(
            step2.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 64,
                bucket_after: 32
            }
        );
        assert_eq!(step2.moves.len(), 1);
        assert_eq!(step2.moves[0].lane_id, 212);
        assert!(step2.total_estimated_p2p_bytes > default_policy.max_bytes_per_step);
        assert!(step2.total_estimated_p2p_bytes <= default_policy.max_single_lane_bytes);

        let r0_too_huge = vec![
            make_candidate(211, 0, 16, 16, 64, false),  // ~2.90 MiB
            make_candidate(212, 1, 2000, 0, 64, false), // ~228 MiB (> 192 MiB solo cap forever)
        ];
        let snaps_too_huge = vec![
            make_rank(0, 34, 4000, 8000, 0, 16, r0_too_huge),
            make_rank(1, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&snaps_too_huge, &buckets, 100, None, &default_policy).is_none(),
            "must NOT emit BucketDropProgress when a lane exceeds max_single_lane_bytes alone"
        );

        let r0_short_tail = vec![
            make_candidate(211, 0, 16, 16, 64, false), // ~2.90 MiB
            make_candidate(212, 1, 600, 0, 16, false), // ~68 MiB, budget 16 < 32 oversize floor
        ];
        let snaps_short_tail = vec![
            make_rank(0, 34, 4000, 8000, 0, 16, r0_short_tail),
            make_rank(1, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 20, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 16, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&snaps_short_tail, &buckets, 100, None, &default_policy).is_none(),
            "must NOT emit BucketDropProgress when an oversize lane has remaining_budget < 32"
        );

        // Regression test (rev #10045 note 2): when another overloaded rank
        // (`Rank 1 = 33 > 32`) has `0` eligible lanes, Phase 0 must not trigger
        // and `BucketDropProgress` must NOT spend P2P bytes draining `Rank 0`
        // (`35 -> 34 -> 33`) toward an unreachable B=32 drop.
        let r0_heavy: Vec<MigrationCandidate> = (0..3usize)
            .map(|i| make_candidate(220 + i as u64, i, 240, 0, 64, false)) // ~29 MiB each
            .collect();
        let snaps_peer_blocked = vec![
            make_rank(0, 35, 4000, 8000, 0, 0, r0_heavy),
            make_rank(1, 33, 4000, 8000, 0, 0, vec![]), // 0 eligible lanes (e.g. image/grammar)
            make_rank(2, 20, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 20, 5000, 8000, 0, 0, vec![]),
        ];
        let peer_summaries: Vec<WideRankLoadSummary> = snaps_peer_blocked
            .iter()
            .map(|s| s.summary(100, &default_policy))
            .collect();
        let peer_phase0 =
            wide_rebalance_phase0(&peer_summaries, &buckets, 100, None, &default_policy);
        assert!(
            !peer_phase0.triggered,
            "Phase 0 must skip when overloaded Rank 1 lacks eligible lanes (< over)"
        );
        assert!(
            plan_wide_rebalance(&snaps_peer_blocked, &buckets, 100, None, &default_policy)
                .is_none(),
            "must NOT emit BucketDropProgress when overloaded Rank 1 has 0 eligible lanes"
        );
    }

    #[test]
    fn prefill_evacuation_skips_heavy_rank_with_too_few_eligible_candidates() {
        let buckets = [1usize, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();

        // Rank 0 is the heaviest prefill rank and owns two candidates, but one
        // is below `min_remaining_budget` (so only one lane is actually
        // evacuable). Rank 1 is KV-pressured and has an eligible lane.
        // The planner must not pick Rank 0, fail the all-or-nothing
        // evacuation, and return `None`; it must skip Rank 0 and fall through
        // to KvPressure on Rank 1, exactly matching Phase-0 selective snapshots.
        let r0_cands = vec![
            make_candidate(701, 0, 8, 4, 100, false),
            make_candidate(702, 1, 8, 4, 4, false),
        ];
        let r1_cands = vec![make_candidate(710, 0, 8, 4, 64, false)];
        let snaps = vec![
            make_rank(0, 2, 4000, 8000, 16_384, 4, r0_cands),
            make_rank(1, 4, 100, 8000, 0, 4, r1_cands),
            make_rank(2, 4, 6000, 8000, 0, 4, vec![]),
            make_rank(3, 3, 6000, 8000, 0, 4, vec![]),
        ];

        let plan = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("ineligible heavy-prefill head must not suppress KvPressure relief");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::KvPressure { pressured_rank: 1 }
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].src_rank, 1);
        assert_eq!(plan.moves[0].dst_rank, 3);

        let summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let phase0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(phase0.triggered);
        assert!(phase0.is_source(1));
        assert_eq!(
            plan_wide_rebalance(
                &selective_snapshots_from_phase0(&snaps, phase0),
                &buckets,
                100,
                None,
                &policy,
            ),
            Some(plan),
            "Phase-1 selective plan must match the full planner"
        );
    }

    #[test]
    fn kv_pressure_skips_rank_whose_candidates_are_all_ineligible() {
        let buckets = [1usize, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();

        // Rank 0 has the lowest free-KV ratio, but both of its lanes are
        // ineligible (one in per-lane cooldown, one below budget). Rank 1 is
        // also pressured and has an eligible lane; the planner must skip Rank 0
        // and relieve Rank 1 instead of returning `None`.
        let mut cooling = make_candidate(801, 0, 8, 4, 64, false);
        cooling.last_migrated_step = Some(90);
        let r0_cands = vec![cooling, make_candidate(802, 1, 8, 4, 4, false)];
        let r1_cands = vec![make_candidate(810, 0, 8, 4, 64, false)];
        let snaps = vec![
            make_rank(0, 3, 100, 8000, 0, 4, r0_cands),
            make_rank(1, 3, 150, 8000, 0, 4, r1_cands),
            make_rank(2, 3, 6000, 8000, 0, 4, vec![]),
            make_rank(3, 3, 6000, 8000, 0, 4, vec![]),
        ];

        let plan = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("must relieve the next pressured rank with an eligible lane");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::KvPressure { pressured_rank: 1 }
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].lane_id, 810);
        assert_eq!(plan.moves[0].src_rank, 1);

        let summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let phase0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(phase0.triggered);
        assert!(phase0.is_source(1));
        assert_eq!(
            plan_wide_rebalance(
                &selective_snapshots_from_phase0(&snaps, phase0),
                &buckets,
                100,
                None,
                &policy,
            ),
            Some(plan),
            "Phase-1 selective plan must match the full planner"
        );
    }

    #[test]
    fn prefill_evacuation_forms_elastic_1p3d_without_raising_decode_bucket() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();
        // Rank 0 has 3 active decode lanes (all migratable, <= max_lanes_per_step)
        // plus a 16k-token prefill queued; sibling ranks 1-3 sit at 10 lanes
        // inside bucket=16 with ample free request slots (20 free -> 33% util).
        // One single evacuation empties Rank 0 to 0 decode lanes ([0, 11, 11, 11]),
        // forming genuine elastic 1P+3D without raising the lockstep decode bucket.
        let r0_cands = vec![
            make_candidate(301, 0, 24, 20, 100, false),
            make_candidate(302, 1, 24, 20, 100, false),
            make_candidate(303, 2, 24, 20, 100, false),
        ];
        let snaps = vec![
            make_rank(0, 3, 4000, 8000, 16_384, 20, r0_cands),
            make_rank(1, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(2, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 20, vec![]),
        ];
        let plan = plan_wide_rebalance(&snaps, &buckets, 50, None, &policy)
            .expect("must emit PrefillEvacuation for elastic 1P+3D");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::PrefillEvacuation { prefill_rank: 0 }
        );
        assert_eq!(plan.moves.len(), 3);
        assert_eq!(plan.post_rank_lanes, vec![0, 11, 11, 11]);
        assert!(plan.post_rank_lanes.iter().all(|&l| l <= 16));
    }

    #[test]
    fn prefill_evacuation_refuses_when_disabled_or_partial_or_siblings_saturated() {
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128, 256];

        // 1. Disabled when package lacks wide `coexec_prefill` support (e.g. 1711Z).
        let disabled_policy = WideRebalancePolicy {
            prefill_evacuation_enabled: false,
            ..WideRebalancePolicy::default()
        };
        let r0_small = vec![
            make_candidate(311, 0, 16, 16, 100, false),
            make_candidate(312, 1, 16, 16, 100, false),
        ];
        let clean_snaps = vec![
            make_rank(0, 2, 4000, 8000, 16_384, 20, r0_small),
            make_rank(1, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(2, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 20, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&clean_snaps, &buckets, 50, None, &disabled_policy).is_none(),
            "must NOT emit PrefillEvacuation when coexec_prefill is unavailable"
        );

        let policy = WideRebalancePolicy::default();

        // 2. Partial slow-bleed guard (`c134592` step 184): Rank 1 has 211 decode
        // lanes (exceeds max_lanes_per_step=12); moving 12 lanes leaves 199 decode
        // lanes behind and never achieves 1P+3D.
        let r1_many: Vec<MigrationCandidate> = (0..12)
            .map(|i| make_candidate(400 + i as u64, i, 16, 16, 100, false))
            .collect();
        let partial_snaps = vec![
            make_rank(0, 140, 5000, 8000, 0, 116, vec![]),
            make_rank(1, 211, 4000, 8000, 16_384, 45, r1_many),
            make_rank(2, 140, 5000, 8000, 0, 116, vec![]),
            make_rank(3, 140, 5000, 8000, 0, 116, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&partial_snaps, &buckets, 184, None, &policy).is_none(),
            "must NOT partial-drain a 211-lane rank that cannot reach 0 decode lanes"
        );

        // 3. Non-migratable decode lane guard: Rank 1 has 4 active decode lanes
        // but only 3 eligible candidates (e.g. 1 image/cooldown lane) -> would
        // leave 1 decode lane behind -> refused.
        let r1_three = vec![
            make_candidate(450, 0, 16, 16, 100, false),
            make_candidate(451, 1, 16, 16, 100, false),
            make_candidate(452, 2, 16, 16, 100, false),
        ];
        let incomplete_snaps = vec![
            make_rank(0, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(1, 4, 4000, 8000, 16_384, 26, r1_three),
            make_rank(2, 10, 5000, 8000, 0, 20, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 20, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&incomplete_snaps, &buckets, 200, None, &policy).is_none(),
            "must NOT evacuate when a non-migratable decode lane blocks reaching 0"
        );

        // 4. Sibling saturation guard (`c134592` step 1216): Rank 1 has only 4
        // decode lanes, but Ranks 0/2/3 sit at 250/256 (97.7% > 75% util cap).
        // Evacuating would pin siblings at max_batch and surrender 25% of fleet
        // decode capacity.
        let r1_four: Vec<MigrationCandidate> = (0..4)
            .map(|i| make_candidate(500 + i as u64, i, 16, 16, 100, false))
            .collect();
        let saturated_snaps = vec![
            make_rank(0, 250, 5000, 8000, 0, 6, vec![]),
            make_rank(1, 4, 5000, 8000, 16_384, 252, r1_four),
            make_rank(2, 250, 5000, 8000, 0, 6, vec![]),
            make_rank(3, 250, 5000, 8000, 0, 6, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&saturated_snaps, &buckets, 1216, None, &policy).is_none(),
            "must NOT drain a rank while siblings exceed the 75% request-slot util cap"
        );
    }

    #[test]
    fn kv_pressure_migrates_heaviest_fitting_lane_to_high_headroom_sibling() {
        let buckets = [1, 2, 4, 8, 16, 32];
        let policy = WideRebalancePolicy::default();
        // Balanced lane counts [10, 10, 10, 10] (B=16), zero prefill, but Rank 2 has <10% free KV!
        let r2_cands = vec![
            make_candidate(401, 0, 16, 12, 80, false),
            make_candidate(402, 1, 80, 64, 80, false), // Frees 81 pages for only 16 remote KV blocks!
        ];
        let snaps = vec![
            make_rank(0, 10, 6000, 8000, 0, 64, vec![]),
            make_rank(1, 10, 6000, 8000, 0, 64, vec![]),
            make_rank(2, 10, 700, 8000, 0, 64, r2_cands), // 8.75% free (< 15% low watermark)
            make_rank(3, 10, 6000, 8000, 0, 64, vec![]),
        ];
        let plan = plan_wide_rebalance(&snaps, &buckets, 80, None, &policy)
            .expect("must emit KvPressure plan");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::KvPressure { pressured_rank: 2 }
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].lane_id, 402);
        assert_eq!(plan.moves[0].src_rank, 2);
        assert_eq!(plan.moves[0].dst_rank, 0);
        assert_eq!(plan.post_rank_lanes, vec![11, 10, 9, 10]);
    }

    #[test]
    fn cooldowns_prevent_world_and_per_lane_ping_pong() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();
        let mut c1 = make_candidate(501, 0, 16, 16, 64, false);
        c1.last_migrated_step = Some(90);
        let snaps = vec![
            make_rank(0, 17, 4000, 8000, 0, 16, vec![c1]),
            make_rank(1, 8, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 8, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 8, 5000, 8000, 0, 16, vec![]),
        ];
        // World cooldown active (100 - 95 = 5 < 16).
        assert!(plan_wide_rebalance(&snaps, &buckets, 100, Some(95), &policy).is_none());
        // World cooldown satisfied (115 - 95 = 20 >= 16), but per-lane cooldown still active (115 - 90 = 25 < 32).
        assert!(plan_wide_rebalance(&snaps, &buckets, 115, Some(95), &policy).is_none());
        // Both cooldowns satisfied (125 - 90 = 35 >= 32).
        assert!(plan_wide_rebalance(&snaps, &buckets, 125, Some(95), &policy).is_some());
    }

    #[test]
    fn mock_vram_4rank_p2p_migration_is_bit_exact_with_digest_dedup_and_neutral_hist_elision() {
        let memory = dsv41_synthetic_memory(4, 128, 16);
        let backend = MockVramPeerBackend::from_memory(&memory);

        // Lane 77 on Rank 0 has 6 whole KV blocks (pages [10..=15]):
        // blocks 0..4 are a shared preamble ALREADY resident on Rank 2 at pages [40..=43];
        // blocks 4..6 are private suffix pages on Rank 0 at pages [14, 15].
        let digests: Vec<BlockDigest> = (0..6).map(|b| test_digest(700 + b)).collect();
        let src_pages = [10u32, 11, 12, 13, 14, 15];
        let dst_lease_pages = [80u32, 81, 82, 83, 84, 85];
        let mut dst_resident = BTreeMap::new();
        for (b, &digest) in digests.iter().enumerate().take(4) {
            dst_resident.insert(digest, 40 + b as u32);
        }

        // Seed unique deterministic byte patterns into Rank 0's KV planes (all 6 blocks),
        // Rank 2's resident preamble pages (blocks 0..4), Rank 0's sealed snapshot row 20,
        // and Rank 0's histogram slot 3.
        for plane in 0..memory.plane_count() {
            for (b, &src_page) in src_pages.iter().enumerate() {
                let pattern: Vec<u8> = (0..512)
                    .map(|i| ((b * 37 + plane * 13 + i) & 0xFF) as u8)
                    .collect();
                let (src_va, src_ctx, _) = memory.kv_run_va(0, plane, src_page, 1).unwrap();
                backend.write_bytes(src_ctx, src_va, &pattern);
                if b < 4 {
                    let (res_va, res_ctx, _) =
                        memory.kv_run_va(2, plane, 40 + b as u32, 1).unwrap();
                    backend.write_bytes(res_ctx, res_va, &pattern);
                }
            }
        }
        let state_pattern: Vec<u8> = (0..4096).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let (src_state_va, src_state_ctx, _) = memory.state_row_va(0, 20).unwrap();
        backend.write_bytes(src_state_ctx, src_state_va, &state_pattern);

        let hist_pattern: Vec<u8> = (0..1024).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
        let (src_hist_va, src_hist_ctx, _) = memory.histogram_row_va(0, 3).unwrap().unwrap();
        backend.write_bytes(src_hist_ctx, src_hist_va, &hist_pattern);

        // Execute neutral-penalty migration (penalties_active = false -> elides histogram P2P!).
        let page_plan = plan_digest_deduped_lane_pages(
            77,
            0,
            2,
            &src_pages,
            &digests,
            &dst_lease_pages,
            &dst_resident,
            DigestDedupMode::LocalD2dIntoLease,
        )
        .unwrap();
        assert_eq!(page_plan.dedup_hit_blocks, 4);
        assert_eq!(page_plan.remote_p2p_blocks, 2);

        let tx = ResolvedMigrationTransfer {
            lane_id: 77,
            src_rank: 0,
            src_slot: 3,
            dst_rank: 2,
            dst_slot: 5,
            src_tx_snap_row: 20,
            dst_tx_snap_row: 22,
            penalties_active: false,
            page_plan,
        };
        let report =
            execute_wide_rebalance_p2p(2, std::slice::from_ref(&tx), &memory, 1, &backend).unwrap();

        assert_eq!(report.lanes_transferred, 1);
        // 4 contiguous preamble pages coalesced into 8 local D2D ops (1 per plane).
        assert_eq!(report.local_d2d_ops, 8);
        assert_eq!(report.local_d2d_bytes, 4 * memory.total_page_bytes());
        assert_eq!(report.dedup_saved_p2p_bytes, 4 * memory.total_page_bytes());
        // 2 contiguous suffix pages coalesced into 8 P2P ops + 1 state row P2P op = 9 P2P ops!
        assert_eq!(report.p2p_ops, 9);
        assert_eq!(
            report.p2p_bytes,
            2 * memory.total_page_bytes() + memory.state_row_bytes()
        );
        // Neutral penalties skipped the 1024 B histogram P2P copy.
        assert_eq!(report.histogram_elided_bytes, 1024);

        // Bit-exact verification across ALL 8 planes x 6 pages + sealed state row on Rank 2!
        for plane in 0..memory.plane_count() {
            for b in 0..6usize {
                let (src_va, src_ctx, len) = memory.kv_run_va(0, plane, src_pages[b], 1).unwrap();
                let (dst_va, dst_ctx, _) =
                    memory.kv_run_va(2, plane, dst_lease_pages[b], 1).unwrap();
                let expected = backend.read_bytes(src_ctx, src_va, len);
                let got = backend.read_bytes(dst_ctx, dst_va, len);
                assert_eq!(got, expected, "KV mismatch at plane {plane}, block {b}");
            }
        }
        let (dst_state_va, dst_state_ctx, _) = memory.state_row_va(2, 22).unwrap();
        assert_eq!(
            backend.read_bytes(dst_state_ctx, dst_state_va, 4096),
            state_pattern
        );
        // Histogram slot 5 on Rank 2 was NOT written (remains zeroed) when penalties_active=false.
        let (dst_hist_va, dst_hist_ctx, _) = memory.histogram_row_va(2, 5).unwrap().unwrap();
        assert!(backend
            .read_bytes(dst_hist_ctx, dst_hist_va, 1024)
            .iter()
            .all(|&b| b == 0));

        // Now verify penalties_active = true DOES transfer histogram bit-exact!
        let mut tx_pen = tx;
        tx_pen.penalties_active = true;
        let report_pen = execute_wide_rebalance_p2p(2, &[tx_pen], &memory, 1, &backend).unwrap();
        assert_eq!(report_pen.histogram_elided_bytes, 0);
        assert_eq!(report_pen.p2p_ops, 10);
        assert_eq!(
            backend.read_bytes(dst_hist_ctx, dst_hist_va, 1024),
            hist_pattern
        );
    }

    #[test]
    fn zero_copy_bind_mode_reusable_for_wide_p2p_prefix_hydration() {
        let digests: Vec<BlockDigest> = (0..5).map(|b| test_digest(900 + b)).collect();
        let src_pages = [1u32, 2, 3, 4, 5];
        let dst_lease = [50u32, 51, 52, 53, 54];
        let mut dst_resident = BTreeMap::new();
        dst_resident.insert(digests[0], 200);
        dst_resident.insert(digests[1], 201);
        dst_resident.insert(digests[2], 202);

        let plan = plan_digest_deduped_lane_pages(
            99,
            1,
            3,
            &src_pages,
            &digests,
            &dst_lease,
            &dst_resident,
            DigestDedupMode::ZeroCopyBind,
        )
        .unwrap();
        assert_eq!(plan.dedup_hit_blocks, 3);
        assert_eq!(plan.remote_p2p_blocks, 2);
        assert!(plan.local_d2d_pairs.is_empty());
        assert_eq!(
            plan.zero_copy_binds,
            vec![
                (0, 200, digests[0]),
                (1, 201, digests[1]),
                (2, 202, digests[2])
            ]
        );
        assert_eq!(plan.remote_p2p_copies.len(), 2);
        assert_eq!(plan.remote_p2p_copies[0].block_index, 3);
        assert_eq!(plan.remote_p2p_copies[1].block_index, 4);
    }

    #[test]
    fn live_calibrated_bucket_drops_cover_256_to_128_and_16_to_8_above_b6_floor() {
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128, 256];
        let policy = WideRebalancePolicy::default();

        // 1. Live b595 snapshot `[131, 127, 136, 116]` (256 -> 128 requires 11 moves: 3 from r0 + 8 from r2).
        let r0_cands: Vec<MigrationCandidate> = (0..10usize)
            .map(|i| make_candidate(1000 + i as u64, i, 24, 24, 64, false))
            .collect();
        let r2_cands: Vec<MigrationCandidate> = (0..12usize)
            .map(|i| make_candidate(2000 + i as u64, i, 24, 24, 64, false))
            .collect();
        let mut snaps_256 = vec![
            make_rank(0, 131, 4000, 8000, 0, 24, r0_cands),
            make_rank(1, 127, 5000, 8000, 0, 24, vec![]),
            make_rank(2, 136, 4000, 8000, 0, 24, r2_cands),
            make_rank(3, 116, 5000, 8000, 0, 24, vec![]),
        ];
        for s in &mut snaps_256 {
            s.free_request_slots = 256usize.saturating_sub(s.active_decode_lanes);
        }
        let plan_256 = plan_wide_rebalance(&snaps_256, &buckets, 200, None, &policy)
            .expect("must cover live b595 [131,127,136,116] 256->128 11-move drop");
        assert_eq!(
            plan_256.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 256,
                bucket_after: 128
            }
        );
        assert_eq!(plan_256.moves.len(), 11);
        assert!(plan_256.post_rank_lanes.iter().all(|&l| l <= 128));
        assert!(plan_256.total_estimated_p2p_bytes <= policy.max_bytes_per_step);

        // 2. Live b595 / e8b17a30 Wide tail snapshot `[12, 5, 9, 6]` (tot=32):
        //    drops `16 -> 8` under `DEFAULT_MIN_BUCKET_DROP_TARGET = 6` (5 moves),
        //    while sub-`b6` drops (`[5, 2, 2, 2]`, `6 -> 4`) stay skipped.
        let r0_low: Vec<MigrationCandidate> = (0..5usize)
            .map(|i| make_candidate(3000 + i as u64, i, 16, 16, 64, false))
            .collect();
        let r2_low: Vec<MigrationCandidate> = (0..2usize)
            .map(|i| make_candidate(4000 + i as u64, i, 16, 16, 64, false))
            .collect();
        let snaps_16 = vec![
            make_rank(0, 12, 5000, 8000, 0, 16, r0_low),
            make_rank(1, 5, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 9, 5000, 8000, 0, 16, r2_low),
            make_rank(3, 6, 5000, 8000, 0, 16, vec![]),
        ];
        let plan_16 = plan_wide_rebalance(&snaps_16, &buckets, 300, None, &policy)
            .expect("Wide 16->8 drop must activate under DEFAULT_MIN_BUCKET_DROP_TARGET=6");
        assert_eq!(
            plan_16.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8
            }
        );
        assert_eq!(plan_16.moves.len(), 5);
        assert!(plan_16.post_rank_lanes.iter().all(|&l| l <= 8));

        let buckets_with_6 = [1, 2, 4, 6, 8, 16, 32, 64, 128, 256];
        let r0_sub6: Vec<MigrationCandidate> = (0..2usize)
            .map(|i| make_candidate(5000 + i as u64, i, 16, 16, 64, false))
            .collect();
        let snaps_sub6 = vec![
            make_rank(0, 5, 5000, 8000, 0, 16, r0_sub6),
            make_rank(1, 2, 5000, 8000, 0, 16, vec![]),
            make_rank(2, 2, 5000, 8000, 0, 16, vec![]),
            make_rank(3, 2, 5000, 8000, 0, 16, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&snaps_sub6, &buckets_with_6, 350, None, &policy).is_none(),
            "pure BucketDrop must skip sub-b6 drops below min_bucket_drop_target=6"
        );
    }

    #[test]
    fn progressive_bucket_drop_converges_e8b17a30_skewed_snapshots_within_step_budget() {
        let buckets = [1usize, 2, 4, 6, 8, 16, 32, 64, 128, 256];
        let policy = WideRebalancePolicy::default();

        // Replay live `e8b17a30` multi-step convergence scenarios where single-step
        // all-or-nothing `BucketDrop` previously stalled for 48–233 seconds:
        // 1. `[112, 137, 119, 143]` (`256->128`, excess=24, ~6.9 MiB/lane -> 6 moves/step, 4 steps)
        // 2. `[18, 38, 36, 26]`     (`64->32`,  excess=10, ~8.7 MiB/lane -> 5 moves/step, 2 steps)
        // 3. `[7, 20, 18, 12]`      (`32->16`,  excess=6, ~12.8 MiB/lane -> 3 moves/step, 2 steps)
        // 4. `[3, 11, 2, 4]`        (`16->6`,   tot=20,   ~12.8 MiB/lane -> 16->8 then 8->6)
        struct Case {
            label: &'static str,
            init: [usize; 4],
            remote_blocks: usize,
            expected_final_bucket: usize,
            max_steps: usize,
        }
        let cases = [
            Case {
                label: "e8b17a30 256->128",
                init: [112, 137, 119, 143],
                remote_blocks: 37, // ~6.92 MiB/lane (2.90 MiB state + 37*113,920 B KV -> 6 moves/step)
                expected_final_bucket: 128,
                max_steps: 4,
            },
            Case {
                label: "e8b17a30 64->32",
                init: [18, 38, 36, 26],
                remote_blocks: 53, // ~8.66 MiB/lane -> 5 moves/step
                expected_final_bucket: 32,
                max_steps: 2,
            },
            Case {
                label: "e8b17a30 32->16",
                init: [7, 20, 18, 12],
                remote_blocks: 91, // ~12.79 MiB/lane -> 3 moves/step
                expected_final_bucket: 16,
                max_steps: 2,
            },
            Case {
                label: "e8b17a30 16->6 tail",
                init: [3, 11, 2, 4],
                remote_blocks: 91, // ~12.79 MiB/lane -> 3 moves/step (16->8, then 8->6)
                expected_final_bucket: 6,
                max_steps: 2,
            },
        ];

        for case in cases {
            let mut counts = case.init;
            let mut step = 100u64;
            let mut last_step = None;
            let mut steps_taken = 0usize;
            let mut saw_progress = false;
            let mut saw_drop = false;

            while bucket_for_lanes(*counts.iter().max().unwrap(), &buckets)
                > case.expected_final_bucket
            {
                assert!(
                    steps_taken < case.max_steps,
                    "{}: failed to converge to b{} within {} steps (stuck at {:?})",
                    case.label,
                    case.expected_final_bucket,
                    case.max_steps,
                    counts
                );
                let snaps: Vec<WideRankLoadSnapshot> = (0..4usize)
                    .map(|r| {
                        let cands: Vec<MigrationCandidate> = (0..counts[r])
                            .map(|i| {
                                make_candidate(
                                    ((steps_taken as u64 + 1) << 24)
                                        | ((r as u64) << 16)
                                        | (i as u64 + 1),
                                    i,
                                    case.remote_blocks,
                                    0,
                                    64,
                                    false,
                                )
                            })
                            .collect();
                        let mut s = make_rank(r, counts[r], 4_000, 8_000, 0, 0, cands);
                        s.request_slot_capacity = 256;
                        s.free_request_slots = 256 - counts[r];
                        s
                    })
                    .collect();
                let summaries: Vec<WideRankLoadSummary> =
                    snaps.iter().map(|s| s.summary(step, &policy)).collect();
                let phase0 = wide_rebalance_phase0(&summaries, &buckets, step, last_step, &policy);
                assert!(
                    phase0.triggered,
                    "{}: Phase 0 must trigger at {:?}",
                    case.label, counts
                );
                let selective = selective_snapshots_from_phase0(&snaps, phase0);
                let plan = plan_wide_rebalance(&snaps, &buckets, step, last_step, &policy)
                    .unwrap_or_else(|| {
                        panic!("{}: planner returned None at {:?}", case.label, counts)
                    });
                let sel_plan = plan_wide_rebalance(&selective, &buckets, step, last_step, &policy);
                assert_eq!(
                    sel_plan,
                    Some(plan.clone()),
                    "{}: Phase-0/1 parity mismatch",
                    case.label
                );
                assert!(
                    plan.moves.len() <= policy.max_lanes_per_step,
                    "{}: exceeded max_lanes_per_step",
                    case.label
                );
                assert!(
                    plan.total_estimated_p2p_bytes <= policy.max_bytes_per_step,
                    "{}: exceeded max_bytes_per_step ({})",
                    case.label,
                    plan.total_estimated_p2p_bytes
                );
                match plan.reason {
                    WideRebalanceReason::BucketDropProgress { .. } => saw_progress = true,
                    WideRebalanceReason::BucketDrop { .. } => saw_drop = true,
                    other => panic!("{}: unexpected reason {other:?}", case.label),
                }
                counts = [
                    plan.post_rank_lanes[0],
                    plan.post_rank_lanes[1],
                    plan.post_rank_lanes[2],
                    plan.post_rank_lanes[3],
                ];
                last_step = Some(step);
                step += policy.cooldown_rounds;
                steps_taken += 1;
            }

            assert!(saw_drop, "{}: must finish with BucketDrop", case.label);
            if case.max_steps >= 2 && case.label != "e8b17a30 16->6 tail" {
                assert!(
                    saw_progress,
                    "{}: multi-step convergence must emit BucketDropProgress",
                    case.label
                );
            }
            // Once converged to target bucket, planner must stabilize (zero oscillation).
            let done_snaps: Vec<WideRankLoadSnapshot> = (0..4usize)
                .map(|r| {
                    let cands: Vec<MigrationCandidate> = (0..counts[r])
                        .map(|i| {
                            make_candidate(
                                ((r as u64) << 16) | (i as u64 + 1),
                                i,
                                case.remote_blocks,
                                0,
                                64,
                                false,
                            )
                        })
                        .collect();
                    let mut s = make_rank(r, counts[r], 4_000, 8_000, 0, 0, cands);
                    s.request_slot_capacity = 256;
                    s.free_request_slots = 256 - counts[r];
                    s
                })
                .collect();
            assert!(
                plan_wide_rebalance(&done_snaps, &buckets, step, last_step, &policy).is_none(),
                "{}: converged state {:?} must not oscillate",
                case.label,
                counts
            );
        }
    }

    #[test]
    fn prefill_evacuation_dst_util_cap_uses_total_request_slot_capacity() {
        let buckets = [1, 2, 4, 8, 16, 32];
        let policy = WideRebalancePolicy::default(); // 75% max destination util cap
        let mut r0 = make_rank(
            0,
            1,
            4000,
            8000,
            8192,
            0,
            vec![make_candidate(1, 0, 4, 0, 64, false)],
        );
        r0.request_slot_capacity = 16;
        r0.free_request_slots = 15;
        // Sibling ranks each have max_batch=16, 7 active decode lanes (still in
        // bucket 8 after absorbing 1 lane), and 5 held `done`/prefill slots -> 4
        // free request slots.
        // Without `request_slot_capacity`, `dst_cap = 7 + 4 = 11` and absorbing
        // 1 lane looks like `8 / 11 = 72.7% <= 75%` (wrongly admitted).
        // With `request_slot_capacity = 16`, real post-move utilization is
        // `(16 - 3) / 16 = 13 / 16 = 81.25% > 75%`, so evacuation must decline.
        let mk_sibling = |rank: usize| {
            let mut s = make_rank(rank, 7, 4000, 8000, 0, 0, vec![]);
            s.request_slot_capacity = 16;
            s.free_request_slots = 4;
            s
        };
        let snaps = vec![r0.clone(), mk_sibling(1), mk_sibling(2), mk_sibling(3)];
        assert!(
            plan_wide_rebalance(&snaps, &buckets, 100, None, &policy).is_none(),
            "real 13/16 = 81.25% destination utilization must exceed 75% cap"
        );

        // With 5 free request slots on rank 1 (`(16 - 4) / 16 = 75.0%`), the
        // single lane evacuation fits within the 75% cap and lands on rank 1.
        let mut s1_room = mk_sibling(1);
        s1_room.free_request_slots = 5;
        let snaps_ok = vec![r0, s1_room, mk_sibling(2), mk_sibling(3)];
        let plan = plan_wide_rebalance(&snaps_ok, &buckets, 100, None, &policy)
            .expect("exact 12/16 = 75.0% destination utilization must fit");
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].dst_rank, 1);
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_wide_rebalance_bucket_drop_dsv41_ab() {
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128, 256];
        let policy = WideRebalancePolicy::default();
        // Realistic Ember #2328 skew scenario: Rank 0 holds 34 lanes (forcing B=64
        // across all 4 GPUs), Ranks 1-3 hold 22/24/26 lanes, 24-block shared system
        // preamble already resident across all 4 ranks.
        let r0_cands: Vec<MigrationCandidate> = (0..34usize)
            .map(|i| {
                let blocks = 24 + (i % 16) * 4;
                make_candidate(1000 + i as u64, i, blocks, 24, 96, false)
            })
            .collect();
        let snaps = vec![
            make_rank(0, 34, 4000, 8000, 0, 24, r0_cands),
            make_rank(1, 22, 5000, 8000, 0, 24, vec![]),
            make_rank(2, 24, 5000, 8000, 0, 24, vec![]),
            make_rank(3, 26, 5000, 8000, 0, 24, vec![]),
        ];

        // Warmup.
        let sample =
            plan_wide_rebalance(&snaps, &buckets, 100, None, &policy).expect("bucket drop 64->32");
        assert_eq!(
            sample.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 64,
                bucket_after: 32
            }
        );

        let iters = 2_000u32;
        let t0 = std::time::Instant::now();
        let mut sink_bytes = 0usize;
        for step in 0..iters {
            let p = plan_wide_rebalance(&snaps, &buckets, 100 + u64::from(step), None, &policy)
                .expect("plan");
            sink_bytes = sink_bytes.wrapping_add(p.total_estimated_p2p_bytes);
        }
        let elapsed = t0.elapsed();
        let avg_us = (elapsed.as_secs_f64() * 1.0e6) / f64::from(iters);
        let raw_kv_bytes: usize = sample
            .moves
            .iter()
            .map(|m| (m.dedup_hit_blocks + m.remote_p2p_blocks) * DEFAULT_PAGE_BYTES)
            .sum();
        let dedup_saved_bytes: usize = sample
            .moves
            .iter()
            .map(|m| m.dedup_hit_blocks * DEFAULT_PAGE_BYTES)
            .sum();
        let p2p_us =
            (sample.total_estimated_p2p_bytes as f64) / (MEASURED_PCIE_GEN4_PEER_GB_S * 1.0e3);
        eprintln!(
            "bench_wide_rebalance_bucket_drop_dsv41_ab: planner={avg_us:.2} us/eval, \
             moves={}, p2p_bytes={} B (saved={} B / raw_kv={} B via BlockDigest dedup), \
             est_pcie_gen4_p2p={p2p_us:.1} us, sink={sink_bytes}",
            sample.moves.len(),
            sample.total_estimated_p2p_bytes,
            dedup_saved_bytes,
            raw_kv_bytes,
        );
    }

    fn selective_snapshots_from_phase0(
        full_snaps: &[WideRankLoadSnapshot],
        phase0: WideRebalancePhase0,
    ) -> Vec<WideRankLoadSnapshot> {
        full_snaps
            .iter()
            .map(|s| WideRankLoadSnapshot {
                rank: s.rank,
                active_decode_lanes: s.active_decode_lanes,
                queued_prefill_tokens: s.queued_prefill_tokens,
                free_kv_pages: s.free_kv_pages,
                total_kv_pages: s.total_kv_pages,
                free_request_slots: s.free_request_slots,
                request_slot_capacity: s.request_slot_capacity,
                available_tx_rows: s.available_tx_rows,
                resident_digests: if phase0.is_dst(s.rank) {
                    Arc::clone(&s.resident_digests)
                } else {
                    Arc::new(BTreeSet::new())
                },
                candidates: if phase0.is_source(s.rank) {
                    s.candidates.clone()
                } else {
                    Vec::new()
                },
            })
            .collect()
    }

    #[test]
    fn phase0_preserves_blocked_heaviest_prefill_rank_against_kv_pressure_masking() {
        let buckets = [1usize, 2, 4, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();

        // Regression test for `#2436` rev #9843 under `WideRebalancePolicy::default()`:
        // - rank 0: heaviest prefill (10_000 tokens, 3 eligible lanes), blocked because clean
        //   siblings (rank 2: 14->16 = 2 absorbable, rank 3: 16->16 = 0) only absorb 2 < 3.
        // - rank 1: lighter prefill (8_000 tokens, 1 eligible lane) AND KV-pressured (50/1000).
        // Phase 0 triggers via KvPressure on rank 1. Retaining blocked prefill rank 0 in
        // `source_rank_mask` guarantees `plan_prefill_evacuation` still selects rank 0,
        // declines cleanly, and falls through to `KvPressure { pressured_rank: 1 }`.
        let mk_cands = |rank: usize, count: usize| -> Vec<MigrationCandidate> {
            (0..count)
                .map(|i| make_candidate(((rank as u64 + 1) << 12) + i as u64, i, 8, 4, 64, false))
                .collect()
        };
        let mut r0 = make_rank(0, 3, 200, 1000, 10_000, 4, mk_cands(0, 3));
        r0.request_slot_capacity = 64;
        r0.free_request_slots = 61;
        let mut r1 = make_rank(1, 1, 50, 1000, 8_000, 4, mk_cands(1, 1));
        r1.request_slot_capacity = 64;
        r1.free_request_slots = 63;
        let mut r2 = make_rank(2, 14, 500, 1000, 0, 4, mk_cands(2, 14));
        r2.request_slot_capacity = 64;
        r2.free_request_slots = 50;
        let mut r3 = make_rank(3, 16, 200, 1000, 0, 4, mk_cands(3, 16));
        r3.request_slot_capacity = 64;
        r3.free_request_slots = 48;
        let full_snaps = vec![r0, r1, r2, r3];

        let oracle = plan_wide_rebalance(&full_snaps, &buckets, 100, None, &policy);
        assert_eq!(
            oracle.as_ref().map(|p| p.reason),
            Some(WideRebalanceReason::KvPressure { pressured_rank: 1 })
        );

        // Sanity: verify that masking rank 0's candidates WOULD have falsely flipped
        // the planner to `PrefillEvacuation { prefill_rank: 1 }`.
        let masked_bug_phase0 = WideRebalancePhase0 {
            triggered: true,
            source_rank_mask: rank_bit(1),
            dst_rank_mask: rank_bit(2),
        };
        let masked_plan = plan_wide_rebalance(
            &selective_snapshots_from_phase0(&full_snaps, masked_bug_phase0),
            &buckets,
            100,
            None,
            &policy,
        );
        assert_eq!(
            masked_plan.as_ref().map(|p| p.reason),
            Some(WideRebalanceReason::PrefillEvacuation { prefill_rank: 1 })
        );

        let summaries: Vec<WideRankLoadSummary> =
            full_snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let phase0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(phase0.triggered);
        assert!(
            phase0.is_source(0) && phase0.is_source(1),
            "blocked heaviest prefill rank 0 and KvPressure rank 1 must both remain sources: {phase0:?}"
        );
        let selective_snaps = selective_snapshots_from_phase0(&full_snaps, phase0);
        let selective = plan_wide_rebalance(&selective_snaps, &buckets, 100, None, &policy);
        assert_eq!(selective, oracle);
    }

    #[test]
    fn phase0_preserves_blocked_most_pressured_rank_under_custom_kv_policy() {
        let buckets = [1usize, 2, 4, 8, 16, 32];
        // Symmetric masking regression under custom policy where
        // `kv_pressure_donor_bps <= kv_pressure_low_bps` and BucketDrop
        // declines in Phase 1 (destinations fail post-move KV headroom for the
        // candidate's `total_pages`), falling through to `plan_kv_pressure`:
        // - rank 0: 1500 bps (>= donor 1000, < low 3000), active=8 (at target 8,
        //   not a BucketDrop dst), free_slots=10 -> lowest pressured rank with
        //   eligible lanes, but NO sibling can donate.
        // - rank 1: 2000 bps (< low 3000), active=10 (BucketDrop 10->8 source),
        //   free_slots=0 (cannot donate to rank 0).
        // - ranks 2, 3: free_kv=17 (>= min_dst_free_kv_pages_after=16, so Phase 0
        //   marks them as BucketDrop dsts, but 17 < total_pages(2) + 16 = 18 in
        //   Phase 1, declining BucketDrop with 0 moves), active=6, free_slots=10,
        //   170 bps (< donor 1000).
        let policy = WideRebalancePolicy {
            prefill_evacuation_enabled: false,
            min_bucket_drop_target: 8,
            kv_pressure_low_bps: 3_000,
            kv_pressure_donor_bps: 1_000,
            max_bytes_per_step: 4 * 1024 * 1024,
            ..WideRebalancePolicy::default()
        };
        let mk_cands = |rank: usize, count: usize, blocks: usize| -> Vec<MigrationCandidate> {
            (0..count)
                .map(|i| {
                    make_candidate(
                        ((rank as u64 + 1) << 12) + i as u64,
                        i,
                        blocks,
                        0,
                        64,
                        false,
                    )
                })
                .collect()
        };
        let mut r0 = make_rank(0, 8, 150, 1000, 0, 0, mk_cands(0, 8, 1));
        r0.free_request_slots = 10;
        let mut r1 = make_rank(1, 10, 200, 1000, 0, 0, mk_cands(1, 10, 1));
        r1.free_request_slots = 0;
        let mut r2 = make_rank(2, 6, 17, 1000, 0, 0, vec![]);
        r2.free_request_slots = 10;
        let mut r3 = make_rank(3, 6, 17, 1000, 0, 0, vec![]);
        r3.free_request_slots = 10;
        let full_snaps = vec![r0, r1, r2, r3];

        let oracle = plan_wide_rebalance(&full_snaps, &buckets, 100, None, &policy);
        assert_eq!(
            oracle, None,
            "oracle must decline BucketDrop (dst KV headroom) and KvPressure (rank 0 has no donor)"
        );

        // Sanity: masking rank 0's candidates WOULD have falsely fallen through to rank 1
        // with rank 0 acting as donor.
        let masked_bug_phase0 = WideRebalancePhase0 {
            triggered: true,
            source_rank_mask: rank_bit(1),
            dst_rank_mask: rank_bit(2) | rank_bit(3),
        };
        let masked_plan = plan_wide_rebalance(
            &selective_snapshots_from_phase0(&full_snaps, masked_bug_phase0),
            &buckets,
            100,
            None,
            &policy,
        );
        assert_eq!(
            masked_plan.as_ref().map(|p| p.reason),
            Some(WideRebalanceReason::KvPressure { pressured_rank: 1 })
        );

        let summaries: Vec<WideRankLoadSummary> =
            full_snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let phase0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(phase0.triggered, "BucketDrop must trigger Phase 0");
        assert!(
            phase0.is_source(0) && phase0.is_source(1),
            "blocked lowest-KV rank 0 and BucketDrop rank 1 must both remain sources: {phase0:?}"
        );
        let selective_snaps = selective_snapshots_from_phase0(&full_snaps, phase0);
        let selective = plan_wide_rebalance(&selective_snaps, &buckets, 100, None, &policy);
        assert_eq!(selective, oracle);
    }

    #[test]
    fn phase0_selective_snapshots_match_full_planner_across_2000_random_scenarios() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let buckets = [1usize, 2, 4, 6, 8, 16, 32, 64, 128, 256];
        let mut bucket_drop_hits = 0usize;
        let mut bucket_drop_progress_hits = 0usize;
        let mut prefill_evac_hits = 0usize;
        let mut kv_pressure_hits = 0usize;
        let mut skipped_phase0 = 0usize;

        // First verify canonical steady-state balanced fleets short-circuit cleanly.
        let default_policy = WideRebalancePolicy::default();
        for &lanes in &[16usize, 32, 64, 128, 256] {
            let summaries: Vec<WideRankLoadSummary> = (0..4)
                .map(|r| WideRankLoadSummary {
                    rank: r,
                    active_decode_lanes: lanes,
                    eligible_decode_lanes: lanes,
                    queued_prefill_tokens: 0,
                    free_kv_pages: 4_000,
                    total_kv_pages: 8_000,
                    free_request_slots: 256usize.saturating_sub(lanes),
                    request_slot_capacity: 256,
                    available_tx_rows: 8,
                })
                .collect();
            let p0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &default_policy);
            assert!(
                !p0.triggered,
                "balanced {lanes}-lane fleet must short-circuit in Phase 0"
            );
        }

        // Differential oracle across 2,000 randomized 4-rank states (covering all 3
        // triggers, multi-prefill/multi-pressured masking edge cases, custom KV
        // donor<=low thresholds, unsorted order, cooldowns, budget caps, partial
        // eligibility, slot caps, and mixed trigger fallthrough).
        for case in 0..2_000u64 {
            let custom_kv_overlap = (next_u64() % 6) == 0;
            let policy = WideRebalancePolicy {
                prefill_evacuation_enabled: (next_u64() & 1) == 0,
                max_lanes_per_step: 1 + (next_u64() % 6) as usize,
                max_bytes_per_step: match next_u64() % 4 {
                    0 => 4 * 1024 * 1024,
                    1 => 16 * 1024 * 1024,
                    2 => 48 * 1024 * 1024,
                    _ => 128 * 1024 * 1024,
                },
                max_single_lane_bytes: match next_u64() % 3 {
                    0 => 48 * 1024 * 1024,
                    1 => 128 * 1024 * 1024,
                    _ => DEFAULT_MAX_SINGLE_LANE_REBALANCE_BYTES,
                },
                kv_pressure_low_bps: if custom_kv_overlap {
                    3_000
                } else {
                    DEFAULT_KV_PRESSURE_LOW_BPS
                },
                kv_pressure_donor_bps: if custom_kv_overlap {
                    1_000
                } else {
                    DEFAULT_KV_PRESSURE_DONOR_BPS
                },
                ..WideRebalancePolicy::default()
            };
            let current_step = 100 + case;
            let last_step = match next_u64() % 5 {
                0 => Some(current_step.saturating_sub(2)), // in cooldown
                1 => Some(current_step.saturating_sub(30)),
                _ => None,
            };

            let mut full_snaps = Vec::with_capacity(4);
            let mode = next_u64() % 5;
            for r in 0..4usize {
                let active = match mode {
                    0 => [34, 28, 29, 30][r] + (next_u64() % 5) as usize, // bucket-drop prone
                    1 => {
                        if r == 0 {
                            1 + (next_u64() % 3) as usize
                        } else {
                            8 + (next_u64() % 4) as usize
                        }
                    } // prefill-evac prone
                    2 => 16 + (next_u64() % 17) as usize,                 // kv-pressure prone
                    3 => {
                        // Multi-prefill + tight-clean-absorption + evacuated-rank stress mode.
                        if r == 0 && (next_u64() % 3) == 0 {
                            0
                        } else if r < 2 {
                            1 + (next_u64() % 4) as usize
                        } else {
                            13 + (next_u64() % 4) as usize
                        }
                    }
                    _ => (next_u64() % 40) as usize, // mixed
                };
                let eligible = if active == 0 {
                    0
                } else if (mode == 1 && r == 0 || mode == 3 && r < 2) && (next_u64() % 3) != 0 {
                    active
                } else {
                    match next_u64() % 4 {
                        0 => active,
                        1 => active.saturating_sub(1),
                        2 => 0,
                        _ => (next_u64() as usize) % (active + 1),
                    }
                };
                let cap = if mode == 1 || mode == 3 {
                    64
                } else {
                    active.max(16) + (next_u64() % 32) as usize
                };
                let free_slots = if mode == 1 || mode == 3 {
                    cap.saturating_sub(active)
                } else {
                    (next_u64() as usize) % (cap.saturating_sub(active) + 1)
                };
                let total_kv = 1000usize;
                let free_kv = if mode == 1 {
                    500
                } else {
                    match next_u64() % 4 {
                        0 => 40 + (next_u64() % 80) as usize, // < 1200 bps (pressured)
                        1 => 300 + (next_u64() % 400) as usize, // >= 3000 bps (donor)
                        _ => 150 + (next_u64() % 300) as usize,
                    }
                };
                let queued_prefill = if mode == 1 {
                    if r == 0 {
                        4096 + (next_u64() % 4096) as usize
                    } else {
                        0
                    }
                } else if mode == 3 {
                    if r < 2 {
                        4096 + (next_u64() % 8192) as usize
                    } else {
                        0
                    }
                } else {
                    match next_u64() % 4 {
                        0 => 2048 + (next_u64() % 8192) as usize,
                        _ => (next_u64() % 1024) as usize,
                    }
                };
                let resident: BTreeSet<BlockDigest> = (0..(next_u64() % 8))
                    .map(|k| test_digest((k + (next_u64() % 6)) + 1))
                    .collect();
                let candidates: Vec<MigrationCandidate> = (0..eligible)
                    .map(|i| {
                        let blocks = 1 + (next_u64() % 6) as usize;
                        let digests: Vec<BlockDigest> = (0..blocks)
                            .map(|b| test_digest((b as u64 % 8) + 1))
                            .collect();
                        let last_mig = if (next_u64() % 5) == 0 {
                            Some(current_step.saturating_sub(3))
                        } else {
                            None
                        };
                        MigrationCandidate {
                            lane_id: ((r as u64) << 16) | (i as u64 + 1),
                            src_slot: i,
                            consumed_tokens: blocks * 128,
                            remaining_budget: if (next_u64() % 8) == 0 { 4 } else { 64 },
                            penalties_active: (next_u64() & 1) == 0,
                            last_migrated_step: last_mig,
                            whole_block_digests: digests,
                            total_pages: blocks + 1,
                        }
                    })
                    .collect();
                let avail_tx = match next_u64() % 6 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 4,
                    _ => 8,
                };
                full_snaps.push(WideRankLoadSnapshot {
                    rank: r,
                    active_decode_lanes: active,
                    queued_prefill_tokens: queued_prefill,
                    free_kv_pages: free_kv,
                    total_kv_pages: total_kv,
                    free_request_slots: free_slots,
                    request_slot_capacity: cap,
                    available_tx_rows: avail_tx,
                    resident_digests: Arc::new(resident),
                    candidates,
                });
            }

            // Exercise unsorted input order on odd cases.
            if (case & 1) == 1 {
                full_snaps.reverse();
            }

            let oracle =
                plan_wide_rebalance(&full_snaps, &buckets, current_step, last_step, &policy);
            let summaries: Vec<WideRankLoadSummary> = full_snaps
                .iter()
                .map(|s| s.summary(current_step, &policy))
                .collect();
            let phase0 =
                wide_rebalance_phase0(&summaries, &buckets, current_step, last_step, &policy);

            if !phase0.triggered {
                skipped_phase0 += 1;
                assert_eq!(
                    oracle, None,
                    "Phase 0 false negative on case {case}: oracle produced {oracle:?}"
                );
                continue;
            }

            // Construct selective Phase-1 snapshots: strip `candidates` on
            // non-source ranks and strip `resident_digests` on non-dst ranks.
            let selective_snaps = selective_snapshots_from_phase0(&full_snaps, phase0);

            let selective =
                plan_wide_rebalance(&selective_snaps, &buckets, current_step, last_step, &policy);
            assert_eq!(
                selective, oracle,
                "Phase-1 selective plan diverged from oracle on case {case} (phase0={phase0:?})"
            );
            if let Some(ref plan) = oracle {
                match plan.reason {
                    WideRebalanceReason::BucketDrop { .. } => bucket_drop_hits += 1,
                    WideRebalanceReason::BucketDropProgress { .. } => {
                        bucket_drop_progress_hits += 1;
                    }
                    WideRebalanceReason::PrefillEvacuation { .. } => prefill_evac_hits += 1,
                    WideRebalanceReason::KvPressure { .. } => kv_pressure_hits += 1,
                }
            }
        }

        assert!(
            skipped_phase0 > 150,
            "expected Phase 0 skips, got {skipped_phase0}"
        );
        assert!(
            bucket_drop_hits > 30,
            "expected BucketDrop coverage, got {bucket_drop_hits}"
        );
        assert!(
            bucket_drop_progress_hits > 20,
            "expected BucketDropProgress coverage, got {bucket_drop_progress_hits}"
        );
        assert!(
            prefill_evac_hits > 20,
            "expected PrefillEvacuation coverage, got {prefill_evac_hits}"
        );
        assert!(
            kv_pressure_hits > 30,
            "expected KvPressure coverage, got {kv_pressure_hits}"
        );
    }

    #[test]
    fn bucket_drop_preserves_evacuated_prefill_rank_and_prefers_clean_destinations() {
        let buckets = [1usize, 2, 4, 6, 8, 16, 32];
        let policy = WideRebalancePolicy::default();

        // 1. `[9, 0(20k prefill), 7, 7]` (bucket 16 -> 8): Rank 1 was evacuated for
        //    elastic `1P+3D` prefill isolation and has the lowest lane count (`0`),
        //    so naive tie-breaking would drop a decode lane straight back onto Rank 1.
        //    Prefill-aware `BucketDrop` MUST exclude evacuated Rank 1 and drop `9 -> 8`
        //    onto clean Rank 2 (`[8, 0, 8, 7]`).
        let r0_cands = vec![make_candidate(601, 0, 32, 0, 128, false)];
        let snaps = vec![
            make_rank(0, 9, 5000, 8000, 0, 0, r0_cands),
            make_rank(1, 0, 5000, 8000, 20_480, 0, vec![]),
            make_rank(2, 7, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 7, 5000, 8000, 0, 0, vec![]),
        ];
        let summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let phase0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(phase0.triggered);
        assert!(
            !phase0.is_dst(1),
            "Phase 0 must not mark evacuated prefill rank 1 as a BucketDrop destination"
        );
        let plan = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("must drop b16->b8 onto clean sibling");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8
            }
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].dst_rank, 2);
        assert_eq!(plan.post_rank_lanes, vec![8, 0, 8, 7]);
        assert_eq!(
            plan_wide_rebalance(
                &selective_snapshots_from_phase0(&snaps, phase0),
                &buckets,
                100,
                None,
                &policy,
            ),
            Some(plan)
        );

        // 2. `[9, 0(20k prefill), 8, 8]`: clean siblings are full at `target_bucket=8`,
        //    so only evacuated Rank 1 has room. `BucketDrop` MUST hold off (Phase 0
        //    short-circuits) until Rank 1's prefill drains.
        let snaps_hold = vec![
            make_rank(
                0,
                9,
                5000,
                8000,
                0,
                0,
                vec![make_candidate(602, 0, 32, 0, 128, false)],
            ),
            make_rank(1, 0, 5000, 8000, 20_480, 0, vec![]),
            make_rank(2, 8, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 8, 5000, 8000, 0, 0, vec![]),
        ];
        let hold_summaries: Vec<WideRankLoadSummary> =
            snaps_hold.iter().map(|s| s.summary(100, &policy)).collect();
        assert!(
            !wide_rebalance_phase0(&hold_summaries, &buckets, 100, None, &policy).triggered,
            "Phase 0 must short-circuit when only an evacuated prefill rank has BucketDrop room"
        );
        assert!(plan_wide_rebalance(&snaps_hold, &buckets, 100, None, &policy).is_none());

        // 3. `[9, 3(20k prefill), 7, 7]`: Rank 1 is non-evacuated (`active = 3 > 0`)
        //    with heavy prefill and lower lane count than Rank 2 (`3 < 7`) AND holds
        //    shared prefix blocks (cheaper P2P). `BucketDrop` MUST still prefer clean
        //    Rank 2 over heavy-prefill Rank 1.
        let snaps_prefer_clean = vec![
            make_rank(
                0,
                9,
                5000,
                8000,
                0,
                0,
                vec![make_candidate(603, 0, 32, 16, 128, false)],
            ),
            make_rank(1, 3, 5000, 8000, 20_480, 16, vec![]),
            make_rank(2, 7, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 7, 5000, 8000, 0, 0, vec![]),
        ];
        let plan_clean = plan_wide_rebalance(&snaps_prefer_clean, &buckets, 100, None, &policy)
            .expect("must drop b16->b8 onto clean rank 2");
        assert_eq!(plan_clean.moves[0].dst_rank, 2);
        assert_eq!(plan_clean.post_rank_lanes, vec![8, 3, 8, 7]);
    }

    #[test]
    fn long_context_lanes_migrate_for_prefill_evacuation_and_kv_pressure_with_clean_donor_preference(
    ) {
        let buckets = [1usize, 2, 4, 6, 8, 16, 32];
        let policy = WideRebalancePolicy::default();

        // 1. Single long-context `128k` lane (`1,024` unshared blocks ≈ `114 MiB`)
        //    on a prefilling rank evacuates cleanly under `max_single_lane_bytes = 192 MiB`.
        let heavy_lane = make_candidate(701, 0, 1_024, 0, 512, false);
        let snaps_evac = vec![
            make_rank(0, 1, 5000, 8000, 12_288, 0, vec![heavy_lane]),
            make_rank(1, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(2, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 0, vec![]),
        ];
        let evac = plan_wide_rebalance(&snaps_evac, &buckets, 100, None, &policy)
            .expect("128k solo lane must evacuate off prefilling rank under 192 MiB cap");
        assert_eq!(
            evac.reason,
            WideRebalanceReason::PrefillEvacuation { prefill_rank: 0 }
        );
        assert_eq!(evac.moves.len(), 1);
        assert_eq!(evac.post_rank_lanes, vec![0, 11, 10, 10]);
        assert!(evac.total_estimated_p2p_bytes > policy.max_bytes_per_step);
        assert!(evac.total_estimated_p2p_bytes <= policy.max_single_lane_bytes);

        // Same 128k lane with tiny remaining budget (`16 < 32`) declines oversize evacuation.
        let short_tail_lane = make_candidate(702, 0, 1_024, 0, 16, false);
        let snaps_evac_short = vec![
            make_rank(0, 1, 5000, 8000, 12_288, 0, vec![short_tail_lane]),
            make_rank(1, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(2, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 0, vec![]),
        ];
        assert!(
            plan_wide_rebalance(&snaps_evac_short, &buckets, 100, None, &policy).is_none(),
            "short-tail 128k lane (budget < 32) must not pay 4+ ms P2P for PrefillEvacuation"
        );

        // 2. Heavy prefill (`>= 16k`) with 2 `64k` lanes (`~120 MiB` total <= `192 MiB`)
        //    evacuates both lanes cleanly when remaining budget amortizes the move.
        let snaps_heavy_evac = vec![
            make_rank(
                0,
                2,
                5000,
                8000,
                24_576,
                0,
                vec![
                    make_candidate(703, 0, 512, 0, 256, false),
                    make_candidate(704, 1, 512, 0, 256, false),
                ],
            ),
            make_rank(1, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(2, 10, 5000, 8000, 0, 0, vec![]),
            make_rank(3, 10, 5000, 8000, 0, 0, vec![]),
        ];
        let heavy_evac = plan_wide_rebalance(&snaps_heavy_evac, &buckets, 100, None, &policy)
            .expect("24k prefill with two 64k lanes (~120 MiB) must evacuate cleanly");
        assert_eq!(
            heavy_evac.reason,
            WideRebalanceReason::PrefillEvacuation { prefill_rank: 0 }
        );
        assert_eq!(heavy_evac.moves.len(), 2);
        assert_eq!(heavy_evac.post_rank_lanes, vec![0, 11, 11, 10]);

        // 3. `KvPressure` relief moves a `128k` lane (`~114 MiB`, even with small remaining
        //    budget because KV pressure is a pool-safety trigger) AND prefers clean donor
        //    Rank 3 over heavy-prefill donor Rank 0.
        let snaps_kv = vec![
            make_rank(0, 10, 6000, 8000, 20_480, 256, vec![]), // heavy prefill + cached prefix
            make_rank(1, 10, 6000, 8000, 20_480, 256, vec![]), // heavy prefill + cached prefix
            make_rank(
                2,
                10,
                500, // 6.25% free < 15% low watermark
                8000,
                0,
                0,
                vec![make_candidate(710, 0, 1_024, 0, 16, false)],
            ),
            make_rank(3, 10, 6000, 8000, 0, 0, vec![]), // clean donor!
        ];
        let kv_plan = plan_wide_rebalance(&snaps_kv, &buckets, 100, None, &policy)
            .expect("KvPressure must relieve 128k lane under 192 MiB cap");
        assert_eq!(
            kv_plan.reason,
            WideRebalanceReason::KvPressure { pressured_rank: 2 }
        );
        assert_eq!(kv_plan.moves.len(), 1);
        assert_eq!(kv_plan.moves[0].lane_id, 710);
        assert_eq!(
            kv_plan.moves[0].dst_rank, 3,
            "KvPressure must prefer clean donor rank 3 over heavy-prefill ranks 0/1"
        );
    }

    #[test]
    fn available_tx_rows_bounds_bucket_drop_to_committable_progress_and_skips_zero() {
        let buckets = [1usize, 2, 4, 6, 8, 16, 32, 64];
        let policy = WideRebalancePolicy::default();

        // 1. `[35, 29, 30, 30]` targeting `b32` with `available_tx_rows = 1` on every rank
        //    (live DSV4.1 Flash state: all 7 hot snapshot rows pinned + 1 idle carved
        //    overflow `transfer_row`). Must emit a committable 1-lane `BucketDropProgress`
        //    instead of planning 3 moves and aborting in Stage 1.
        let r0_cands = (0..35)
            .map(|i| make_candidate(800 + i as u64, i, 8, 4, 128, false))
            .collect();
        let mut snaps = vec![
            make_rank(0, 35, 5000, 8000, 0, 4, r0_cands),
            make_rank(1, 29, 5000, 8000, 0, 4, vec![]),
            make_rank(2, 30, 5000, 8000, 0, 4, vec![]),
            make_rank(3, 30, 5000, 8000, 0, 4, vec![]),
        ];
        for s in &mut snaps {
            s.available_tx_rows = 1;
        }
        let summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        let p0 = wide_rebalance_phase0(&summaries, &buckets, 100, None, &policy);
        assert!(p0.triggered);
        let plan = plan_wide_rebalance(&snaps, &buckets, 100, None, &policy)
            .expect("1 available tx row must emit 1-move BucketDropProgress");
        assert_eq!(
            plan.reason,
            WideRebalanceReason::BucketDropProgress {
                bucket_before: 64,
                target_bucket: 32
            }
        );
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].src_rank, 0);
        assert_eq!(plan.moves[0].dst_rank, 1);
        assert_eq!(plan.post_rank_lanes, vec![34, 30, 30, 30]);
        assert_eq!(
            plan_wide_rebalance(
                &selective_snapshots_from_phase0(&snaps, p0),
                &buckets,
                100,
                None,
                &policy,
            ),
            Some(plan)
        );

        // 2. When `src` rank 0 has `available_tx_rows = 0`, Phase 0 must short-circuit
        //    and planner must return `None` (zero wasted Stage-1 aborts).
        snaps[0].available_tx_rows = 0;
        let zero_src_summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        assert!(
            !wide_rebalance_phase0(&zero_src_summaries, &buckets, 100, None, &policy).triggered,
            "Phase 0 must short-circuit when no overloaded source has an available tx row"
        );
        assert!(plan_wide_rebalance(&snaps, &buckets, 100, None, &policy).is_none());

        // 3. When all destinations have `available_tx_rows = 0`, Phase 0 must also
        //    short-circuit cleanly.
        snaps[0].available_tx_rows = 2;
        for s in &mut snaps[1..] {
            s.available_tx_rows = 0;
        }
        let zero_dst_summaries: Vec<WideRankLoadSummary> =
            snaps.iter().map(|s| s.summary(100, &policy)).collect();
        assert!(
            !wide_rebalance_phase0(&zero_dst_summaries, &buckets, 100, None, &policy).triggered,
            "Phase 0 must short-circuit when no destination has an available tx row"
        );
        assert!(plan_wide_rebalance(&snaps, &buckets, 100, None, &policy).is_none());
    }
}
