//! Unified point-to-point PCIe P2P KV + state-row transfer engine and planners
//! (`david/ember#2334`).
//!
//! While [`super::transfer`] handles collective `1 -> W - 1` `Wide -> Narrow`
//! mirroring and Narrow burst-and-return hydration, two high-impact Wide-mode
//! optimizations require **single-source to single-destination (`src_rank ->
//! dst_rank`)** transfers:
//!
//! 1. **Wide-Mode Cross-Rank P2P Prefix Hydration** ([`plan_wide_peer_hydration`]):
//!    hydrates a parked snapshot checkpoint from `src_rank` directly into
//!    `dst_rank` over PCIe P2P instead of cold-prefilling or broadcasting to all
//!    `W - 1` peers, deduplicating whole KV blocks already warm in `dst_rank`'s
//!    local `SessionCache`.
//! 2. **Live P2P Lane Migration** ([`plan_live_lane_migration`]): moves an
//!    active Wide decoding lane (immutable whole blocks + optional mutable
//!    partial tail page + live continuation state row + penalty-gated histogram)
//!    from an overloaded `src_rank` to a lightly loaded `dst_rank` in `< 2 ms`
//!    to eliminate Wide rank-skew padding.
//!
//! Both flows share one fail-closed, transactional, zero-`unsafe` executor
//! ([`execute_point_to_point_transfer`]) that reuses [`PeerMemoryTable`],
//! [`PeerCopyBackend`], [`PeerMirrorResources`], and
//! [`coalesce_peer_page_copies`].

// Foundation primitives shared by follow-up Wide P2P prefix hydration and
// Live P2P lane migration callers (Refs #2334); checked strictly under `test`.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};

use crate::session_cache::BlockDigest;

use super::runtime::{DualModeWorldState, PinnedWidePeerHydration, WidePeerHydrationPin};
use super::transfer::{
    coalesce_peer_page_copies, PeerCopyBackend, PeerMemoryTable, PeerMirrorResources,
    ResolvedPageCopy,
};
use super::{
    validate_parked_checkpoint, ParkedCheckpoint, TransferGeometry, DEFAULT_MIN_FREE_PAGES_PER_PEER,
};

/// Default minimum net prefix gain (tokens) required before hydrating a parked
/// checkpoint from a peer rank in Wide mode (4 pages = 512 tokens).
pub(crate) const DEFAULT_WIDE_HYDRATION_MIN_GAIN_TOKENS: usize = 512;
/// Default upper bound on estimated single-request Wide P2P hydration latency
/// (`40 ms`). A 1M-token DSV41 checkpoint costs about 35 ms at 27 GB/s
/// or 38 ms at 24.7 GB/s. Keep a separate bound on peer occupancy even
/// when recomputing the prefix would be much slower.
pub(crate) const DEFAULT_WIDE_HYDRATION_MAX_TRANSFER_US: u64 = 40_000;
/// Conservative single-rank DP4 cold-prefill throughput floor (tokens/ms) used
/// to verify that P2P hydration strictly beats local recomputation.
pub(crate) const DEFAULT_WIDE_PREFILL_TOKENS_PER_MS: f64 = 16.0;

/// Backing location of a parked checkpoint's continuation state-row bytes on
/// `owner_rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PeerStateRowSource {
    /// Physical row inside `owner_rank`'s package `state_pool` (copied via BAR1 P2P).
    StatePoolRow(usize),
    /// Virtual on-device `SnapshotOverflow` row at GPU device VA `src_va` on
    /// `owner_rank`'s CUDA context (copied via BAR1 P2P).
    DeviceOverflowVa(u64),
    /// Virtual pinned host `SnapshotOverflow` row at process-shared host VA
    /// `src_host_va` (`PORTABLE | DEVICEMAP`; copied via async HtoD onto `dst_rank`).
    HostOverflowVa(u64),
}

/// Continuation state-pool copy target for a point-to-point P2P transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerStateRowTransfer {
    /// KV-only transfer (no continuation `state_pool` copy).
    None,
    /// Copy a raw physical parked snapshot row (`state_pool[src_row]` ->
    /// `state_pool[dst_row]`).
    SnapshotRow { src_row: usize, dst_row: usize },
    /// Copy a virtual on-device `SnapshotOverflow` row (`src_va` on `src_rank`
    /// -> `state_pool[dst_row]`).
    DeviceOverflowRow { src_va: u64, dst_row: usize },
    /// Copy a virtual pinned host `SnapshotOverflow` row (`src_host_va` ->
    /// `state_pool[dst_row]`).
    HostOverflowRow { src_host_va: u64, dst_row: usize },
    /// Copy a logical live request slot (`1 + slot * state_block_rows`,
    /// preserving sentinel row `0`).
    LiveSlot {
        src_request_slot: usize,
        dst_request_slot: usize,
    },
}

/// Optional `admission_histogram` row copy (`517 KiB` on DSV4.1).
///
/// Callers omit this (`None`) whenever repetition/frequency/presence penalties
/// are inactive, avoiding an unnecessary 517 KiB PCIe DMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeerHistogramTransfer {
    pub(crate) src_slot: usize,
    pub(crate) dst_slot: usize,
}

/// Completion synchronization strategy for [`execute_point_to_point_transfer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerTransferSync {
    /// Block until `dst_stream` finishes all queued P2P copies.
    StreamSync,
    /// Record a GPU event on `dst_stream` (zero host sync); the caller orders
    /// subsequent compute via `stream_wait_event(compute_stream, event)`.
    RecordEvent(u64),
}

/// One immutable whole prefix block already resident in `dst_rank`'s local
/// `SessionCache` (0 B copied; pinned locally instead).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PointToPointCachedBind {
    pub(crate) block_index: usize,
    pub(crate) block_digest: BlockDigest,
}

/// One physical KV page to copy from `src_rank` into a freshly allocated page
/// on `dst_rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PointToPointPageCopy {
    pub(crate) block_index: usize,
    pub(crate) src_page_id: u32,
    /// Present for immutable whole prefix blocks (eligible for post-transfer
    /// insertion into `dst_rank`'s local `SessionCache`); `None` for mutable
    /// trailing partial pages.
    pub(crate) block_digest: Option<BlockDigest>,
}

/// Validated `src_rank -> dst_rank` point-to-point P2P transfer plan shared by
/// Wide-mode cross-rank prefix hydration and Live P2P lane migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PointToPointTransferPlan {
    pub(crate) transfer_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) dst_rank: usize,
    pub(crate) total_pages: usize,
    pub(crate) cached_binds: Vec<PointToPointCachedBind>,
    pub(crate) page_copies: Vec<PointToPointPageCopy>,
    pub(crate) state_row: PeerStateRowTransfer,
    pub(crate) histogram: Option<PeerHistogramTransfer>,
    pub(crate) estimated_bytes: u64,
    pub(crate) estimated_us: u64,
}

impl PointToPointTransferPlan {
    /// Number of KV pages satisfied locally on `dst_rank` with zero PCIe traffic.
    #[must_use]
    pub(crate) fn cached_blocks(&self) -> usize {
        self.cached_binds.len()
    }

    /// Number of KV pages that must be allocated and DMA-copied from `src_rank`.
    #[must_use]
    pub(crate) fn copied_pages(&self) -> usize {
        self.page_copies.len()
    }

    /// Rebind the destination physical snapshot row in place once a Wide
    /// hydration caller confirms a profitable peer match and reserves its row.
    pub(crate) fn rebind_dst_snapshot_row(&mut self, dst_snapshot_row: usize) {
        match &mut self.state_row {
            PeerStateRowTransfer::SnapshotRow { dst_row, .. }
            | PeerStateRowTransfer::DeviceOverflowRow { dst_row, .. }
            | PeerStateRowTransfer::HostOverflowRow { dst_row, .. } => {
                *dst_row = dst_snapshot_row;
            }
            PeerStateRowTransfer::None | PeerStateRowTransfer::LiveSlot { .. } => {}
        }
    }
}

/// Verified resource bindings and DMA telemetry returned by
/// [`execute_point_to_point_transfer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PointToPointTransferReceipt {
    pub(crate) transfer_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) dst_rank: usize,
    /// Complete destination physical page table (`len == plan.total_pages`)
    /// with every logical block populated and zero duplicates or gaps.
    pub(crate) dst_page_table: Vec<u32>,
    /// Local `SessionCache` blocks pinned on `dst_rank`:
    /// `(block_index, block_digest, phys_page_id)`.
    pub(crate) pinned_blocks: Vec<(usize, BlockDigest, u32)>,
    /// Newly allocated destination pages copied from `src_rank`:
    /// `(block_index, optional_block_digest, dst_page_id)`.
    pub(crate) allocated_pages: Vec<(usize, Option<BlockDigest>, u32)>,
    pub(crate) kv_dma_ops: usize,
    pub(crate) kv_dma_bytes: u64,
    pub(crate) state_dma_bytes: u64,
    pub(crate) histogram_dma_bytes: u64,
    pub(crate) total_dma_ops: usize,
    pub(crate) total_dma_bytes: u64,
    pub(crate) sync: PeerTransferSync,
}

/// Profitability and KV-headroom policy for Wide-mode cross-rank P2P prefix
/// hydration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WidePeerHydrationPolicy {
    /// Require the peer checkpoint to extend `dst_rank`'s local prefix hit by
    /// at least this many tokens.
    pub(crate) min_gain_tokens: usize,
    /// Minimum free KV pages that must remain on `dst_rank` after allocating
    /// missing delta pages.
    pub(crate) min_free_pages_headroom: usize,
    /// Hard ceiling on estimated P2P transfer latency (microseconds).
    pub(crate) max_transfer_us: u64,
    /// Conservative single-rank prefill rate (tokens/ms) used to verify that
    /// P2P hydration is strictly faster than local recomputation.
    pub(crate) prefill_tokens_per_ms: f64,
}

impl Default for WidePeerHydrationPolicy {
    fn default() -> Self {
        Self {
            min_gain_tokens: DEFAULT_WIDE_HYDRATION_MIN_GAIN_TOKENS,
            min_free_pages_headroom: DEFAULT_MIN_FREE_PAGES_PER_PEER,
            max_transfer_us: DEFAULT_WIDE_HYDRATION_MAX_TRANSFER_US,
            prefill_tokens_per_ms: DEFAULT_WIDE_PREFILL_TOKENS_PER_MS,
        }
    }
}

/// Typed rejection reason when a Wide peer hydration candidate is declined by
/// policy (for metrics and receipts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WidePeerHydrationRejection {
    SameRank,
    MissingSnapshotRow,
    InsufficientGain {
        candidate_tokens: usize,
        local_hit_tokens: usize,
        min_gain_tokens: usize,
    },
    InsufficientHeadroom {
        needed_pages: usize,
        free_pages: usize,
        min_headroom: usize,
    },
    ExceedsTransferBudget {
        estimated_us: u64,
        max_transfer_us: u64,
    },
    NotProfitableVsPrefill {
        estimated_transfer_us: u64,
        estimated_prefill_us: u64,
    },
}

/// Outcome of [`plan_wide_peer_hydration`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WidePeerHydrationDecision {
    Hydrate {
        plan: PointToPointTransferPlan,
        hit_blocks: usize,
        hit_tokens: usize,
        saved_tokens: usize,
        estimated_prefill_us: u64,
    },
    Decline(WidePeerHydrationRejection),
}

/// Input describing one live Wide decoding lane to migrate from `src_rank` to
/// `dst_rank`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LiveLaneMigrationInput {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) src_request_slot: usize,
    pub(crate) dst_rank: usize,
    pub(crate) dst_request_slot: usize,
    pub(crate) consumed_tokens: usize,
    /// Immutable whole prefix block digests (`len == consumed_tokens / page_tokens`).
    pub(crate) block_digests: Vec<BlockDigest>,
    /// Physical source KV pages (`len == ceil(consumed_tokens / page_tokens)`).
    pub(crate) page_ids: Vec<u32>,
    /// Copy the 517 KiB `admission_histogram` row only when repetition/frequency/
    /// presence penalties are active on this lane.
    pub(crate) penalties_active: bool,
}

fn validate_geometry(geometry: TransferGeometry) -> Result<()> {
    ensure!(
        geometry.page_tokens > 0 && geometry.page_bytes > 0 && geometry.state_row_bytes > 0,
        "transfer geometry page_tokens, page_bytes, and state_row_bytes must be positive"
    );
    ensure!(
        geometry.peer_bandwidth_gb_s.is_finite() && geometry.peer_bandwidth_gb_s > 0.0,
        "transfer geometry peer_bandwidth_gb_s must be finite and positive"
    );
    Ok(())
}

/// Plan a Wide-mode cross-rank P2P prefix hydration from a peer's parked
/// snapshot checkpoint onto `dst_rank`, gated by gain, KV headroom, latency
/// budget, and strict profitability vs local cold prefill.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_wide_peer_hydration(
    checkpoint: &ParkedCheckpoint,
    src_snapshot_row: Option<usize>,
    dst_rank: usize,
    dst_snapshot_row: usize,
    world_size: usize,
    local_hit_tokens: usize,
    dst_cached_blocks: &BTreeSet<BlockDigest>,
    dst_free_pages: usize,
    geometry: TransferGeometry,
    policy: WidePeerHydrationPolicy,
) -> Result<WidePeerHydrationDecision> {
    plan_wide_peer_hydration_with_source(
        checkpoint,
        src_snapshot_row.map(PeerStateRowSource::StatePoolRow),
        dst_rank,
        dst_snapshot_row,
        world_size,
        local_hit_tokens,
        dst_cached_blocks,
        dst_free_pages,
        geometry,
        policy,
    )
}

/// Like [`plan_wide_peer_hydration`], accepting any [`PeerStateRowSource`]
/// (physical `state_pool` row, virtual device-overflow VA, or virtual pinned
/// host-overflow VA).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_wide_peer_hydration_with_source(
    checkpoint: &ParkedCheckpoint,
    src_snapshot_source: Option<PeerStateRowSource>,
    dst_rank: usize,
    dst_snapshot_row: usize,
    world_size: usize,
    local_hit_tokens: usize,
    dst_cached_blocks: &BTreeSet<BlockDigest>,
    dst_free_pages: usize,
    geometry: TransferGeometry,
    policy: WidePeerHydrationPolicy,
) -> Result<WidePeerHydrationDecision> {
    ensure!(
        world_size >= 2,
        "wide peer hydration requires world_size >= 2, got {world_size}"
    );
    ensure!(
        dst_rank < world_size,
        "dst_rank {dst_rank} outside world_size {world_size}"
    );
    validate_geometry(geometry)?;
    ensure!(
        policy.prefill_tokens_per_ms.is_finite() && policy.prefill_tokens_per_ms > 0.0,
        "prefill_tokens_per_ms must be finite and positive"
    );
    validate_parked_checkpoint(checkpoint, world_size, geometry.page_tokens)?;

    if checkpoint.owner_rank == dst_rank {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::SameRank,
        ));
    }
    let Some(src_source) = src_snapshot_source.filter(|_| checkpoint.has_snapshot_row) else {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::MissingSnapshotRow,
        ));
    };

    let hit_tokens = checkpoint.parked_tokens;
    let saved_tokens = hit_tokens.saturating_sub(local_hit_tokens);
    if saved_tokens < policy.min_gain_tokens || hit_tokens == 0 {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::InsufficientGain {
                candidate_tokens: hit_tokens,
                local_hit_tokens,
                min_gain_tokens: policy.min_gain_tokens,
            },
        ));
    }

    let whole_blocks = checkpoint.block_digests.len();
    let has_trailing_tail_page = checkpoint.page_ids.len() > whole_blocks;
    let has_snapshot_tail = !checkpoint
        .parked_tokens
        .is_multiple_of(geometry.page_tokens);
    let total_pages = checkpoint.page_ids.len();

    let mut cached_binds = Vec::new();
    let mut page_copies = Vec::new();
    for (block_index, &digest) in checkpoint.block_digests.iter().enumerate() {
        if dst_cached_blocks.contains(&digest) {
            cached_binds.push(PointToPointCachedBind {
                block_index,
                block_digest: digest,
            });
        } else {
            page_copies.push(PointToPointPageCopy {
                block_index,
                src_page_id: checkpoint.page_ids[block_index],
                block_digest: Some(digest),
            });
        }
    }
    if has_trailing_tail_page {
        page_copies.push(PointToPointPageCopy {
            block_index: whole_blocks,
            src_page_id: checkpoint.page_ids[whole_blocks],
            block_digest: None,
        });
    }

    // A snapshot checkpoint's partial tail KV page is packed inside its
    // snapshot row, so it is not copied by this point-to-point plan; `restore*`
    // still unpacks it into one freshly leased page on `dst_rank`. Reserve that
    // page in headroom accounting unless `page_ids` already has an explicit
    // trailing tail page that is being copied above.
    let tail_restore_pages = usize::from(has_snapshot_tail && !has_trailing_tail_page);
    let needed_pages = page_copies.len().saturating_add(tail_restore_pages);
    if dst_free_pages < needed_pages.saturating_add(policy.min_free_pages_headroom) {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::InsufficientHeadroom {
                needed_pages,
                free_pages: dst_free_pages,
                min_headroom: policy.min_free_pages_headroom,
            },
        ));
    }

    let kv_bytes = (needed_pages as u64).saturating_mul(geometry.page_bytes as u64);
    let estimated_bytes = kv_bytes.saturating_add(geometry.state_row_bytes as u64);
    let estimated_us = geometry.bytes_to_us(estimated_bytes);
    if estimated_us > policy.max_transfer_us {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::ExceedsTransferBudget {
                estimated_us,
                max_transfer_us: policy.max_transfer_us,
            },
        ));
    }

    let estimated_prefill_us =
        ((saved_tokens as f64 / policy.prefill_tokens_per_ms) * 1_000.0).ceil() as u64;
    if estimated_us >= estimated_prefill_us {
        return Ok(WidePeerHydrationDecision::Decline(
            WidePeerHydrationRejection::NotProfitableVsPrefill {
                estimated_transfer_us: estimated_us,
                estimated_prefill_us,
            },
        ));
    }

    let state_row = match src_source {
        PeerStateRowSource::StatePoolRow(src_row) => PeerStateRowTransfer::SnapshotRow {
            src_row,
            dst_row: dst_snapshot_row,
        },
        PeerStateRowSource::DeviceOverflowVa(src_va) => PeerStateRowTransfer::DeviceOverflowRow {
            src_va,
            dst_row: dst_snapshot_row,
        },
        PeerStateRowSource::HostOverflowVa(src_host_va) => PeerStateRowTransfer::HostOverflowRow {
            src_host_va,
            dst_row: dst_snapshot_row,
        },
    };
    Ok(WidePeerHydrationDecision::Hydrate {
        plan: PointToPointTransferPlan {
            transfer_id: checkpoint.checkpoint_id,
            src_rank: checkpoint.owner_rank,
            dst_rank,
            total_pages,
            cached_binds,
            page_copies,
            state_row,
            histogram: None,
            estimated_bytes,
            estimated_us,
        },
        hit_blocks: whole_blocks,
        hit_tokens,
        saved_tokens,
        estimated_prefill_us,
    })
}

/// Plan a sub-millisecond live Wide decoding lane migration (`src_rank ->
/// dst_rank`), deduplicating immutable whole prefix blocks against
/// `dst_cached_blocks`, copying the trailing mutable partial page when
/// `consumed_tokens % page_tokens != 0`, transferring the live continuation
/// state slot, and gating the 517 KiB histogram copy on `penalties_active`.
pub(crate) fn plan_live_lane_migration(
    input: &LiveLaneMigrationInput,
    world_size: usize,
    dst_cached_blocks: &BTreeSet<BlockDigest>,
    dst_free_pages: usize,
    min_free_pages_headroom: usize,
    geometry: TransferGeometry,
) -> Result<PointToPointTransferPlan> {
    ensure!(
        world_size >= 2,
        "live lane migration requires world_size >= 2, got {world_size}"
    );
    ensure!(
        input.src_rank < world_size && input.dst_rank < world_size,
        "live lane migration ranks ({}, {}) outside world_size {world_size}",
        input.src_rank,
        input.dst_rank
    );
    ensure!(
        input.src_rank != input.dst_rank,
        "live lane migration requires distinct ranks (got rank {})",
        input.src_rank
    );
    validate_geometry(geometry)?;
    ensure!(
        input.consumed_tokens > 0,
        "live lane {} must have consumed_tokens > 0",
        input.lane_id
    );

    let whole_blocks = input.consumed_tokens / geometry.page_tokens;
    let expected_pages = input.consumed_tokens.div_ceil(geometry.page_tokens);
    ensure!(
        input.block_digests.len() == whole_blocks && input.page_ids.len() == expected_pages,
        "live lane {} has inconsistent pages/blocks: consumed={} expected_blocks={} actual_blocks={} expected_pages={} actual_pages={}",
        input.lane_id,
        input.consumed_tokens,
        whole_blocks,
        input.block_digests.len(),
        expected_pages,
        input.page_ids.len()
    );

    let mut cached_binds = Vec::new();
    let mut page_copies = Vec::new();
    for (block_index, &digest) in input.block_digests.iter().enumerate() {
        if dst_cached_blocks.contains(&digest) {
            cached_binds.push(PointToPointCachedBind {
                block_index,
                block_digest: digest,
            });
        } else {
            page_copies.push(PointToPointPageCopy {
                block_index,
                src_page_id: input.page_ids[block_index],
                block_digest: Some(digest),
            });
        }
    }
    if expected_pages > whole_blocks {
        // Trailing partial page is mutable and must never be deduplicated
        // against immutable whole-block `SessionCache` entries.
        page_copies.push(PointToPointPageCopy {
            block_index: whole_blocks,
            src_page_id: input.page_ids[whole_blocks],
            block_digest: None,
        });
    }

    let needed_pages = page_copies.len();
    ensure!(
        dst_free_pages >= needed_pages.saturating_add(min_free_pages_headroom),
        "live lane {} migration to rank {} requires {} pages (+ {} headroom), only {} free",
        input.lane_id,
        input.dst_rank,
        needed_pages,
        min_free_pages_headroom,
        dst_free_pages
    );

    let histogram =
        (input.penalties_active && geometry.histogram_bytes > 0).then_some(PeerHistogramTransfer {
            src_slot: input.src_request_slot,
            dst_slot: input.dst_request_slot,
        });
    let kv_bytes = (needed_pages as u64).saturating_mul(geometry.page_bytes as u64);
    let hist_bytes = if histogram.is_some() {
        geometry.histogram_bytes as u64
    } else {
        0
    };
    let estimated_bytes = kv_bytes
        .saturating_add(geometry.state_row_bytes as u64)
        .saturating_add(hist_bytes);
    let estimated_us = geometry.bytes_to_us(estimated_bytes);

    Ok(PointToPointTransferPlan {
        transfer_id: input.lane_id,
        src_rank: input.src_rank,
        dst_rank: input.dst_rank,
        total_pages: expected_pages,
        cached_binds,
        page_copies,
        state_row: PeerStateRowTransfer::LiveSlot {
            src_request_slot: input.src_request_slot,
            dst_request_slot: input.dst_request_slot,
        },
        histogram,
        estimated_bytes,
        estimated_us,
    })
}

/// Dense 1-bit-per-block page-table staging buffer ensuring every logical block
/// `0..len` is bound exactly once with zero duplicates or gaps.
struct PageTableStage {
    pages: Vec<u32>,
    present: Vec<u64>,
    filled: usize,
}

impl PageTableStage {
    fn new(len: usize) -> Self {
        Self {
            pages: vec![0; len],
            present: vec![0; len.div_ceil(64)],
            filled: 0,
        }
    }

    fn mark_present(&mut self, block_index: usize) -> Result<()> {
        ensure!(
            block_index < self.pages.len(),
            "block_index {block_index} out of range (total_pages={})",
            self.pages.len()
        );
        let word = &mut self.present[block_index >> 6];
        let bit = 1u64 << (block_index & 63);
        ensure!(
            (*word & bit) == 0,
            "duplicate page binding for logical block {block_index}"
        );
        *word |= bit;
        self.filled += 1;
        Ok(())
    }

    fn set(&mut self, block_index: usize, page_id: u32) {
        debug_assert!(block_index < self.pages.len());
        self.pages[block_index] = page_id;
    }

    fn verify_complete(&self) -> Result<()> {
        if self.filled == self.pages.len() {
            return Ok(());
        }
        for (word_idx, &word) in self.present.iter().enumerate() {
            if word != u64::MAX {
                let idx = (word_idx << 6) + (!word).trailing_zeros() as usize;
                if idx < self.pages.len() {
                    bail!(
                        "incomplete point-to-point page table (len={}): missing logical block {idx}",
                        self.pages.len()
                    );
                }
            }
        }
        unreachable!("filled < len implies an unset bit within 0..len")
    }

    fn into_pages(self) -> Vec<u32> {
        debug_assert_eq!(self.filled, self.pages.len());
        self.pages
    }
}

fn rollback_resources<R: PeerMirrorResources>(
    resources: &mut R,
    dst_rank: usize,
    allocated_pages: &[(usize, Option<BlockDigest>, u32)],
    pinned_blocks: &[(usize, BlockDigest, u32)],
) {
    for &(_, _, page_id) in allocated_pages {
        resources.free_page(dst_rank, page_id);
    }
    for &(_, digest, page_id) in pinned_blocks {
        resources.unpin_cached_block(dst_rank, digest, page_id);
    }
}

/// Drain any submitted DMA before releasing destination pages/pins on an error
/// path. If `stream_sync` itself fails, DMA completion is unproven, so rollback
/// is withheld (the caller's pages/pins stay leased) instead of freeing memory
/// that an in-flight copy may still read or write.
fn drain_and_rollback_resources<B: PeerCopyBackend, R: PeerMirrorResources>(
    backend: &B,
    dst_rank: usize,
    dst_stream: u64,
    submitted_any: bool,
    resources: &mut R,
    allocated_pages: &[(usize, Option<BlockDigest>, u32)],
    pinned_blocks: &[(usize, BlockDigest, u32)],
) -> Result<()> {
    if submitted_any {
        backend
            .stream_sync(dst_rank, dst_stream)
            .context("draining destination stream before rollback")?;
    }
    rollback_resources(resources, dst_rank, allocated_pages, pinned_blocks);
    Ok(())
}

/// Execute a validated [`PointToPointTransferPlan`] from `plan.src_rank` to
/// `plan.dst_rank` over `dst_stream`.
///
/// Fail-closed transactional semantics:
/// - Pre-validates ranks, page-table completeness (no duplicates/gaps), and
///   state/histogram VAs before acquiring any pin or page.
/// - Coalesces contiguous `(src_page_id, dst_page_id)` runs per KV plane via
///   [`coalesce_peer_page_copies`].
/// - On any pin, allocation, VA, DMA, or sync/event error, drains `dst_stream`
///   if any copy was submitted and rolls back 100% of acquired pins and
///   allocated pages with zero leaks. If that drain itself fails, rollback is
///   withheld instead of freeing memory under possibly active DMA.
pub(crate) fn execute_point_to_point_transfer<B, R>(
    plan: &PointToPointTransferPlan,
    memory: &PeerMemoryTable,
    dst_stream: u64,
    sync: PeerTransferSync,
    backend: &B,
    resources: &mut R,
) -> Result<PointToPointTransferReceipt>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
{
    let w = memory.world_size();
    ensure!(
        plan.src_rank < w && plan.dst_rank < w,
        "point-to-point transfer {} ranks ({}, {}) outside world_size {w}",
        plan.transfer_id,
        plan.src_rank,
        plan.dst_rank
    );
    ensure!(
        plan.src_rank != plan.dst_rank,
        "point-to-point transfer {} requires distinct ranks (got rank {})",
        plan.transfer_id,
        plan.src_rank
    );

    // Pre-validate logical page-table completeness before touching resources.
    ensure!(
        plan.cached_binds
            .len()
            .saturating_add(plan.page_copies.len())
            == plan.total_pages,
        "point-to-point transfer {} has {} binds + {} copies != total_pages {}",
        plan.transfer_id,
        plan.cached_binds.len(),
        plan.page_copies.len(),
        plan.total_pages
    );
    let mut stage = PageTableStage::new(plan.total_pages);
    for bind in &plan.cached_binds {
        stage.mark_present(bind.block_index)?;
    }
    for copy in &plan.page_copies {
        stage.mark_present(copy.block_index)?;
    }
    stage.verify_complete()?;

    enum ResolvedStateCopy {
        Peer {
            dst_va: u64,
            dst_ctx: u64,
            src_va: u64,
            src_ctx: u64,
            bytes: usize,
        },
        Host {
            dst_va: u64,
            dst_ctx: u64,
            src_host_va: u64,
            bytes: usize,
        },
    }

    // Pre-validate state-row and histogram VAs before acquiring pins/pages.
    let state_copy = match plan.state_row {
        PeerStateRowTransfer::None => None,
        PeerStateRowTransfer::SnapshotRow { src_row, dst_row } => {
            let (src_va, src_ctx, src_bytes) = memory.state_row_va(plan.src_rank, src_row)?;
            let (dst_va, dst_ctx, dst_bytes) = memory.state_row_va(plan.dst_rank, dst_row)?;
            debug_assert_eq!(src_bytes, dst_bytes);
            Some(ResolvedStateCopy::Peer {
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes: dst_bytes,
            })
        }
        PeerStateRowTransfer::DeviceOverflowRow { src_va, dst_row } => {
            ensure!(
                src_va != 0,
                "point-to-point transfer {} device-overflow source VA must be non-zero",
                plan.transfer_id
            );
            let src_ctx = memory
                .rank_memory(plan.src_rank)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "point-to-point transfer {} missing src rank {} peer memory",
                        plan.transfer_id,
                        plan.src_rank
                    )
                })?
                .context;
            let (dst_va, dst_ctx, dst_bytes) = memory.state_row_va(plan.dst_rank, dst_row)?;
            Some(ResolvedStateCopy::Peer {
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes: dst_bytes,
            })
        }
        PeerStateRowTransfer::HostOverflowRow {
            src_host_va,
            dst_row,
        } => {
            ensure!(
                src_host_va != 0,
                "point-to-point transfer {} host-overflow source VA must be non-zero",
                plan.transfer_id
            );
            let (dst_va, dst_ctx, dst_bytes) = memory.state_row_va(plan.dst_rank, dst_row)?;
            Some(ResolvedStateCopy::Host {
                dst_va,
                dst_ctx,
                src_host_va,
                bytes: dst_bytes,
            })
        }
        PeerStateRowTransfer::LiveSlot {
            src_request_slot,
            dst_request_slot,
        } => {
            let (src_va, src_ctx, src_bytes) =
                memory.live_state_row_va(plan.src_rank, src_request_slot)?;
            let (dst_va, dst_ctx, dst_bytes) =
                memory.live_state_row_va(plan.dst_rank, dst_request_slot)?;
            debug_assert_eq!(src_bytes, dst_bytes);
            Some(ResolvedStateCopy::Peer {
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes: dst_bytes,
            })
        }
    };

    let histogram_copy = match plan.histogram {
        None => None,
        Some(hist) => {
            let (src_va, src_ctx, src_bytes) = memory
                .histogram_row_va(plan.src_rank, hist.src_slot)?
                .with_context(|| {
                    format!(
                        "point-to-point transfer {} requests histogram copy without mapped histogram_pool",
                        plan.transfer_id
                    )
                })?;
            let (dst_va, dst_ctx, dst_bytes) = memory
                .histogram_row_va(plan.dst_rank, hist.dst_slot)?
                .with_context(|| {
                    format!(
                        "point-to-point transfer {} requests histogram copy without mapped histogram_pool",
                        plan.transfer_id
                    )
                })?;
            debug_assert_eq!(src_bytes, dst_bytes);
            Some((dst_va, dst_ctx, src_va, src_ctx, dst_bytes))
        }
    };

    // Acquire local cached block pins (rolling back completely on error).
    let mut pinned_blocks = Vec::with_capacity(plan.cached_binds.len());
    for bind in &plan.cached_binds {
        match resources.pin_cached_block(plan.dst_rank, bind.block_digest) {
            Ok(phys_page_id) => {
                stage.set(bind.block_index, phys_page_id);
                pinned_blocks.push((bind.block_index, bind.block_digest, phys_page_id));
            }
            Err(err) => {
                rollback_resources(resources, plan.dst_rank, &[], &pinned_blocks);
                return Err(err).with_context(|| {
                    format!(
                        "pinning cached block {} on rank {} for point-to-point transfer {}",
                        bind.block_index, plan.dst_rank, plan.transfer_id
                    )
                });
            }
        }
    }

    // Allocate destination KV pages for missing blocks / partial tail.
    let mut allocated_pages = Vec::with_capacity(plan.page_copies.len());
    let mut resolved_copies = Vec::with_capacity(plan.page_copies.len());
    for copy in &plan.page_copies {
        match resources.alloc_page(plan.dst_rank) {
            Ok(dst_page_id) => {
                stage.set(copy.block_index, dst_page_id);
                allocated_pages.push((copy.block_index, copy.block_digest, dst_page_id));
                resolved_copies.push(ResolvedPageCopy {
                    lane_id: plan.transfer_id,
                    src_rank: plan.src_rank,
                    dst_rank: plan.dst_rank,
                    block_index: copy.block_index,
                    src_page_id: copy.src_page_id,
                    dst_page_id,
                });
            }
            Err(err) => {
                rollback_resources(resources, plan.dst_rank, &allocated_pages, &pinned_blocks);
                return Err(err).with_context(|| {
                    format!(
                        "allocating page for block {} on rank {} for point-to-point transfer {}",
                        copy.block_index, plan.dst_rank, plan.transfer_id
                    )
                });
            }
        }
    }

    let kv_ops = match coalesce_peer_page_copies(&resolved_copies, memory) {
        Ok(ops) => ops,
        Err(err) => {
            rollback_resources(resources, plan.dst_rank, &allocated_pages, &pinned_blocks);
            return Err(err);
        }
    };

    let mut kv_dma_ops = 0usize;
    let mut kv_dma_bytes = 0u64;
    let mut total_dma_ops = 0usize;
    let mut total_dma_bytes = 0u64;
    let mut submitted_any = false;

    for op in &kv_ops {
        if let Err(err) = backend.copy_peer_async(
            plan.dst_rank,
            dst_stream,
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        ) {
            if let Err(drain_err) = drain_and_rollback_resources(
                backend,
                plan.dst_rank,
                dst_stream,
                submitted_any,
                resources,
                &allocated_pages,
                &pinned_blocks,
            ) {
                return Err(drain_err.context(format!(
                    "point-to-point transfer {} withheld rollback after: {err:#}",
                    plan.transfer_id
                )));
            }
            return Err(err);
        }
        submitted_any = true;
        kv_dma_ops += 1;
        kv_dma_bytes = kv_dma_bytes.saturating_add(op.bytes as u64);
        total_dma_ops += 1;
        total_dma_bytes = total_dma_bytes.saturating_add(op.bytes as u64);
    }

    let mut state_dma_bytes = 0u64;
    if let Some(copy) = state_copy {
        let (copy_res, bytes) = match copy {
            ResolvedStateCopy::Peer {
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes,
            } => (
                backend.copy_peer_async(
                    plan.dst_rank,
                    dst_stream,
                    dst_va,
                    dst_ctx,
                    src_va,
                    src_ctx,
                    bytes,
                ),
                bytes,
            ),
            ResolvedStateCopy::Host {
                dst_va,
                dst_ctx,
                src_host_va,
                bytes,
            } => (
                backend.copy_htod_async(
                    plan.dst_rank,
                    dst_stream,
                    dst_va,
                    dst_ctx,
                    src_host_va,
                    bytes,
                ),
                bytes,
            ),
        };
        if let Err(err) = copy_res {
            if let Err(drain_err) = drain_and_rollback_resources(
                backend,
                plan.dst_rank,
                dst_stream,
                submitted_any,
                resources,
                &allocated_pages,
                &pinned_blocks,
            ) {
                return Err(drain_err.context(format!(
                    "point-to-point transfer {} withheld rollback after: {err:#}",
                    plan.transfer_id
                )));
            }
            return Err(err);
        }
        submitted_any = true;
        state_dma_bytes = bytes as u64;
        total_dma_ops += 1;
        total_dma_bytes = total_dma_bytes.saturating_add(bytes as u64);
    }

    let mut histogram_dma_bytes = 0u64;
    if let Some((dst_va, dst_ctx, src_va, src_ctx, bytes)) = histogram_copy {
        if let Err(err) = backend.copy_peer_async(
            plan.dst_rank,
            dst_stream,
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            bytes,
        ) {
            if let Err(drain_err) = drain_and_rollback_resources(
                backend,
                plan.dst_rank,
                dst_stream,
                submitted_any,
                resources,
                &allocated_pages,
                &pinned_blocks,
            ) {
                return Err(drain_err.context(format!(
                    "point-to-point transfer {} withheld rollback after: {err:#}",
                    plan.transfer_id
                )));
            }
            return Err(err);
        }
        submitted_any = true;
        histogram_dma_bytes = bytes as u64;
        total_dma_ops += 1;
        total_dma_bytes = total_dma_bytes.saturating_add(bytes as u64);
    }

    let sync_result = match sync {
        PeerTransferSync::StreamSync => backend.stream_sync(plan.dst_rank, dst_stream),
        PeerTransferSync::RecordEvent(event) => {
            backend.event_record(plan.dst_rank, event, dst_stream)
        }
    };
    if let Err(err) = sync_result {
        if let Err(drain_err) = drain_and_rollback_resources(
            backend,
            plan.dst_rank,
            dst_stream,
            submitted_any,
            resources,
            &allocated_pages,
            &pinned_blocks,
        ) {
            return Err(drain_err.context(format!(
                "point-to-point transfer {} withheld rollback after: {err:#}",
                plan.transfer_id
            )));
        }
        return Err(err);
    }

    Ok(PointToPointTransferReceipt {
        transfer_id: plan.transfer_id,
        src_rank: plan.src_rank,
        dst_rank: plan.dst_rank,
        dst_page_table: stage.into_pages(),
        pinned_blocks,
        allocated_pages,
        kv_dma_ops,
        kv_dma_bytes,
        state_dma_bytes,
        histogram_dma_bytes,
        total_dma_ops,
        total_dma_bytes,
        sync,
    })
}

/// RAII guard for an asynchronous (`PeerTransferSync::RecordEvent`) Wide-mode
/// cross-rank BAR1 P2P hydration whose GPU completion event has been recorded
/// but not yet awaited.
///
/// Guarantees:
/// - The [`WidePeerHydrationPin`] stays held until either [`Self::complete`]
///   (after the GPU event signals) or [`Self::abort`] / [`Drop`].
/// - Committed hit / byte / page telemetry is recorded ONLY when
///   [`Self::complete`] runs; dropping without calling [`Self::complete`] (e.g.,
///   on a late GPU event sync failure) automatically records a rollback and
///   releases the pin without miscounting an uncommitted hit.
#[must_use]
pub(crate) struct AsyncWidePeerHydrationInFlight {
    dm: std::sync::Arc<DualModeWorldState>,
    receipt: Option<PointToPointTransferReceipt>,
    hit_tokens: usize,
    saved_tokens: usize,
    pin: Option<WidePeerHydrationPin>,
    settled: bool,
}

impl AsyncWidePeerHydrationInFlight {
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn receipt(&self) -> &PointToPointTransferReceipt {
        self.receipt
            .as_ref()
            .expect("AsyncWidePeerHydrationInFlight receipt present until settled")
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn pin(&self) -> &WidePeerHydrationPin {
        self.pin
            .as_ref()
            .expect("AsyncWidePeerHydrationInFlight pin present until settled")
    }

    /// Call once the recorded GPU completion event has signaled: commits hit
    /// and byte telemetry, releases the owner-rank reader pin, and returns the
    /// transfer receipt.
    pub(crate) fn complete(mut self) -> PointToPointTransferReceipt {
        self.settled = true;
        let receipt = self
            .receipt
            .take()
            .expect("AsyncWidePeerHydrationInFlight receipt present before complete");
        self.dm
            .record_wide_peer_hydration_commit(&receipt, self.hit_tokens, self.saved_tokens);
        if let Some(pin) = self.pin.take() {
            pin.release();
        }
        receipt
    }

    /// Abort an in-flight async transfer (e.g., if `event_sync` failed): records
    /// a rollback without incrementing committed hit telemetry and releases the
    /// owner-rank reader pin.
    pub(crate) fn abort(mut self) {
        self.abort_inner();
    }

    fn abort_inner(&mut self) {
        if !self.settled {
            self.settled = true;
            self.dm.record_wide_peer_hydration_rollback();
            if let Some(pin) = self.pin.take() {
                pin.release();
            }
        }
    }
}

impl Drop for AsyncWidePeerHydrationInFlight {
    fn drop(&mut self) {
        self.abort_inner();
    }
}

/// Outcome of [`execute_pinned_wide_peer_hydration`] enforcing at the type level
/// that the owner-rank P2P reader pin stays held until GPU DMA completion and
/// that hit telemetry commits only after completion:
///
/// - For [`PeerTransferSync::StreamSync`], the GPU stream has already synced
///   before returning [`WidePeerHydrationOutcome::Completed`], so commit
///   telemetry has been recorded and the [`WidePeerHydrationPin`] has been
///   released safely.
/// - For [`PeerTransferSync::RecordEvent`], DMA may still be in flight on the
///   GPU, so [`WidePeerHydrationOutcome::AsyncInFlight`] returns an
///   [`AsyncWidePeerHydrationInFlight`] guard holding the pin until the caller
///   calls [`AsyncWidePeerHydrationInFlight::complete`] or aborts.
pub(crate) enum WidePeerHydrationOutcome {
    Completed(PointToPointTransferReceipt),
    AsyncInFlight(AsyncWidePeerHydrationInFlight),
}

/// Execute a reader-pinned Wide-mode cross-rank P2P prefix hydration obtained
/// from [`DualModeWorldState::acquire_wide_peer_hydration`].
///
/// Guarantees:
/// 1. The [`WidePeerHydrationPin`] remains held across every queued BAR1 P2P
///    copy AND across `stream_sync` / `event_record`, so `src_rank` can never
///    evict or overwrite the source pages or snapshot row mid-DMA.
/// 2. On any error, `execute_point_to_point_transfer` rolls back all
///    destination pages/pins, rollback telemetry is recorded on `dm`, and the
///    RAII pin drops cleanly.
/// 3. On `StreamSync` success, commit telemetry is recorded on `dm` and the pin
///    is released immediately. On `RecordEvent` success, `async_in_flight_submitted`
///    is incremented and commit/rollback telemetry defers until the caller
///    settles [`AsyncWidePeerHydrationInFlight`].
pub(crate) fn execute_pinned_wide_peer_hydration<B, R>(
    dm: &DualModeWorldState,
    pinned: PinnedWidePeerHydration,
    memory: &PeerMemoryTable,
    dst_stream: u64,
    sync: PeerTransferSync,
    backend: &B,
    resources: &mut R,
) -> Result<WidePeerHydrationOutcome>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
{
    let PinnedWidePeerHydration {
        pin,
        plan,
        hit_tokens,
        saved_tokens,
        ..
    } = pinned;
    let receipt = match execute_point_to_point_transfer(
        &plan, memory, dst_stream, sync, backend, resources,
    ) {
        Ok(receipt) => receipt,
        Err(err) => {
            dm.record_wide_peer_hydration_rollback();
            drop(pin);
            return Err(err);
        }
    };
    match sync {
        PeerTransferSync::StreamSync => {
            dm.record_wide_peer_hydration_commit(&receipt, hit_tokens, saved_tokens);
            pin.release();
            Ok(WidePeerHydrationOutcome::Completed(receipt))
        }
        PeerTransferSync::RecordEvent(_) => {
            dm.record_wide_peer_hydration_async_submitted();
            let dm_arc = pin.dm_arc();
            Ok(WidePeerHydrationOutcome::AsyncInFlight(
                AsyncWidePeerHydrationInFlight {
                    dm: dm_arc,
                    receipt: Some(receipt),
                    hit_tokens,
                    saved_tokens,
                    pin: Some(pin),
                    settled: false,
                },
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use anyhow::{bail, Result};

    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{ParkedCheckpoint, TransferGeometry};
    use crate::session::KvPlane;
    use crate::session_cache::BlockDigest;

    use super::*;

    fn digest(seed: u64) -> BlockDigest {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&seed.to_le_bytes());
        bytes[8..16].copy_from_slice(&(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_le_bytes());
        bytes
    }

    fn synthetic_memory(
        world: usize,
        pages: u64,
        state_rows: usize,
        with_hist: bool,
    ) -> PeerMemoryTable {
        // 8 heterogeneous MLA planes (4 latent + 4 index), scaled for fast CPU tests.
        let plane_widths = [1024u64, 256, 1024, 256, 1024, 256, 1024, 256];
        let mut ranks = Vec::with_capacity(world);
        for r in 0..world {
            let rank_base = ((r as u64) + 1) << 36;
            let mut cursor = rank_base;
            let mut kv_planes = Vec::with_capacity(plane_widths.len());
            for &pw in &plane_widths {
                kv_planes.push(KvPlane {
                    va: cursor,
                    pages,
                    page_bytes: pw,
                    ..Default::default()
                });
                cursor += pages * pw + 4096;
            }
            let state_pool = PeerRowPool {
                base_va: cursor,
                row_stride: 4096,
                rows: state_rows,
            };
            cursor += (state_rows as u64) * 4096 + 4096;
            let histogram_pool = with_hist.then_some(PeerRowPool {
                base_va: cursor,
                row_stride: 1024,
                rows: state_rows,
            });
            ranks.push(PeerRankMemory {
                rank: r,
                context: 0x1000 + r as u64,
                kv_planes,
                state_pool,
                state_block_rows: 1,
                histogram_pool,
            });
        }
        PeerMemoryTable::new(ranks).expect("valid synthetic 4-rank peer memory")
    }

    fn fill_page(
        backend: &MockVramPeerBackend,
        memory: &PeerMemoryTable,
        rank: usize,
        page_id: u32,
        tag: u8,
    ) {
        for plane in 0..memory.plane_count() {
            let (va, ctx, bytes) = memory.kv_run_va(rank, plane, page_id, 1).unwrap();
            let payload: Vec<u8> = (0..bytes)
                .map(|i| {
                    tag.wrapping_add((plane as u8).wrapping_mul(17))
                        .wrapping_add(i as u8)
                })
                .collect();
            backend.write_bytes(ctx, va, &payload);
        }
    }

    fn read_page(
        backend: &MockVramPeerBackend,
        memory: &PeerMemoryTable,
        rank: usize,
        page_id: u32,
    ) -> Vec<Vec<u8>> {
        (0..memory.plane_count())
            .map(|plane| {
                let (va, ctx, bytes) = memory.kv_run_va(rank, plane, page_id, 1).unwrap();
                backend.read_bytes(ctx, va, bytes)
            })
            .collect()
    }

    struct MockResources {
        cached: BTreeMap<(usize, BlockDigest), u32>,
        pinned: BTreeMap<(usize, BlockDigest, u32), usize>,
        free_pages: Vec<Vec<u32>>,
        allocated: BTreeSet<(usize, u32)>,
        fail_pin_at: Option<usize>,
        fail_alloc_at: Option<usize>,
        pin_calls: usize,
        alloc_calls: usize,
    }

    impl MockResources {
        fn new(world: usize, start_page: u32, count: u32) -> Self {
            let free_pages = (0..world)
                .map(|_| (start_page..start_page + count).rev().collect())
                .collect();
            Self {
                cached: BTreeMap::new(),
                pinned: BTreeMap::new(),
                free_pages,
                allocated: BTreeSet::new(),
                fail_pin_at: None,
                fail_alloc_at: None,
                pin_calls: 0,
                alloc_calls: 0,
            }
        }

        fn insert_cached(&mut self, rank: usize, digest: BlockDigest, page_id: u32) {
            self.cached.insert((rank, digest), page_id);
        }

        fn active_pins(&self) -> usize {
            self.pinned.values().sum()
        }

        fn active_allocs(&self) -> usize {
            self.allocated.len()
        }
    }

    impl PeerMirrorResources for MockResources {
        fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
            self.pin_calls += 1;
            if self.fail_pin_at == Some(self.pin_calls) {
                bail!("injected pin failure at call {}", self.pin_calls);
            }
            let &page_id = self
                .cached
                .get(&(rank, digest))
                .ok_or_else(|| anyhow::anyhow!("cached block missing on rank {rank}"))?;
            *self.pinned.entry((rank, digest, page_id)).or_insert(0) += 1;
            Ok(page_id)
        }

        fn unpin_cached_block(&mut self, rank: usize, digest: BlockDigest, phys_page_id: u32) {
            let entry = self
                .pinned
                .get_mut(&(rank, digest, phys_page_id))
                .expect("unpin must match an active pin");
            *entry -= 1;
            if *entry == 0 {
                self.pinned.remove(&(rank, digest, phys_page_id));
            }
        }

        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            self.alloc_calls += 1;
            if self.fail_alloc_at == Some(self.alloc_calls) {
                bail!("injected alloc failure at call {}", self.alloc_calls);
            }
            let page_id = self.free_pages[rank]
                .pop()
                .ok_or_else(|| anyhow::anyhow!("rank {rank} out of free pages"))?;
            assert!(self.allocated.insert((rank, page_id)));
            Ok(page_id)
        }

        fn free_page(&mut self, rank: usize, phys_page_id: u32) {
            assert!(
                self.allocated.remove(&(rank, phys_page_id)),
                "free_page called for unallocated ({rank}, {phys_page_id})"
            );
            self.free_pages[rank].push(phys_page_id);
        }
    }

    struct InstrumentedBackend {
        inner: MockVramPeerBackend,
        fail_copy_at: Option<usize>,
        fail_event_record: bool,
        fail_stream_sync: bool,
        copy_calls: AtomicUsize,
        sync_calls: AtomicUsize,
        recorded_events: Mutex<Vec<(usize, u64, u64)>>,
    }

    impl InstrumentedBackend {
        fn new(memory: &PeerMemoryTable) -> Self {
            Self {
                inner: MockVramPeerBackend::from_memory(memory),
                fail_copy_at: None,
                fail_event_record: false,
                fail_stream_sync: false,
                copy_calls: AtomicUsize::new(0),
                sync_calls: AtomicUsize::new(0),
                recorded_events: Mutex::new(Vec::new()),
            }
        }
    }

    impl PeerCopyBackend for InstrumentedBackend {
        fn copy_peer_async(
            &self,
            dst_rank: usize,
            stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_va: u64,
            src_ctx: u64,
            bytes: usize,
        ) -> Result<()> {
            let n = self.copy_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_copy_at == Some(n) {
                bail!("injected copy_peer_async failure at op {n}");
            }
            self.inner
                .copy_peer_async(dst_rank, stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
        }

        fn copy_dtod_async(
            &self,
            rank: usize,
            stream: u64,
            dst_va: u64,
            src_va: u64,
            bytes: usize,
        ) -> Result<()> {
            self.inner
                .copy_dtod_async(rank, stream, dst_va, src_va, bytes)
        }

        fn copy_htod_async(
            &self,
            dst_rank: usize,
            stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_host_va: u64,
            bytes: usize,
        ) -> Result<()> {
            let n = self.copy_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_copy_at == Some(n) {
                bail!("injected copy_htod_async failure at op {n}");
            }
            self.inner
                .copy_htod_async(dst_rank, stream, dst_va, dst_ctx, src_host_va, bytes)
        }

        fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
            self.sync_calls.fetch_add(1, Ordering::Relaxed);
            if self.fail_stream_sync {
                bail!("injected stream_sync failure");
            }
            self.inner.stream_sync(rank, stream)
        }

        fn event_record(&self, rank: usize, event: u64, stream: u64) -> Result<()> {
            if self.fail_event_record {
                bail!("injected event_record failure");
            }
            self.recorded_events
                .lock()
                .unwrap()
                .push((rank, event, stream));
            self.inner.event_record(rank, event, stream)
        }

        fn stream_wait_event(&self, rank: usize, stream: u64, event: u64) -> Result<()> {
            self.inner.stream_wait_event(rank, stream, event)
        }
    }

    #[test]
    fn wide_peer_hydration_coalesces_delta_pages_and_copies_snapshot_bit_exact() {
        let memory = synthetic_memory(4, 64, 16, true);
        let backend = InstrumentedBackend::new(&memory);
        let geom = memory.transfer_geometry(128);

        // Source checkpoint on rank 1 with 8 whole blocks (1,024 tokens) + partial tail
        // packed inside snapshot_row = 5.
        let blocks: Vec<BlockDigest> = (0..8).map(|i| digest(100 + i)).collect();
        let src_pages: Vec<u32> = (10..18).collect();
        for (i, &p) in src_pages.iter().enumerate() {
            fill_page(&backend.inner, &memory, 1, p, (i as u8) + 1);
        }
        let (src_state_va, src_state_ctx, state_bytes) = memory.state_row_va(1, 5).unwrap();
        let state_payload: Vec<u8> = (0..state_bytes)
            .map(|i| (i.wrapping_mul(37)) as u8)
            .collect();
        backend
            .inner
            .write_bytes(src_state_ctx, src_state_va, &state_payload);

        // Destination rank 3 already caches blocks 0 and 1 locally at pages 2 and 3.
        let mut resources = MockResources::new(4, 30, 20);
        let mut dst_cached = BTreeSet::new();
        for (b, &block_digest) in blocks.iter().enumerate().take(2) {
            let local_page = (2 + b) as u32;
            fill_page(&backend.inner, &memory, 3, local_page, (b as u8) + 1);
            resources.insert_cached(3, block_digest, local_page);
            dst_cached.insert(block_digest);
        }

        let cp = ParkedCheckpoint {
            checkpoint_id: 42,
            owner_rank: 1,
            parked_tokens: 8 * 128 + 37,
            block_digests: blocks.clone(),
            tail_tokens: vec![7; 37],
            page_ids: src_pages.clone(),
            has_snapshot_row: true,
        };

        let decision = plan_wide_peer_hydration(
            &cp,
            Some(5),
            3,
            9,
            4,
            256,
            &dst_cached,
            512,
            geom,
            WidePeerHydrationPolicy::default(),
        )
        .unwrap();

        let WidePeerHydrationDecision::Hydrate {
            plan,
            hit_blocks,
            hit_tokens,
            saved_tokens,
            ..
        } = decision
        else {
            panic!("expected Hydrate decision, got {decision:?}");
        };
        assert_eq!(hit_blocks, 8);
        assert_eq!(hit_tokens, 8 * 128 + 37);
        assert_eq!(saved_tokens, 6 * 128 + 37);
        assert_eq!(plan.cached_blocks(), 2);
        assert_eq!(plan.copied_pages(), 6);
        assert!(plan.histogram.is_none());

        let receipt = execute_point_to_point_transfer(
            &plan,
            &memory,
            0x9003,
            PeerTransferSync::StreamSync,
            &backend,
            &mut resources,
        )
        .unwrap();

        // 6 contiguous pages (12..18 -> 30..36) coalesce into exactly 8 KV plane ops + 1 state op!
        assert_eq!(receipt.kv_dma_ops, memory.plane_count());
        assert_eq!(receipt.total_dma_ops, memory.plane_count() + 1);
        assert_eq!(receipt.kv_dma_bytes, (6 * memory.total_page_bytes()) as u64);
        assert_eq!(receipt.state_dma_bytes, state_bytes as u64);
        assert_eq!(receipt.histogram_dma_bytes, 0);
        assert_eq!(backend.sync_calls.load(Ordering::Relaxed), 1);
        assert_eq!(receipt.dst_page_table.len(), 8);
        assert_eq!(&receipt.dst_page_table[0..2], &[2, 3]);
        assert_eq!(resources.active_pins(), 2);
        assert_eq!(resources.active_allocs(), 6);

        // Verify bit-exact 8-plane KV equality for every block and state row.
        for (block_idx, (&src_page, &dst_page)) in src_pages
            .iter()
            .zip(receipt.dst_page_table.iter())
            .enumerate()
        {
            let expected = read_page(&backend.inner, &memory, 1, src_page);
            let actual = read_page(&backend.inner, &memory, 3, dst_page);
            assert_eq!(actual, expected, "KV mismatch on block {block_idx}");
        }
        let (dst_state_va, dst_state_ctx, _) = memory.state_row_va(3, 9).unwrap();
        assert_eq!(
            backend
                .inner
                .read_bytes(dst_state_ctx, dst_state_va, state_bytes),
            state_payload
        );
    }

    #[test]
    fn wide_peer_hydration_headroom_counts_snapshot_tail_restore_page() {
        let geom = TransferGeometry {
            page_tokens: 128,
            ..TransferGeometry::default()
        };
        let blocks: Vec<BlockDigest> = (0..6).map(digest).collect();
        let cp = ParkedCheckpoint {
            checkpoint_id: 11,
            owner_rank: 0,
            parked_tokens: 6 * 128 + 37,
            block_digests: blocks,
            tail_tokens: (0..37).map(|i| 1_000 + i).collect(),
            page_ids: (0..6).collect(),
            has_snapshot_row: true,
        };
        let empty = BTreeSet::new();
        let policy = WidePeerHydrationPolicy {
            min_free_pages_headroom: 0,
            ..WidePeerHydrationPolicy::default()
        };

        // Six whole pages are DMA-copied, and `restore*` needs one additional
        // fresh page to unpack the 37-token snapshot tail. Six free pages must
        // therefore decline as insufficient headroom rather than report only
        // the six copied pages.
        assert_eq!(
            plan_wide_peer_hydration(&cp, Some(2), 1, 3, 4, 0, &empty, 6, geom, policy,).unwrap(),
            WidePeerHydrationDecision::Decline(WidePeerHydrationRejection::InsufficientHeadroom {
                needed_pages: 7,
                free_pages: 6,
                min_headroom: 0,
            })
        );

        let WidePeerHydrationDecision::Hydrate { plan, .. } =
            plan_wide_peer_hydration(&cp, Some(2), 1, 3, 4, 0, &empty, 7, geom, policy).unwrap()
        else {
            panic!("7 free pages must cover 6 whole-page copies plus the snapshot tail page");
        };
        assert_eq!(plan.copied_pages(), 6);
        assert_eq!(plan.total_pages, 6);
        assert_eq!(
            plan.state_row,
            PeerStateRowTransfer::SnapshotRow {
                src_row: 2,
                dst_row: 3,
            }
        );

        // Page-aligned checkpoints have no snapshot tail page to unpack.
        let aligned = ParkedCheckpoint {
            parked_tokens: 6 * 128,
            tail_tokens: Vec::new(),
            ..cp.clone()
        };
        assert!(matches!(
            plan_wide_peer_hydration(&aligned, Some(2), 1, 3, 4, 0, &empty, 6, geom, policy,)
                .unwrap(),
            WidePeerHydrationDecision::Hydrate { .. }
        ));
    }

    #[test]
    fn wide_peer_hydration_accepts_million_token_prefix_above_legacy_25ms_ceiling() {
        let geom = TransferGeometry::dsv41_gen4_measured();
        let tokens = 1_048_576usize;
        let pages = tokens / geom.page_tokens;
        assert_eq!(pages, 8_192);
        let blocks: Vec<BlockDigest> = (0..pages as u64).map(digest).collect();
        let cp = ParkedCheckpoint {
            checkpoint_id: 0x1_000_000,
            owner_rank: 0,
            parked_tokens: tokens,
            block_digests: blocks,
            tail_tokens: Vec::new(),
            page_ids: (0..pages as u32).collect(),
            has_snapshot_row: true,
        };
        let empty = BTreeSet::new();
        let free_pages = pages + WidePeerHydrationPolicy::default().min_free_pages_headroom;

        // Regression proof: the legacy 25 ms ceiling refused this exact 1M
        // shared prefix despite a ~65 s conservative local prefill cost.
        let legacy = WidePeerHydrationPolicy {
            max_transfer_us: 25_000,
            ..WidePeerHydrationPolicy::default()
        };
        let legacy_decision =
            plan_wide_peer_hydration(&cp, Some(2), 2, 3, 4, 0, &empty, free_pages, geom, legacy)
                .unwrap();
        let (estimated_us, max_transfer_us) = match legacy_decision {
            WidePeerHydrationDecision::Decline(
                WidePeerHydrationRejection::ExceedsTransferBudget {
                    estimated_us,
                    max_transfer_us,
                },
            ) => (estimated_us, max_transfer_us),
            other => {
                panic!("legacy 25 ms policy must decline a 1M-token Gen4 transfer: {other:?}")
            }
        };
        assert!(estimated_us > 25_000, "estimated_us={estimated_us}");
        assert_eq!(max_transfer_us, 25_000);

        // Default policy accepts the same transfer: the profitability gate
        // (P2P vs local prefill) and headroom gate still pass, while the hard
        // ceiling is now above the measured 1M transfer cost.
        let WidePeerHydrationDecision::Hydrate {
            plan,
            hit_tokens,
            saved_tokens,
            estimated_prefill_us,
            ..
        } = plan_wide_peer_hydration(
            &cp,
            Some(2),
            2,
            3,
            4,
            0,
            &empty,
            free_pages,
            geom,
            WidePeerHydrationPolicy::default(),
        )
        .unwrap()
        else {
            panic!("default policy must hydrate a profitable 1M shared prefix");
        };
        assert_eq!(hit_tokens, tokens);
        assert_eq!(saved_tokens, tokens);
        assert_eq!(plan.page_copies.len(), pages);
        assert!(plan.estimated_us > 25_000);
        assert!(plan.estimated_us <= DEFAULT_WIDE_HYDRATION_MAX_TRANSFER_US);
        assert!(plan.estimated_us < estimated_prefill_us);

        // Profitability alone would still admit a slow peer at ~234 ms.
        for (gb_s, accept) in [(24.7, true), (4.0, false)] {
            let decision = plan_wide_peer_hydration(
                &cp,
                Some(2),
                2,
                3,
                4,
                0,
                &empty,
                free_pages,
                TransferGeometry {
                    peer_bandwidth_gb_s: gb_s,
                    ..geom
                },
                WidePeerHydrationPolicy::default(),
            )
            .unwrap();
            if accept {
                assert!(matches!(
                    decision,
                    WidePeerHydrationDecision::Hydrate { .. }
                ));
            } else {
                assert!(matches!(
                    decision,
                    WidePeerHydrationDecision::Decline(
                        WidePeerHydrationRejection::ExceedsTransferBudget { .. }
                    )
                ));
            }
        }

        // The explicit policy cap is still honored fail-closed.
        assert!(matches!(
            plan_wide_peer_hydration(
                &cp,
                Some(2),
                2,
                3,
                4,
                0,
                &empty,
                free_pages,
                geom,
                WidePeerHydrationPolicy {
                    max_transfer_us: plan.estimated_us.saturating_sub(1),
                    ..WidePeerHydrationPolicy::default()
                },
            )
            .unwrap(),
            WidePeerHydrationDecision::Decline(
                WidePeerHydrationRejection::ExceedsTransferBudget { .. }
            )
        ));
    }

    #[test]
    fn wide_peer_hydration_policy_declines_unprofitable_or_tight_headroom_candidates() {
        let geom = TransferGeometry::dsv41_gen4_measured();
        let blocks: Vec<BlockDigest> = (0..6).map(digest).collect();
        let cp = ParkedCheckpoint {
            checkpoint_id: 7,
            owner_rank: 0,
            parked_tokens: 6 * 128,
            block_digests: blocks,
            tail_tokens: Vec::new(),
            page_ids: (0..6).collect(),
            has_snapshot_row: true,
        };
        let empty = BTreeSet::new();

        // Same rank rejected.
        assert_eq!(
            plan_wide_peer_hydration(
                &cp,
                Some(2),
                0,
                3,
                4,
                0,
                &empty,
                512,
                geom,
                WidePeerHydrationPolicy::default(),
            )
            .unwrap(),
            WidePeerHydrationDecision::Decline(WidePeerHydrationRejection::SameRank)
        );

        // Missing snapshot row rejected.
        assert_eq!(
            plan_wide_peer_hydration(
                &cp,
                None,
                2,
                3,
                4,
                0,
                &empty,
                512,
                geom,
                WidePeerHydrationPolicy::default(),
            )
            .unwrap(),
            WidePeerHydrationDecision::Decline(WidePeerHydrationRejection::MissingSnapshotRow)
        );

        // Insufficient gain rejected (local_hit=384, candidate=768 -> gain=384 < 512).
        assert_eq!(
            plan_wide_peer_hydration(
                &cp,
                Some(2),
                2,
                3,
                4,
                384,
                &empty,
                512,
                geom,
                WidePeerHydrationPolicy::default(),
            )
            .unwrap(),
            WidePeerHydrationDecision::Decline(WidePeerHydrationRejection::InsufficientGain {
                candidate_tokens: 768,
                local_hit_tokens: 384,
                min_gain_tokens: 512,
            })
        );

        // Tight KV headroom rejected (needs 6 + 64 = 70 free pages).
        assert_eq!(
            plan_wide_peer_hydration(
                &cp,
                Some(2),
                2,
                3,
                4,
                0,
                &empty,
                69,
                geom,
                WidePeerHydrationPolicy::default(),
            )
            .unwrap(),
            WidePeerHydrationDecision::Decline(WidePeerHydrationRejection::InsufficientHeadroom {
                needed_pages: 6,
                free_pages: 69,
                min_headroom: 64,
            })
        );

        // Exceeds transfer latency ceiling rejected.
        let tight_budget = WidePeerHydrationPolicy {
            max_transfer_us: 10,
            ..WidePeerHydrationPolicy::default()
        };
        assert!(matches!(
            plan_wide_peer_hydration(&cp, Some(2), 2, 3, 4, 0, &empty, 512, geom, tight_budget)
                .unwrap(),
            WidePeerHydrationDecision::Decline(
                WidePeerHydrationRejection::ExceedsTransferBudget { .. }
            )
        ));

        // Unprofitable vs prefill rejected when prefill rate is absurdly fast.
        let fast_prefill = WidePeerHydrationPolicy {
            prefill_tokens_per_ms: 100_000.0,
            ..WidePeerHydrationPolicy::default()
        };
        assert!(matches!(
            plan_wide_peer_hydration(&cp, Some(2), 2, 3, 4, 0, &empty, 512, geom, fast_prefill)
                .unwrap(),
            WidePeerHydrationDecision::Decline(
                WidePeerHydrationRejection::NotProfitableVsPrefill { .. }
            )
        ));
    }

    #[test]
    fn live_lane_migration_copies_tail_and_live_slot_and_gates_histogram_with_zero_host_sync() {
        let memory = synthetic_memory(4, 64, 16, true);
        let backend = InstrumentedBackend::new(&memory);
        let geom = memory.transfer_geometry(128);

        // Live lane on rank 2 slot 3 with 3 whole blocks + 45 tail tokens (4 pages total).
        let blocks: Vec<BlockDigest> = (0..3).map(|i| digest(500 + i)).collect();
        let src_pages = vec![4, 5, 6, 9];
        for (i, &p) in src_pages.iter().enumerate() {
            fill_page(&backend.inner, &memory, 2, p, 40 + i as u8);
        }
        // Populate live continuation state at live_state_row_va(rank=2, request_slot=3).
        let (src_live_va, src_live_ctx, live_bytes) = memory.live_state_row_va(2, 3).unwrap();
        let live_state: Vec<u8> = (0..live_bytes).map(|i| (i ^ 0x5a) as u8).collect();
        backend
            .inner
            .write_bytes(src_live_ctx, src_live_va, &live_state);
        // Populate histogram at slot 3.
        let (src_hist_va, src_hist_ctx, hist_bytes) =
            memory.histogram_row_va(2, 3).unwrap().unwrap();
        let hist_payload: Vec<u8> = (0..hist_bytes)
            .map(|i| (i.wrapping_mul(13)) as u8)
            .collect();
        backend
            .inner
            .write_bytes(src_hist_ctx, src_hist_va, &hist_payload);

        // Rank 0 caches block 0 locally; blocks 1, 2 and partial tail block 3 must copy.
        let mut resources = MockResources::new(4, 20, 20);
        fill_page(&backend.inner, &memory, 0, 1, 40);
        resources.insert_cached(0, blocks[0], 1);
        let mut dst_cached = BTreeSet::new();
        dst_cached.insert(blocks[0]);

        // 1. Penalty-free migration elides the 517 KiB histogram DMA and uses RecordEvent (0 syncs).
        let input_no_pen = LiveLaneMigrationInput {
            lane_id: 99,
            src_rank: 2,
            src_request_slot: 3,
            dst_rank: 0,
            dst_request_slot: 7,
            consumed_tokens: 3 * 128 + 45,
            block_digests: blocks.clone(),
            page_ids: src_pages.clone(),
            penalties_active: false,
        };
        let plan_no_pen =
            plan_live_lane_migration(&input_no_pen, 4, &dst_cached, 256, 64, geom).unwrap();
        assert!(plan_no_pen.histogram.is_none());
        assert_eq!(plan_no_pen.cached_blocks(), 1);
        assert_eq!(plan_no_pen.copied_pages(), 3);
        assert_eq!(plan_no_pen.page_copies[2].block_digest, None);

        let receipt = execute_point_to_point_transfer(
            &plan_no_pen,
            &memory,
            0x7000,
            PeerTransferSync::RecordEvent(0xeeee),
            &backend,
            &mut resources,
        )
        .unwrap();
        assert_eq!(receipt.histogram_dma_bytes, 0);
        assert_eq!(receipt.state_dma_bytes, live_bytes as u64);
        assert_eq!(backend.sync_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            *backend.recorded_events.lock().unwrap(),
            vec![(0, 0xeeee, 0x7000)]
        );
        // Verify all 4 pages (including mutable partial tail page) and live state slot.
        for (&src_page, &dst_page) in src_pages.iter().zip(receipt.dst_page_table.iter()) {
            assert_eq!(
                read_page(&backend.inner, &memory, 0, dst_page),
                read_page(&backend.inner, &memory, 2, src_page)
            );
        }
        let (dst_live_va, dst_live_ctx, _) = memory.live_state_row_va(0, 7).unwrap();
        assert_eq!(
            backend
                .inner
                .read_bytes(dst_live_ctx, dst_live_va, live_bytes),
            live_state
        );
        // Sentinel row 0 on rank 0 remains untouched zeros.
        let (sentinel_va, sentinel_ctx, _) = memory.state_row_va(0, 0).unwrap();
        assert!(backend
            .inner
            .read_bytes(sentinel_ctx, sentinel_va, live_bytes)
            .iter()
            .all(|&b| b == 0));

        // 2. Penalty-active migration copies the histogram row bit-exact.
        let input_pen = LiveLaneMigrationInput {
            dst_request_slot: 8,
            penalties_active: true,
            ..input_no_pen
        };
        let plan_pen = plan_live_lane_migration(&input_pen, 4, &dst_cached, 256, 64, geom).unwrap();
        assert_eq!(
            plan_pen.histogram,
            Some(PeerHistogramTransfer {
                src_slot: 3,
                dst_slot: 8,
            })
        );
        let receipt_pen = execute_point_to_point_transfer(
            &plan_pen,
            &memory,
            0x7000,
            PeerTransferSync::StreamSync,
            &backend,
            &mut resources,
        )
        .unwrap();
        assert_eq!(receipt_pen.histogram_dma_bytes, hist_bytes as u64);
        let (dst_hist_va, dst_hist_ctx, _) = memory.histogram_row_va(0, 8).unwrap().unwrap();
        assert_eq!(
            backend
                .inner
                .read_bytes(dst_hist_ctx, dst_hist_va, hist_bytes),
            hist_payload
        );
    }

    #[test]
    fn transactional_rollback_leaves_zero_leaks_on_pin_alloc_copy_or_event_error() {
        let memory = synthetic_memory(4, 32, 8, false);
        let blocks: Vec<BlockDigest> = (0..4).map(|i| digest(900 + i)).collect();
        let plan = PointToPointTransferPlan {
            transfer_id: 77,
            src_rank: 0,
            dst_rank: 2,
            total_pages: 4,
            cached_binds: vec![
                PointToPointCachedBind {
                    block_index: 0,
                    block_digest: blocks[0],
                },
                PointToPointCachedBind {
                    block_index: 1,
                    block_digest: blocks[1],
                },
            ],
            page_copies: vec![
                PointToPointPageCopy {
                    block_index: 2,
                    src_page_id: 2,
                    block_digest: Some(blocks[2]),
                },
                PointToPointPageCopy {
                    block_index: 3,
                    src_page_id: 3,
                    block_digest: Some(blocks[3]),
                },
            ],
            state_row: PeerStateRowTransfer::SnapshotRow {
                src_row: 1,
                dst_row: 2,
            },
            histogram: None,
            estimated_bytes: 0,
            estimated_us: 0,
        };

        // Case 1: pin failure on 2nd bind rolls back 1st pin.
        let backend = InstrumentedBackend::new(&memory);
        let mut res = MockResources::new(4, 10, 10);
        res.insert_cached(2, blocks[0], 0);
        res.insert_cached(2, blocks[1], 1);
        res.fail_pin_at = Some(2);
        assert!(execute_point_to_point_transfer(
            &plan,
            &memory,
            1,
            PeerTransferSync::StreamSync,
            &backend,
            &mut res,
        )
        .is_err());
        assert_eq!(res.active_pins(), 0);
        assert_eq!(res.active_allocs(), 0);

        // Case 2: alloc failure on 2nd page rolls back both pins + 1st allocated page.
        res.fail_pin_at = None;
        res.pin_calls = 0;
        res.fail_alloc_at = Some(2);
        assert!(execute_point_to_point_transfer(
            &plan,
            &memory,
            1,
            PeerTransferSync::StreamSync,
            &backend,
            &mut res,
        )
        .is_err());
        assert_eq!(res.active_pins(), 0);
        assert_eq!(res.active_allocs(), 0);

        // Case 3: mid-stream DMA failure drains dst_stream before freeing all pages & pins.
        let mut failing_backend = InstrumentedBackend::new(&memory);
        failing_backend.fail_copy_at = Some(3);
        res.fail_alloc_at = None;
        res.alloc_calls = 0;
        assert!(execute_point_to_point_transfer(
            &plan,
            &memory,
            1,
            PeerTransferSync::RecordEvent(9),
            &failing_backend,
            &mut res,
        )
        .is_err());
        assert_eq!(failing_backend.sync_calls.load(Ordering::Relaxed), 1);
        assert_eq!(res.active_pins(), 0);
        assert_eq!(res.active_allocs(), 0);

        // Case 4: event_record failure drains dst_stream and rolls back cleanly.
        let mut event_fail_backend = InstrumentedBackend::new(&memory);
        event_fail_backend.fail_event_record = true;
        assert!(execute_point_to_point_transfer(
            &plan,
            &memory,
            1,
            PeerTransferSync::RecordEvent(9),
            &event_fail_backend,
            &mut res,
        )
        .is_err());
        assert_eq!(event_fail_backend.sync_calls.load(Ordering::Relaxed), 1);
        assert_eq!(res.active_pins(), 0);
        assert_eq!(res.active_allocs(), 0);

        // Case 5: requesting histogram when histogram_pool is unmapped fails closed before any pin/alloc.
        let mut hist_plan = plan.clone();
        hist_plan.histogram = Some(PeerHistogramTransfer {
            src_slot: 0,
            dst_slot: 0,
        });
        res.pin_calls = 0;
        res.alloc_calls = 0;
        assert!(execute_point_to_point_transfer(
            &hist_plan,
            &memory,
            1,
            PeerTransferSync::StreamSync,
            &backend,
            &mut res,
        )
        .is_err());
        assert_eq!(res.pin_calls, 0);
        assert_eq!(res.alloc_calls, 0);

        // Case 6: copy failure whose rollback stream drain also fails withholds
        // all destination pages/pins instead of freeing under unproven DMA.
        let mut drain_fail_backend = InstrumentedBackend::new(&memory);
        drain_fail_backend.fail_copy_at = Some(3);
        drain_fail_backend.fail_stream_sync = true;
        let mut drain_res = MockResources::new(4, 10, 10);
        drain_res.insert_cached(2, blocks[0], 0);
        drain_res.insert_cached(2, blocks[1], 1);
        assert!(execute_point_to_point_transfer(
            &plan,
            &memory,
            1,
            PeerTransferSync::RecordEvent(9),
            &drain_fail_backend,
            &mut drain_res,
        )
        .is_err());
        assert_eq!(drain_fail_backend.sync_calls.load(Ordering::Relaxed), 1);
        assert_eq!(drain_res.active_pins(), 2);
        assert_eq!(drain_res.active_allocs(), 2);
    }

    #[test]
    fn fails_closed_on_duplicate_or_missing_logical_blocks_before_touching_resources() {
        let memory = synthetic_memory(4, 32, 8, false);
        let backend = InstrumentedBackend::new(&memory);
        let mut res = MockResources::new(4, 10, 10);

        // Duplicate block_index 0.
        let dup_plan = PointToPointTransferPlan {
            transfer_id: 1,
            src_rank: 0,
            dst_rank: 1,
            total_pages: 2,
            cached_binds: vec![PointToPointCachedBind {
                block_index: 0,
                block_digest: digest(1),
            }],
            page_copies: vec![PointToPointPageCopy {
                block_index: 0,
                src_page_id: 0,
                block_digest: Some(digest(2)),
            }],
            state_row: PeerStateRowTransfer::None,
            histogram: None,
            estimated_bytes: 0,
            estimated_us: 0,
        };
        assert!(execute_point_to_point_transfer(
            &dup_plan,
            &memory,
            1,
            PeerTransferSync::StreamSync,
            &backend,
            &mut res,
        )
        .is_err());
        assert_eq!(res.pin_calls, 0);
        assert_eq!(res.alloc_calls, 0);
    }

    fn fill_state_row(
        backend: &MockVramPeerBackend,
        memory: &PeerMemoryTable,
        rank: usize,
        row: usize,
        tag: u8,
    ) {
        let (va, ctx, bytes) = memory.state_row_va(rank, row).unwrap();
        let payload: Vec<u8> = (0..bytes).map(|i| tag.wrapping_add(i as u8)).collect();
        backend.write_bytes(ctx, va, &payload);
    }

    fn read_state_row(
        backend: &MockVramPeerBackend,
        memory: &PeerMemoryTable,
        rank: usize,
        row: usize,
    ) -> Vec<u8> {
        let (va, ctx, bytes) = memory.state_row_va(rank, row).unwrap();
        backend.read_bytes(ctx, va, bytes)
    }

    #[test]
    fn pinned_wide_hydration_executes_sync_async_rollback_and_telemetry() {
        use std::sync::Arc;

        use crate::dual_mode::checkpoint_index::EvictionRetireOutcome;
        use crate::dual_mode::DualModePolicy;

        let memory = synthetic_memory(4, 32, 16, false);
        let geom = memory.transfer_geometry(128);
        let policy = WidePeerHydrationPolicy::default();
        let blocks: Vec<BlockDigest> = (1..=6).map(digest).collect();
        let src_pages = vec![4u32, 5, 6, 7, 8, 9];

        // 0. While in Narrow mode, Wide P2P hydration declines cleanly with zero pins.
        let dm_narrow = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        for r in 0..4 {
            dm_narrow
                .register_peer_memory(memory.rank_memory(r).unwrap().clone())
                .unwrap();
        }
        dm_narrow.register_parked_checkpoint(
            0,
            768,
            blocks.clone(),
            Vec::new(),
            src_pages.clone(),
            Some(5),
        );
        assert!(dm_narrow
            .acquire_wide_peer_hydration(
                2,
                3,
                &blocks,
                1_024,
                None,
                0,
                &BTreeSet::new(),
                20,
                geom,
                policy,
                false,
            )
            .unwrap()
            .is_none());
        let narrow_stats = dm_narrow.wide_peer_hydration_stats();
        assert_eq!(narrow_stats.attempts, 1);
        assert_eq!(narrow_stats.declines, 1);
        assert_eq!(narrow_stats.active_pins, 0);

        // Wide-mode DualModeWorldState (`leave_above_lanes == 0` -> starts in Wide).
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 0,
        )));
        for r in 0..4 {
            dm.register_peer_memory(memory.rank_memory(r).unwrap().clone())
                .unwrap();
        }
        assert!(dm.peer_memory_table().is_some());

        // Seed 6-page (768-token) parked checkpoint on Rank 0 at snapshot_row 5.
        let cid =
            dm.register_parked_checkpoint(0, 768, blocks.clone(), Vec::new(), src_pages, Some(5));

        let backend = InstrumentedBackend::new(&memory);
        for p in [4u32, 5, 6, 7, 8, 9] {
            fill_page(&backend.inner, &memory, 0, p, 31);
        }
        fill_state_row(&backend.inner, &memory, 0, 5, 88);

        // 1. Acquire in Wide mode from Rank 2 with 2 blocks already cached locally -> copies only 4 pages!
        let dst_cached: BTreeSet<BlockDigest> = blocks[..2].iter().copied().collect();
        let pinned = dm
            .acquire_wide_peer_hydration(
                2,
                3,
                &blocks,
                1_024,
                None,
                0,
                &dst_cached,
                128,
                geom,
                policy,
                false,
            )
            .unwrap()
            .expect("must acquire wide peer hydration");
        assert_eq!(pinned.pin.checkpoint_id(), cid);
        assert_eq!(pinned.pin.owner_rank(), 0);
        assert_eq!(pinned.pin.snapshot_row(), 5);
        assert_eq!(pinned.hit_tokens, 768);
        assert_eq!(pinned.plan.cached_blocks(), 2);
        assert_eq!(pinned.plan.copied_pages(), 4);
        assert!(dm.is_parked_slot_p2p_pinned(0, 5));
        assert_eq!(
            dm.try_retire_parked_slot_for_eviction(0, 5),
            EvictionRetireOutcome::PinnedByPeer
        );

        // 2. StreamSync execution copies bit-exact and releases pin AFTER stream sync.
        let mut res = MockResources::new(4, 16, 16);
        res.insert_cached(2, blocks[0], 1);
        res.insert_cached(2, blocks[1], 2);
        let outcome = execute_pinned_wide_peer_hydration(
            &dm,
            pinned,
            &memory,
            7,
            PeerTransferSync::StreamSync,
            &backend,
            &mut res,
        )
        .unwrap();
        let receipt = match outcome {
            WidePeerHydrationOutcome::Completed(r) => r,
            WidePeerHydrationOutcome::AsyncInFlight { .. } => panic!("expected Completed"),
        };
        assert!(!dm.is_parked_slot_p2p_pinned(0, 5));
        assert_eq!(dm.pinned_parked_checkpoint_count(), 0);
        assert_eq!(receipt.dst_page_table.len(), 6);
        assert_eq!(
            read_state_row(&backend.inner, &memory, 2, 3),
            read_state_row(&backend.inner, &memory, 0, 5)
        );
        for (src_p, &dst_p) in [6u32, 7, 8, 9]
            .into_iter()
            .zip(&receipt.dst_page_table[2..])
        {
            assert_eq!(
                read_page(&backend.inner, &memory, 2, dst_p),
                read_page(&backend.inner, &memory, 0, src_p),
            );
        }

        // 3. RecordEvent execution defers commit telemetry & keeps pin held until
        //    `AsyncWidePeerHydrationInFlight::complete()` runs.
        let pinned_async = dm
            .acquire_wide_peer_hydration(
                3,
                4,
                &blocks,
                1_024,
                None,
                0,
                &BTreeSet::new(),
                128,
                geom,
                policy,
                false,
            )
            .unwrap()
            .expect("must acquire async hydration");
        let async_out = execute_pinned_wide_peer_hydration(
            &dm,
            pinned_async,
            &memory,
            9,
            PeerTransferSync::RecordEvent(55),
            &backend,
            &mut res,
        )
        .unwrap();
        let async_guard = match async_out {
            WidePeerHydrationOutcome::AsyncInFlight(guard) => {
                assert_eq!(guard.receipt().sync, PeerTransferSync::RecordEvent(55));
                assert_eq!(guard.pin().owner_rank(), 0);
                assert_eq!(guard.pin().snapshot_row(), 5);
                guard
            }
            WidePeerHydrationOutcome::Completed(_) => panic!("expected AsyncInFlight"),
        };
        // While in flight: submitted count incremented, committed hits still 1,
        // and slot stays pinned against owner eviction.
        let mid_stats = dm.wide_peer_hydration_stats();
        assert_eq!(mid_stats.hits, 1);
        assert_eq!(mid_stats.hydrated_tokens, 768);
        assert_eq!(mid_stats.recompute_avoided_tokens, 768);
        assert_eq!(mid_stats.async_in_flight_submitted, 1);
        assert_eq!(mid_stats.active_pins, 1);
        assert_eq!(mid_stats.pinned_checkpoints, 1);
        assert!(dm.is_parked_slot_p2p_pinned(0, 5));
        assert_eq!(
            dm.try_retire_parked_slot_for_eviction(0, 5),
            EvictionRetireOutcome::PinnedByPeer
        );
        // Acquiring a second concurrent reader pin on the SAME checkpoint
        // reports `active_pins == 2` while `pinned_checkpoints == 1`.
        let pinned_concurrent = dm
            .acquire_wide_peer_hydration(
                1,
                7,
                &blocks,
                1_024,
                None,
                0,
                &BTreeSet::new(),
                128,
                geom,
                policy,
                false,
            )
            .unwrap()
            .expect("second concurrent reader must acquire same checkpoint");
        let conc_stats = dm.wide_peer_hydration_stats();
        assert_eq!(conc_stats.active_pins, 2);
        assert_eq!(conc_stats.pinned_checkpoints, 1);
        assert_eq!(dm.active_parked_pin_ref_count(), 2);
        // Second async transfer aborted before event completion: increments
        // `rollbacks` without incrementing committed `hits`, and drops its pin.
        let async_abort_out = execute_pinned_wide_peer_hydration(
            &dm,
            pinned_concurrent,
            &memory,
            10,
            PeerTransferSync::RecordEvent(56),
            &backend,
            &mut res,
        )
        .unwrap();
        let WidePeerHydrationOutcome::AsyncInFlight(abort_guard) = async_abort_out else {
            panic!("expected AsyncInFlight");
        };
        abort_guard.abort();
        let after_abort = dm.wide_peer_hydration_stats();
        assert_eq!(after_abort.hits, 1);
        assert_eq!(after_abort.hydrated_tokens, 768);
        assert_eq!(after_abort.recompute_avoided_tokens, 768);
        assert_eq!(after_abort.async_in_flight_submitted, 2);
        assert_eq!(after_abort.rollbacks, 1);
        assert_eq!(after_abort.active_pins, 1);
        assert_eq!(after_abort.pinned_checkpoints, 1);

        // Now complete the first async guard -> commits hit #2 and releases last pin.
        let completed_r = async_guard.complete();
        assert_eq!(completed_r.sync, PeerTransferSync::RecordEvent(55));
        assert!(!dm.is_parked_slot_p2p_pinned(0, 5));

        // 4. DMA failure rolls back resources, increments rollbacks, and drops pin cleanly.
        let pinned_fail = dm
            .acquire_wide_peer_hydration(
                1,
                6,
                &blocks,
                1_024,
                None,
                0,
                &BTreeSet::new(),
                128,
                geom,
                policy,
                false,
            )
            .unwrap()
            .expect("must acquire hydration before injected failure");
        let mut fail_backend = InstrumentedBackend::new(&memory);
        fail_backend.fail_copy_at = Some(2);
        let before_allocs = res.active_allocs();
        assert!(execute_pinned_wide_peer_hydration(
            &dm,
            pinned_fail,
            &memory,
            11,
            PeerTransferSync::StreamSync,
            &fail_backend,
            &mut res,
        )
        .is_err());
        assert_eq!(res.active_allocs(), before_allocs);
        assert!(!dm.is_parked_slot_p2p_pinned(0, 5));

        // Now eviction succeeds cleanly and removes the checkpoint.
        assert_eq!(
            dm.try_retire_parked_slot_for_eviction(0, 5),
            EvictionRetireOutcome::Retired(1)
        );
        let stats = dm.wide_peer_hydration_stats();
        assert_eq!(stats.attempts, 4);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.hydrated_tokens, 1_536);
        assert_eq!(stats.recompute_avoided_tokens, 1_536);
        assert_eq!(stats.async_in_flight_submitted, 2);
        assert_eq!(stats.rollbacks, 2);
        assert_eq!(stats.evictions_deferred_by_pin, 2);
        assert_eq!(stats.cached_blocks_reused, 2);
        assert_eq!(stats.pages_copied, 10);
        assert_eq!(stats.active_pins, 0);
        assert_eq!(stats.pinned_checkpoints, 0);
    }

    #[test]
    fn concurrent_wide_p2p_hydration_and_owner_eviction_is_linearizable_with_zero_poison_reads() {
        use std::sync::atomic::{AtomicBool, Ordering as AO};
        use std::sync::Arc;

        use crate::dual_mode::checkpoint_index::EvictionRetireOutcome;
        use crate::dual_mode::DualModePolicy;

        let memory = Arc::new(synthetic_memory(4, 32, 16, false));
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 0,
        )));
        for r in 0..4 {
            dm.register_peer_memory(memory.rank_memory(r).unwrap().clone())
                .unwrap();
        }
        let geom = memory.transfer_geometry(128);
        let policy = WidePeerHydrationPolicy::default();
        let blocks: Vec<BlockDigest> = (101..=104).map(digest).collect();
        let src_pages = vec![2u32, 3, 4, 5];
        let vram = Arc::new(MockVramPeerBackend::from_memory(&memory));

        // Seed valid non-poison bytes on Rank 0 pages 2..=5 and snapshot_row 2.
        for p in [2u32, 3, 4, 5] {
            fill_page(&vram, &memory, 0, p, 77);
        }
        fill_state_row(&vram, &memory, 0, 2, 77);
        let expected_row = read_state_row(&vram, &memory, 0, 2);
        let expected_pages: Vec<Vec<Vec<u8>>> = [2u32, 3, 4, 5]
            .into_iter()
            .map(|p| read_page(&vram, &memory, 0, p))
            .collect();
        dm.register_parked_checkpoint(
            0,
            512,
            blocks.clone(),
            Vec::new(),
            src_pages.clone(),
            Some(2),
        );

        let done = Arc::new(AtomicBool::new(false));
        let owner_evictions = Arc::new(AtomicUsize::new(0));
        let reader_hits = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(std::sync::Barrier::new(4));

        std::thread::scope(|scope| {
            // Owner thread (Rank 0): races to retire (0, 2), immediately poisons VRAM
            // upon Retired, then re-seeds valid bytes and re-registers!
            let dm_o = Arc::clone(&dm);
            let mem_o = Arc::clone(&memory);
            let vram_o = Arc::clone(&vram);
            let done_o = Arc::clone(&done);
            let ev_o = Arc::clone(&owner_evictions);
            let hits_o = Arc::clone(&reader_hits);
            let start_o = Arc::clone(&start);
            let blocks_o = blocks.clone();
            let pages_o = src_pages.clone();
            scope.spawn(move || {
                start_o.wait();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                let mut attempts = 0usize;
                while (attempts < 400
                    || ev_o.load(AO::Relaxed) == 0
                    || hits_o.load(AO::Relaxed) == 0)
                    && std::time::Instant::now() < deadline
                {
                    attempts += 1;
                    // Under heavy CI load, if the owner already exercised eviction while
                    // readers have not yet landed a hit, pause briefly with the slot
                    // registered so readers are guaranteed a concurrent hydration window.
                    if ev_o.load(AO::Relaxed) > 0 && hits_o.load(AO::Relaxed) == 0 {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                        continue;
                    }
                    if let EvictionRetireOutcome::Retired(_) =
                        dm_o.try_retire_parked_slot_for_eviction(0, 2)
                    {
                        ev_o.fetch_add(1, AO::Relaxed);
                        // Immediately poison source VRAM while retired: any racing reader
                        // that bypassed the pin would observe 0xEE poison bytes!
                        for p in [2u32, 3, 4, 5] {
                            fill_page(&vram_o, &mem_o, 0, p, 0xEE);
                        }
                        fill_state_row(&vram_o, &mem_o, 0, 2, 0xEE);
                        std::thread::yield_now();
                        // Re-seed valid data before re-publishing.
                        for p in [2u32, 3, 4, 5] {
                            fill_page(&vram_o, &mem_o, 0, p, 77);
                        }
                        fill_state_row(&vram_o, &mem_o, 0, 2, 77);
                        dm_o.register_parked_checkpoint(
                            0,
                            512,
                            blocks_o.clone(),
                            Vec::new(),
                            pages_o.clone(),
                            Some(2),
                        );
                    } else if attempts > 1_000 && ev_o.load(AO::Relaxed) == 0 {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    } else {
                        std::thread::yield_now();
                    }
                }
                done_o.store(true, AO::Release);
            });

            // 3 peer reader threads (Ranks 1, 2, 3): continuously hydrate from Rank 0
            // and assert 100% bit-exact non-poisoned KV + snapshot bytes on every hit.
            for dst_rank in 1..4usize {
                let dm_r = Arc::clone(&dm);
                let mem_r = Arc::clone(&memory);
                let vram_r = Arc::clone(&vram);
                let done_r = Arc::clone(&done);
                let hits_r = Arc::clone(&reader_hits);
                let start_r = Arc::clone(&start);
                let blocks_r = blocks.clone();
                let exp_row = expected_row.clone();
                let exp_pages = expected_pages.clone();
                scope.spawn(move || {
                    let mut res = MockResources::new(4, 16, 16);
                    let empty = BTreeSet::new();
                    start_r.wait();
                    while !done_r.load(AO::Acquire) {
                        if let Some(pinned) = dm_r
                            .acquire_wide_peer_hydration(
                                dst_rank, dst_rank, &blocks_r, 1_024, None, 0, &empty, 128, geom,
                                policy, false,
                            )
                            .unwrap()
                        {
                            let out = execute_pinned_wide_peer_hydration(
                                &dm_r,
                                pinned,
                                &mem_r,
                                dst_rank as u64,
                                PeerTransferSync::StreamSync,
                                vram_r.as_ref(),
                                &mut res,
                            )
                            .unwrap();
                            let WidePeerHydrationOutcome::Completed(receipt) = out else {
                                unreachable!()
                            };
                            assert_eq!(
                                read_state_row(&vram_r, &mem_r, dst_rank, dst_rank),
                                exp_row,
                                "observed poisoned snapshot row during concurrent eviction!"
                            );
                            for (i, &dst_p) in receipt.dst_page_table.iter().enumerate() {
                                assert_eq!(
                                    read_page(&vram_r, &mem_r, dst_rank, dst_p),
                                    exp_pages[i],
                                    "observed poisoned KV page during concurrent eviction!"
                                );
                            }
                            for (_, _, p) in receipt.allocated_pages {
                                res.free_page(dst_rank, p);
                            }
                            hits_r.fetch_add(1, AO::Relaxed);
                            // Yield briefly between iterations so three tight-loop
                            // readers cannot starve the owner's unpinned eviction
                            // window under heavy CI host load.
                            std::thread::yield_now();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });

        assert!(owner_evictions.load(AO::Relaxed) > 0);
        assert!(reader_hits.load(AO::Relaxed) > 0);
        assert_eq!(dm.pinned_parked_checkpoint_count(), 0);
        assert!(!dm.is_parked_slot_p2p_pinned(0, 2));
    }
}
