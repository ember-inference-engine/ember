//! Live Wide-mode cross-rank PCIe P2P prefix hydration and linearizable
//! owner-side eviction pin retirement.
//!
//! Wires the cross-rank parked checkpoint index and reader-pinned BAR1 P2P
//! transfer engine (`DualModeWorldState::acquire_wide_peer_hydration`,
//! `execute_pinned_wide_peer_hydration`, and `try_retire_parked_slot_for_eviction`)
//! directly into Wide DP4-EP4 initial-wave and deferred-join admission —
//! automatic, always-on (zero opt-in flags or env switches), and compatible
//! with existing DP4-EP4 packages with zero repackage.
//!
//! # Lifecycle & Deadlock-Freedom Proof
//! 1. **Dirty-checked parked visibility**: `sync_wide_parked_checkpoints_if_dirty`
//!    publishes each rank's `self.cached` checkpoints into `DualModeWorldState`
//!    whenever `self.cached_head_sig()` changes (~15 ns no-op when clean), so
//!    freshly parked prefixes on any rank become visible to sibling ranks on
//!    the very next Wide admission without waiting for a mode switch or epoch
//!    end.
//! 2. **Admission-time hydration into `self.cached`**: Before `admit_wave_with_defer`
//!    or `admit_prepared_dp_ep_join` runs on a Wide rank, eligible text-only
//!    candidates whose local prefix hit leaves `>= min_gain_tokens` uncovered
//!    atomically acquire a [`WidePeerHydrationPin`], lease missing delta pages
//!    strictly from already-free `PagePool` headroom (never evicting while
//!    holding a pin), clear any dirty `KvHygiene::ReuseAsync` pages pre-DMA
//!    (failing closed if any page stays dirty), copy only the delta KV pages +
//!    sealed snapshot row via `execute_pinned_wide_peer_hydration(..., StreamSync)`,
//!    release the pin immediately, and insert the materialized `CachedPrefix`
//!    into `self.cached`. The very next admission step hits locally at 0 ms,
//!    and every subsequent request on `dst_rank` sharing that prefix also hits
//!    locally with 0 B P2P.
//! 3. **Linearizable owner-side eviction safety**: `clear_released_entries`,
//!    `clear_released_entries_sequential`, and `demote_for_room_in` retire
//!    every physical snapshot row through `retire_parked_slot_for_eviction_blocking`
//!    before any KV page clear, lease drop, or hot-tier snapshot overwrite.
//!    Because pin holders never acquire world barriers, never evict, and hold
//!    pins strictly across a bounded local GPU P2P transfer + stream sync, the
//!    wait-for graph has depth at most 1 and is strictly deadlock-free.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};

use super::*;
use crate::dual_mode::checkpoint_index::EvictionRetireOutcome;
use crate::dual_mode::digest_cache::SnapshotPublishDisposition;
use crate::dual_mode::p2p_transfer::{PeerStateRowSource, WidePeerHydrationPolicy};
use crate::dual_mode::runtime::WidePeerHydrationDeclineReason;
use crate::dual_mode::transfer::PeerMirrorResources;
use crate::dual_mode::ExecutionMode;
use crate::prefix_cache::{CacheSalt, StateArm};
use crate::session_cache::BlockDigest;

mod async_hydration;
pub(in crate::serve) use async_hydration::{AsyncWideHydrationSlot, WidePeerHydrationStep};

/// Maximum alias-page span covered by a stack/dense [`RingBitset`] before
/// falling back to a bounded `BTreeSet<u32>`. Covers up to 1,048,576 KV pages
/// (128 KiB bitset; DeepSeek-V4.1 has ~90k KV pages per rank).
const MAX_DENSE_ALIAS_PAGE_SPAN: usize = 1 << 20;

/// Stack-backed bitset covering up to 4,096 snapshot rows or alias pages
/// without heap allocation, spilling to a `Vec<u64>` only for larger spans.
#[derive(Clone)]
enum RingBitset {
    Inline { words: [u64; 64], len: usize },
    Heap { words: Vec<u64>, len: usize },
}

impl RingBitset {
    fn new(len: usize) -> Self {
        if len <= 64 * 64 {
            Self::Inline {
                words: [0u64; 64],
                len,
            }
        } else {
            Self::Heap {
                words: vec![0u64; len.div_ceil(64)],
                len,
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } | Self::Heap { len, .. } => *len,
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline { words, len } => &words[..len.div_ceil(64)],
            Self::Heap { words, .. } => words.as_slice(),
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline { words, len } => &mut words[..len.div_ceil(64)],
            Self::Heap { words, .. } => words.as_mut_slice(),
        }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        if idx < self.len() {
            let words = self.words_mut();
            words[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        if idx < self.len() {
            (self.words()[idx / 64] & (1u64 << (idx % 64))) != 0
        } else {
            false
        }
    }

    fn mark_range(&mut self, start: usize, end: usize) {
        let end = end.min(self.len());
        if start >= end {
            return;
        }
        let first_w = start / 64;
        let last_w = (end - 1) / 64;
        let lo_mask = !0u64 << (start % 64);
        let hi_rem = end % 64;
        let hi_mask = if hi_rem == 0 {
            !0u64
        } else {
            (1u64 << hi_rem) - 1
        };
        let words = self.words_mut();
        if first_w == last_w {
            words[first_w] |= lo_mask & hi_mask;
        } else {
            words[first_w] |= lo_mask;
            for word in &mut words[(first_w + 1)..last_w] {
                *word = !0u64;
            }
            words[last_w] |= hi_mask;
        }
    }

    fn any_in_range(&self, start: usize, end: usize) -> bool {
        let end = end.min(self.len());
        if start >= end {
            return false;
        }
        let first_w = start / 64;
        let last_w = (end - 1) / 64;
        let lo_mask = !0u64 << (start % 64);
        let hi_rem = end % 64;
        let hi_mask = if hi_rem == 0 {
            !0u64
        } else {
            (1u64 << hi_rem) - 1
        };
        let words = self.words();
        if first_w == last_w {
            (words[first_w] & (lo_mask & hi_mask)) != 0
        } else {
            if (words[first_w] & lo_mask) != 0 {
                return true;
            }
            if words[(first_w + 1)..last_w].iter().any(|&w| w != 0) {
                return true;
            }
            (words[last_w] & hi_mask) != 0
        }
    }

    fn first_clear_in_range(&self, lo: usize, hi: usize) -> Option<usize> {
        let hi = hi.min(self.len());
        if lo >= hi {
            return None;
        }
        let words = self.words();
        let first_w = lo / 64;
        let last_w = (hi - 1) / 64;
        for (offset, &word) in words[first_w..=last_w].iter().enumerate() {
            let w = first_w + offset;
            let mut busy = word;
            if w == first_w {
                let lo_bit = lo % 64;
                if lo_bit != 0 {
                    busy |= (1u64 << lo_bit) - 1;
                }
            }
            if w == last_w {
                let hi_bit = hi % 64;
                if hi_bit != 0 {
                    busy |= !((1u64 << hi_bit) - 1);
                }
            }
            let free = !busy;
            if free != 0 {
                return Some(w * 64 + free.trailing_zeros() as usize);
            }
        }
        None
    }

    fn first_clear_wrapping(&self, start_idx: usize) -> Option<usize> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        let start = start_idx % len;
        self.first_clear_in_range(start, len)
            .or_else(|| self.first_clear_in_range(0, start))
    }
}

/// Resource adapter connecting `execute_pinned_wide_peer_hydration` to one
/// pre-leased (and pre-cleared under `KvHygiene::ReuseAsync`) `PageLease` plus
/// optional already-resident local chain-parent KV pages on `dst_rank`.
struct WideHydrationResources {
    dst_rank: usize,
    local_blocks: Vec<(BlockDigest, u32)>,
    next_local: usize,
    free_pages: Vec<u32>,
    next_free: usize,
}

impl WideHydrationResources {
    fn new(
        dst_rank: usize,
        local_blocks: Vec<(BlockDigest, u32)>,
        leased_pages: &[u64],
    ) -> Result<Self> {
        let mut free_pages = Vec::with_capacity(leased_pages.len());
        for &p in leased_pages {
            let p32 = u32::try_from(p)
                .map_err(|_| anyhow::anyhow!("leased KV page {p} exceeds u32::MAX"))?;
            if p32 > i32::MAX as u32 {
                bail!("leased KV page {p32} exceeds i32::MAX");
            }
            free_pages.push(p32);
        }
        Ok(Self {
            dst_rank,
            local_blocks,
            next_local: 0,
            free_pages,
            next_free: 0,
        })
    }
}

impl PeerMirrorResources for WideHydrationResources {
    fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
        if rank != self.dst_rank {
            bail!(
                "WideHydrationResources rank mismatch: expected {}, got {rank}",
                self.dst_rank
            );
        }
        if let Some(&(expected, page)) = self.local_blocks.get(self.next_local) {
            if expected == digest {
                self.next_local += 1;
                return Ok(page);
            }
        }
        self.local_blocks
            .iter()
            .find_map(|&(expected, page)| (expected == digest).then_some(page))
            .ok_or_else(|| {
                anyhow::anyhow!("WideHydrationResources missing local cached block {digest:?}")
            })
    }

    fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys_page_id: u32) {
        // Local parent pages stay owned by their resident `CachedPrefix` entry
        // in `self.cached`; nothing to release on rollback.
    }

    fn alloc_page(&mut self, rank: usize) -> Result<u32> {
        if rank != self.dst_rank {
            bail!(
                "WideHydrationResources alloc rank mismatch: expected {}, got {rank}",
                self.dst_rank
            );
        }
        let page = *self
            .free_pages
            .get(self.next_free)
            .ok_or_else(|| anyhow::anyhow!("WideHydrationResources pre-leased pages exhausted"))?;
        self.next_free += 1;
        Ok(page)
    }

    fn free_page(&mut self, _rank: usize, _phys_page_id: u32) {
        // Entire `PageLease` drops atomically on rollback in the caller.
    }
}

/// Destination row selected for one Wide cross-rank peer hydration transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WideHydrationDstTarget {
    /// Hydrate directly into physical state-pool row `row` and insert
    /// `CachedPrefix` at `row`. `demoted` is `true` when `row` was just
    /// vacated by `demote_for_room_in`, whose asynchronous `overflow_copy`
    /// reads `Pool(row)` on `self.stream`.
    Physical { row: i64, demoted: bool },
    /// When every physical hot row is pinned or reserved under high wide
    /// concurrency, hydrate into the carved physical `transfer_row`
    /// (`StreamSync`), copy `Overflow(virtual_slot) <- Pool(transfer_row)` on
    /// `self.stream`, and insert `CachedPrefix` at `virtual_slot`.
    VirtualViaTransfer {
        virtual_slot: i64,
        transfer_row: i64,
    },
}

impl WideHydrationDstTarget {
    #[inline]
    fn dma_row(self) -> i64 {
        match self {
            Self::Physical { row, .. } => row,
            Self::VirtualViaTransfer { transfer_row, .. } => transfer_row,
        }
    }

    #[inline]
    fn cache_slot(self) -> i64 {
        match self {
            Self::Physical { row, .. } => row,
            Self::VirtualViaTransfer { virtual_slot, .. } => virtual_slot,
        }
    }
}

impl Serving {
    /// Poll the overflow tier's non-blocking write-completion event and return
    /// its monotonic settled epoch (`0` when overflow is inactive).
    #[inline]
    pub(in crate::serve) fn poll_wide_parked_overflow_epoch(&self) -> u64 {
        self.overflow.as_ref().map_or(0, |tier| {
            let cuda = self.s.session.as_ref().map(|s| s.cuda.as_ref());
            tier.poll_settled_writes(cuda)
        })
    }

    /// Resolve how cached checkpoint `slot` should be published to
    /// `DualModeWorldState`'s `ParkedCheckpointStore`:
    /// - slots with an unsettled async Host-VMM -> VRAM promotion publish as
    ///   [`SnapshotPublishDisposition::Skip`] so sibling ranks never issue
    ///   BAR1 P2P reads against half-written VRAM KV pages before the GPU copy
    ///   event completes;
    /// - physical state-pool slots (`slot >= 0`, not virtual) publish as
    ///   [`PeerStateRowSource::StatePoolRow`];
    /// - settled, backed virtual overflow rows publish as
    ///   [`PeerStateRowSource::DeviceOverflowVa`] or
    ///   [`PeerStateRowSource::HostOverflowVa`] (for Wide peer hydration only;
    ///   Narrow `lookup_hydration` filters strictly to `StatePoolRow`);
    /// - unsettled or unbacked virtual overflow rows publish as
    ///   [`SnapshotPublishDisposition::NonSnapshot`] so Wide peer hydration
    ///   fails closed until the async copy settles while whole-page Narrow
    ///   hydration stays intact.
    #[inline]
    pub(in crate::serve) fn wide_parked_snapshot_source_with_runtime(
        &self,
        runtime: Option<&crate::session::vmm_controller::VmmTierRuntime>,
        slot: i64,
    ) -> SnapshotPublishDisposition {
        if runtime.is_some_and(|rt| rt.is_slot_promotion_unsettled(slot)) {
            return SnapshotPublishDisposition::Skip;
        }
        if let Some(tier) = self.overflow.as_ref() {
            if tier.is_virtual(slot) {
                return match tier.peer_state_row_source(slot) {
                    Some(source) => SnapshotPublishDisposition::Snapshot(source),
                    None => SnapshotPublishDisposition::NonSnapshot,
                };
            }
        }
        match usize::try_from(slot) {
            Ok(row) => SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(row)),
            Err(_) => SnapshotPublishDisposition::NonSnapshot,
        }
    }

    #[inline]
    pub(in crate::serve) fn wide_parked_snapshot_source(
        &self,
        slot: i64,
    ) -> SnapshotPublishDisposition {
        let runtime = self.s.session.as_ref().and_then(|s| s.vmm_runtime.as_ref());
        self.wide_parked_snapshot_source_with_runtime(runtime, slot)
    }

    /// Publish this rank's non-poisoned `self.cached` checkpoints into
    /// `DualModeWorldState` when `self.cached_head_sig()`, `ring_key`, VMM
    /// epoch, or overflow settled epoch has changed since the last sync — O(1)
    /// no-op on steady Wide rounds.
    pub(in crate::serve) fn sync_wide_parked_checkpoints_if_dirty(&self) {
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) else {
            return;
        };
        if !self.session_cache {
            return;
        }
        let sig = self.cached_head_sig();
        let page_tokens = self.page_tokens.max(1);
        let overflow_epoch = self.poll_wide_parked_overflow_epoch();
        dm.sync_rank_wide_parked_checkpoints_with_sources(
            self.rank,
            sig,
            (self.cached.ring_id(), self.cached.digest_epoch()),
            &self.cached,
            page_tokens,
            self.mtp,
            self.vmm_vram_page_limit(),
            self.vmm_migration_epoch(),
            overflow_epoch,
            |slot| self.wide_parked_snapshot_source(slot),
            crate::dual_mode::runtime::ParkedCheckpointSyncMode::Incremental,
        );
    }

    /// Force-republish this rank's non-poisoned `self.cached` checkpoints into
    /// `DualModeWorldState` (bypassing the `cached_head_sig` dirty gate) after
    /// an optimistic pre-mutation retirement was rolled back or left intact.
    pub(in crate::serve) fn resync_wide_parked_checkpoints(&self) {
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) else {
            return;
        };
        if !self.session_cache {
            return;
        }
        let sig = self.cached_head_sig();
        let page_tokens = self.page_tokens.max(1);
        let overflow_epoch = self.poll_wide_parked_overflow_epoch();
        dm.sync_rank_wide_parked_checkpoints_with_sources(
            self.rank,
            sig,
            (self.cached.ring_id(), self.cached.digest_epoch()),
            &self.cached,
            page_tokens,
            self.mtp,
            self.vmm_vram_page_limit(),
            self.vmm_migration_epoch(),
            overflow_epoch,
            |slot| self.wide_parked_snapshot_source(slot),
            crate::dual_mode::runtime::ParkedCheckpointSyncMode::ForceRepublishAll,
        );
    }

    /// O(1) check whether physical or virtual `slot` on this rank currently
    /// holds an active cross-rank P2P / HtoD reader pin.
    #[cfg(test)]
    #[must_use]
    pub(in crate::serve) fn is_slot_p2p_pinned(&self, slot: i64) -> bool {
        let Ok(row) = usize::try_from(slot) else {
            return false;
        };
        self.rank_world_ref()
            .and_then(|w| w.dual_mode())
            .is_some_and(|dm| dm.is_parked_slot_p2p_pinned(self.rank, row))
    }

    /// Linearizable owner-side eviction retirement for one physical or virtual
    /// snapshot row. Atomically removes `(self.rank, slot)` from
    /// `DualModeWorldState` once zero cross-rank P2P / HtoD reader pins remain.
    pub(in crate::serve) fn retire_parked_slot_for_eviction_blocking(&self, slot: i64) {
        let Ok(row) = usize::try_from(slot) else {
            return;
        };
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return;
        };
        let mut poller = self.peer_wide_event_poller(&dm);
        let mut spins = 0u32;
        while dm.try_retire_parked_slot_for_eviction_with_poller(self.rank, row, &mut poller)
            == EvictionRetireOutcome::PinnedByPeer
        {
            spins = spins.wrapping_add(1);
            if spins < 256 {
                std::hint::spin_loop();
            } else if spins < 1_024 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    /// Retire every parked checkpoint (physical and virtual) published by this
    /// rank and wait until all active cross-rank reader pins targeting this
    /// rank drain to zero. Called on clean `Serving::drop` before freeing
    /// `SnapshotOverflow` backing device/pinned-host memory.
    pub(in crate::serve) fn retire_all_parked_checkpoints_blocking(&self) {
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return;
        };
        let mut poller = self.peer_wide_event_poller(&dm);
        dm.retire_all_parked_for_rank_blocking_with_poller(self.rank, &mut poller);
    }

    /// Non-blocking linearizable check-and-retire for a physical or virtual
    /// snapshot row before mutating or demoting it. Atomically removes
    /// `(self.rank, slot)` from `DualModeWorldState` when zero peer P2P / HtoD
    /// pins are active; returns `false` if a sibling rank currently holds a pin
    /// on `slot`.
    #[must_use]
    pub(in crate::serve) fn try_retire_parked_slot_for_mutation(&self, slot: i64) -> bool {
        let Ok(row) = usize::try_from(slot) else {
            return true;
        };
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return true;
        };
        let mut poller = self.peer_wide_event_poller(&dm);
        dm.try_retire_parked_slot_for_eviction_with_poller(self.rank, row, &mut poller)
            != EvictionRetireOutcome::PinnedByPeer
    }

    /// Retire every released `CachedPrefix`'s physical snapshot row from
    /// `DualModeWorldState` before clearing or freeing its KV pages.
    pub(in crate::serve) fn retire_p2p_pinned_entries(&self, entries: &[CachedPrefix]) {
        if entries.is_empty() {
            return;
        }
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return;
        };
        if entries.len() == 1 {
            self.retire_parked_slot_for_eviction_blocking(entries[0].slot);
            return;
        }
        let rows: Vec<usize> = entries
            .iter()
            .filter_map(|entry| usize::try_from(entry.slot).ok())
            .collect();
        let mut poller = self.peer_wide_event_poller(&dm);
        dm.retire_parked_slots_for_eviction_blocking_with_poller(self.rank, &rows, &mut poller);
    }

    /// Attempt Wide cross-rank P2P prefix hydration for every candidate in a
    /// new DP-EP initial wave before local admission runs. Returns a per-candidate
    /// mask (`true` when that candidate hydrated from a peer), or an empty `Vec`
    /// when no candidate hydrated (zero allocation on the common path).
    pub(super) fn try_hydrate_wide_peer_prefixes_for_candidates(
        &mut self,
        candidates: &[WaveCandidate],
    ) -> Vec<bool> {
        if candidates.is_empty()
            || !self.session_cache
            || self.deterministic
            || self.abandoned_launch
            || !self.has_snapshot_ring()
        {
            return Vec::new();
        }
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) else {
            return Vec::new();
        };
        if dm.active_mode() != ExecutionMode::Wide
            || !dm.has_wide_peer_parked_checkpoints(self.rank)
        {
            return Vec::new();
        }
        let wave_cohort = candidates.len().max(1);
        let mut hydrated_mask = Vec::new();
        for (idx, cand) in candidates.iter().enumerate() {
            let (hydrated, _) = self.try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains(
                &cand.input,
                &[],
                wave_cohort,
                WidePeerHydrationPolicy::default(),
                None,
                None,
            );
            if hydrated {
                if hydrated_mask.is_empty() {
                    hydrated_mask.resize(candidates.len(), false);
                }
                hydrated_mask[idx] = true;
            }
        }
        hydrated_mask
    }

    /// Compute the valid physical snapshot ring window `[ring_lo, ring_hi]`
    /// inside the intersection of `self.slot_lo..=self.slot_hi`,
    /// `live_state_slot(max_batch)..`, and `PeerMemoryTable`'s `state_pool`.
    #[inline]
    fn wide_hydration_ring_bounds(&self, state_pool_rows: usize) -> Option<(i64, i64)> {
        if !self.has_snapshot_ring() || state_pool_rows == 0 {
            return None;
        }
        let live_end = self.live_state_slot(self.max_batch as i64);
        let ring_lo = self.slot_lo.max(live_end);
        let ring_hi = self.slot_hi.min((state_pool_rows - 1) as i64);
        (ring_lo > 0 && ring_lo <= ring_hi).then_some((ring_lo, ring_hi))
    }

    /// Single-pass O(cached + lives + span/64) non-demoting free snapshot row
    /// lookup inside `[ring_lo, ring_hi]`.
    ///
    /// Returns `(free_row, non_cached_busy)` where `non_cached_busy` marks
    /// every row in `[ring_lo, ring_hi]` that is unusable even if demoted
    /// (`exclude_slot`, `self.reserved_snapshots`, `lives`, or alias overlap),
    /// allowing the caller to feed `non_cached_busy` directly into
    /// `demote_for_room_in` on the full-ring slow path with zero extra scans
    /// or `BTreeSet` allocations.
    fn find_free_wide_hydration_snapshot_row(
        &self,
        ring_lo: i64,
        ring_hi: i64,
        lives: &[Live],
        exclude_slot: Option<i64>,
    ) -> (Option<i64>, RingBitset) {
        let span = (ring_hi - ring_lo + 1) as usize;
        let mut non_cached_busy = RingBitset::new(span);
        let mark_slot = |bits: &mut RingBitset, slot: i64| {
            if slot >= ring_lo && slot <= ring_hi {
                bits.set((slot - ring_lo) as usize);
            }
        };

        if let Some(ex) = exclude_slot {
            mark_slot(&mut non_cached_busy, ex);
        }
        for &slot in &self.reserved_snapshots {
            mark_slot(&mut non_cached_busy, slot);
        }
        for lane in lives {
            mark_slot(&mut non_cached_busy, lane.resume.snapshot_slot);
            mark_slot(&mut non_cached_busy, lane.resume.prefix_slot);
            mark_slot(&mut non_cached_busy, lane.state_slot);
        }

        // Compute the tight alias page window only across candidate rows in
        // `[ring_lo, ring_hi]` that are not already marked busy.
        let aliases = self.snapshot_pages.as_slice();
        if !aliases.is_empty() {
            let row_lo = self.snapshot_row_lo;
            let mut min_alias_page = u32::MAX;
            let mut max_alias_page = 0u32;
            for offset in 0..span {
                if non_cached_busy.contains(offset) {
                    continue;
                }
                if let Some(alias) =
                    crate::serve::pages::snapshot_alias_at(row_lo, aliases, ring_lo + offset as i64)
                {
                    min_alias_page = min_alias_page.min(alias.start);
                    max_alias_page = max_alias_page.max(alias.end);
                }
            }
            if min_alias_page < max_alias_page {
                let page_span = (max_alias_page - min_alias_page) as usize;
                if page_span <= MAX_DENSE_ALIAS_PAGE_SPAN {
                    let mut protected = RingBitset::new(page_span);
                    let mark_page = |bits: &mut RingBitset, pid: u32| {
                        if pid >= min_alias_page && pid < max_alias_page {
                            bits.set((pid - min_alias_page) as usize);
                        }
                    };
                    for lane in lives.iter().filter(|l| !l.done) {
                        for &p in &lane.pages {
                            if let Ok(pid) = u32::try_from(p) {
                                mark_page(&mut protected, pid);
                            }
                        }
                    }
                    for pid in self.peer_block_cache.all_page_ids() {
                        mark_page(&mut protected, pid);
                    }
                    for entry in &self.cached {
                        if !entry.pages.is_empty() {
                            for &p in &entry.pages {
                                if let Ok(pid) = u32::try_from(p) {
                                    mark_page(&mut protected, pid);
                                }
                            }
                        } else if entry.stored_pages > 0 {
                            let lo = entry.page_base.max(i64::from(min_alias_page));
                            let hi = entry
                                .page_base
                                .saturating_add(entry.stored_pages as i64)
                                .min(i64::from(max_alias_page));
                            if lo < hi {
                                protected.mark_range(
                                    (lo - i64::from(min_alias_page)) as usize,
                                    (hi - i64::from(min_alias_page)) as usize,
                                );
                            }
                        }
                    }
                    for offset in 0..span {
                        if non_cached_busy.contains(offset) {
                            continue;
                        }
                        if let Some(alias) = crate::serve::pages::snapshot_alias_at(
                            row_lo,
                            aliases,
                            ring_lo + offset as i64,
                        ) {
                            if protected.any_in_range(
                                (alias.start - min_alias_page) as usize,
                                (alias.end - min_alias_page) as usize,
                            ) {
                                non_cached_busy.set(offset);
                            }
                        }
                    }
                } else {
                    let mut protected = BTreeSet::new();
                    let insert_page = |set: &mut BTreeSet<u32>, pid: u32| {
                        if pid >= min_alias_page && pid < max_alias_page {
                            set.insert(pid);
                        }
                    };
                    for lane in lives.iter().filter(|l| !l.done) {
                        for &p in &lane.pages {
                            if let Ok(pid) = u32::try_from(p) {
                                insert_page(&mut protected, pid);
                            }
                        }
                    }
                    for pid in self.peer_block_cache.all_page_ids() {
                        insert_page(&mut protected, pid);
                    }
                    for entry in &self.cached {
                        if !entry.pages.is_empty() {
                            for &p in &entry.pages {
                                if let Ok(pid) = u32::try_from(p) {
                                    insert_page(&mut protected, pid);
                                }
                            }
                        } else if entry.stored_pages > 0 {
                            let lo = entry.page_base.max(i64::from(min_alias_page));
                            let hi = entry
                                .page_base
                                .saturating_add(entry.stored_pages as i64)
                                .min(i64::from(max_alias_page));
                            for p in lo..hi {
                                if let Ok(pid) = u32::try_from(p) {
                                    protected.insert(pid);
                                }
                            }
                        }
                    }
                    for offset in 0..span {
                        if non_cached_busy.contains(offset) {
                            continue;
                        }
                        if let Some(alias) = crate::serve::pages::snapshot_alias_at(
                            row_lo,
                            aliases,
                            ring_lo + offset as i64,
                        ) {
                            if protected.range(alias.start..alias.end).next().is_some() {
                                non_cached_busy.set(offset);
                            }
                        }
                    }
                }
            }
        }

        let mut all_busy = non_cached_busy.clone();
        for entry in &self.cached {
            let slot = entry.slot;
            if slot >= ring_lo && slot <= ring_hi {
                all_busy.set((slot - ring_lo) as usize);
            }
        }
        let start_offset = (self.next_slot.clamp(ring_lo, ring_hi) - ring_lo) as usize;
        let free = all_busy
            .first_clear_wrapping(start_offset)
            .map(|offset| ring_lo + offset as i64);
        (free, non_cached_busy)
    }

    /// Compute physical VRAM headroom available for Wide-mode BAR1 P2P transfers
    /// (both Wide P2P prefix hydration and live Wide lane migration), counting
    /// raw free VRAM pages plus immediately reclaimable unpinned VRAM pages in
    /// `self.peer_block_cache` and idle `self.cached` prefixes.
    ///
    /// Strictly excludes `in_use` entries, their chain ancestors, and (when
    /// `protected_slot` is `Some`) `protected_slot` together with its chain
    /// ancestor lineage so a local parent checkpoint can never be counted as
    /// reclaimable or evicted while chaining a child under it. On Two-Tier VMM
    /// pools, counts strictly physical VRAM pages (`pid < vram_capacity`) and
    /// never counts Host-NUMA VMM pages.
    pub(super) fn wide_vram_headroom_pages(
        &self,
        pool: &ember_core::PagePool,
        protected_slot: Option<i64>,
    ) -> usize {
        self.wide_vram_headroom_up_to(pool, protected_slot, usize::MAX)
    }

    /// CP helpers need only prove a threshold, not count every idle lease.
    pub(super) fn wide_vram_headroom_up_to(
        &self,
        pool: &ember_core::PagePool,
        protected_slot: Option<i64>,
        needed: usize,
    ) -> usize {
        let ts = pool.tier_stats();
        let raw = ts.vram_free;
        let cap = ts.vram_capacity;
        if raw >= cap {
            return cap;
        }
        let has_host_tier = pool.has_host_vmm_tier();
        if protected_slot.is_none() && !has_host_tier {
            return raw
                .saturating_add(self.peer_block_cache.reclaimable_pages())
                .saturating_add(self.idle_cached_reclaimable_pages())
                .min(cap);
        }

        let vram_limit = cap as u64;
        let peer_reclaimable = if has_host_tier {
            self.peer_block_cache.reclaimable_vram_pages(vram_limit)
        } else {
            self.peer_block_cache.reclaimable_pages()
        };
        let available = raw.saturating_add(peer_reclaimable).min(cap);
        if available >= needed.min(cap) {
            return available;
        }

        let blocked = self.wide_reclaim_blocks(has_host_tier, protected_slot);
        let mut cached_reclaimable = 0usize;
        for entry in &self.cached {
            if blocked
                .as_ref()
                .is_some_and(|slots| slots.contains(entry.slot))
            {
                continue;
            }
            if let Some(lease) = entry.lease.as_ref() {
                let pages = if has_host_tier {
                    lease.pages_below(vram_limit)
                } else {
                    lease.len()
                };
                cached_reclaimable = cached_reclaimable.saturating_add(pages);
                if available.saturating_add(cached_reclaimable) >= needed.min(cap) {
                    break;
                }
            }
        }
        raw.saturating_add(peer_reclaimable)
            .saturating_add(cached_reclaimable)
            .min(cap)
    }

    fn wide_reclaim_blocks(
        &self,
        tiered: bool,
        local_parent: Option<i64>,
    ) -> Option<crate::serve::cache::SlotPresence> {
        let pins = self
            .continuations
            .snapshot_pinned_anchors(self.cache_now_ms());
        let ctx =
            crate::serve::cache::EvictionContext::default().with_pinned_anchors(pins.as_deref());
        crate::serve::cache::reclaim_slot_presence(&self.cached, &ctx, tiered, local_parent)
    }

    /// Collect `protected_slot` and all of its chain ancestors via `parent_slot()`
    /// so neither headroom accounting nor idle eviction ever touches a local
    /// parent lineage during Wide P2P hydration.
    fn cached_slot_ancestor_lineage(&self, protected_slot: Option<i64>) -> Vec<i64> {
        let Some(start) = protected_slot else {
            return Vec::new();
        };
        let mut lineage = Vec::with_capacity(8);
        let mut cur = Some(start);
        let max_hops = self.cached.len().saturating_add(1);
        while let Some(slot) = cur {
            if lineage.len() >= max_hops || lineage.contains(&slot) {
                break;
            }
            lineage.push(slot);
            cur = self
                .cached
                .iter()
                .find(|entry| entry.slot == slot)
                .and_then(|entry| entry.parent_slot());
        }
        lineage
    }

    /// Compute the exact `(refreshed_free_pages, reacquire_policy)` for
    /// `reacquire_wide_peer_hydration` after dropping the initial probe pin.
    ///
    /// A re-acquired plan must satisfy two invariants simultaneously:
    /// 1. `needed_pages <= pool.tier_stats().vram_free` so the immediate
    ///    `pool.lease_in_tier(PageTier::Vram, needed_pages)` succeeds with
    ///    zero further eviction while `pinned` is held (preventing spurious
    ///    `LeaseOrHygieneFailed` if a deeper peer match appeared while the
    ///    probe pin was dropped);
    /// 2. `needed_pages + policy.min_free_pages_headroom <= total_headroom`
    ///    so total reclaimable VRAM headroom still honors the policy reserve
    ///    without forcing over-eviction of `min_free_pages_headroom` warm
    ///    pages into raw free space.
    #[inline]
    fn wide_reacquire_budget(
        &self,
        pool: &ember_core::PagePool,
        local_parent_slot: Option<i64>,
        policy: WidePeerHydrationPolicy,
    ) -> (usize, WidePeerHydrationPolicy) {
        let raw_vram_free = pool.tier_stats().vram_free;
        let total_headroom = self.wide_vram_headroom_pages(pool, local_parent_slot);
        match total_headroom.checked_sub(policy.min_free_pages_headroom) {
            Some(headroom_budget) => (
                raw_vram_free.min(headroom_budget),
                WidePeerHydrationPolicy {
                    min_free_pages_headroom: 0,
                    ..policy
                },
            ),
            None => (raw_vram_free.min(total_headroom), policy),
        }
    }

    /// Return whether calling [`Self::reclaim_vram_for_wide_peer_hydration`]
    /// when the hot snapshot ring is full and `self.overflow.is_none()` can
    /// actually evict an uncontested hot-ring VRAM entry from `self.cached`
    /// (freeing a hot row), so we decline `SnapshotRingFull` with zero cache
    /// churn whenever reclamation would leave the hot ring full.
    fn vram_reclaim_can_free_hot_row(
        &self,
        pool: &ember_core::PagePool,
        need_vram_free: usize,
        ring_lo: i64,
        ring_hi: i64,
        non_cached_busy: &RingBitset,
        protected_slot: Option<i64>,
    ) -> bool {
        let ts = pool.tier_stats();
        let Some(missing) = need_vram_free.checked_sub(ts.vram_free).filter(|&n| n > 0) else {
            return false;
        };
        if self.wide_vram_headroom_pages(pool, protected_slot) < need_vram_free {
            return false;
        }
        let has_host_tier = pool.has_host_vmm_tier();
        let vram_limit = ts.vram_capacity as u64;
        let peer_reclaimable = if has_host_tier {
            self.peer_block_cache.reclaimable_vram_pages(vram_limit)
        } else {
            self.peer_block_cache.reclaimable_pages()
        };
        // If `peer_block_cache` satisfies `missing` alone, `self.cached` will
        // not be evicted at all and no hot snapshot row will be freed.
        if peer_reclaimable >= missing {
            return false;
        }
        let blocked = self.wide_reclaim_blocks(has_host_tier, protected_slot);
        self.cached.iter().any(|entry| {
            if entry.slot < ring_lo
                || entry.slot > ring_hi
                || non_cached_busy.contains((entry.slot - ring_lo) as usize)
                || blocked
                    .as_ref()
                    .is_some_and(|slots| slots.contains(entry.slot))
            {
                return false;
            }
            entry.lease.as_ref().is_some_and(|lease| {
                if has_host_tier {
                    lease.pages_below(vram_limit) != 0
                } else {
                    !lease.is_empty()
                }
            })
        })
    }

    /// Reclaim unpinned `peer_block_cache` and idle VRAM `self.cached` pages
    /// until `pool.tier_stats().vram_free >= need_vram_free` or no unpinned
    /// VRAM victim remains.
    ///
    /// Precondition: caller holds ZERO `WidePeerHydrationPin`s so owner-side
    /// `retire_p2p_pinned_entries` inside idle prefix eviction keeps wait-for
    /// depth `<= 1` and strictly deadlock-free.
    ///
    /// On Two-Tier VMM pools, `peer_block_cache` (`evict_unpinned_vram`)
    /// reclaims strictly physical VRAM (`pid < vram_capacity`) first; then,
    /// when `allow_vmm_demote` is true (a free hot snapshot row already exists
    /// or `--snapshot-overflow` can host the destination), `self.cached`
    /// demotes idle VRAM pages into L2 `Host-NUMA VMM` before falling back to
    /// [`Self::evict_idle_vram_prefixes_until`]. When `!allow_vmm_demote` (full
    /// hot ring without `--snapshot-overflow`), eviction runs directly so a
    /// hot snapshot row is vacated alongside its VRAM pages.
    ///
    /// Temporarily pins `protected_slot` (and its ancestor lineage) via `in_use`
    /// so idle demotion/eviction can never disturb the local parent chain
    /// backing `cached_binds`.
    fn reclaim_vram_for_wide_peer_hydration(
        &mut self,
        pool: &ember_core::PagePool,
        need_vram_free: usize,
        protected_slot: Option<i64>,
        allow_vmm_demote: bool,
    ) {
        let ts = pool.tier_stats();
        let raw_free = ts.vram_free;
        if raw_free >= need_vram_free {
            return;
        }
        // Fail closed before evicting any warm VRAM or Host-VMM prefix if
        // total reclaimable physical VRAM still cannot satisfy `need_vram_free`.
        if self.wide_vram_headroom_pages(pool, protected_slot) < need_vram_free {
            return;
        }
        let missing = need_vram_free - raw_free;
        if pool.has_host_vmm_tier() {
            let _ = self
                .peer_block_cache
                .evict_unpinned_vram(missing, ts.vram_capacity as u64);
        } else {
            let _ = self.peer_block_cache.evict_unpinned(missing);
        }
        if pool.tier_stats().vram_free >= need_vram_free {
            return;
        }

        let protected_lineage = self.cached_slot_ancestor_lineage(protected_slot);
        let mut flipped_seqs: Vec<u64> = Vec::with_capacity(protected_lineage.len());
        if !protected_lineage.is_empty() {
            for entry in &mut self.cached {
                if !entry.in_use && protected_lineage.contains(&entry.slot) {
                    entry.in_use = true;
                    flipped_seqs.push(entry.seq);
                }
            }
        }

        if pool.has_host_vmm_tier() {
            if allow_vmm_demote {
                let _ = self.reclaim_idle_vram_prefixes_until(need_vram_free);
            } else {
                let _ = self.evict_idle_vram_prefixes_until(need_vram_free);
            }
        } else {
            let _ = self.evict_idle_prefixes_until(need_vram_free);
        }

        if !flipped_seqs.is_empty() {
            for entry in &mut self.cached {
                if flipped_seqs.contains(&entry.seq) {
                    entry.in_use = false;
                }
            }
        }
    }

    #[inline]
    fn commit_wide_hydration_snapshot_reservation(
        &mut self,
        chosen: i64,
        ring_lo: i64,
        ring_hi: i64,
    ) {
        self.next_slot = if chosen >= ring_hi {
            ring_lo
        } else {
            chosen + 1
        };
        self.reserved_snapshots.insert(chosen);
    }

    /// Fallback destination allocation for high-concurrency Wide boots when all
    /// physical hot snapshot rows are pinned or reserved: reserve a virtual
    /// overflow slot and stage the hydrated state row through the carved
    /// physical transfer row (`transfer_row`).
    ///
    /// Temporarily pins `local_parent_slot` (and its chain ancestors) via
    /// `in_use` so `alloc_virtual_snapshot_slot` can never evict or fold the
    /// local parent lineage backing `cached_binds`.
    fn try_reserve_virtual_wide_hydration_dst(
        &mut self,
        state_pool_rows: usize,
        lives: &[Live],
        local_parent_slot: Option<i64>,
    ) -> Option<WideHydrationDstTarget> {
        if !self.overflow_virtual_destinations_enabled() {
            return None;
        }
        let transfer_row = {
            let avail_row = {
                let tier = self.overflow.as_ref()?;
                if tier.scratch_available() {
                    Some(tier.transfer_row()?)
                } else {
                    None
                }
            };
            match avail_row {
                Some(row) => row,
                None if self.pending_async_reply_holds_shared_scratch() => {
                    // Drain an in-flight async reply burst holding `shared_scratch`
                    // so virtual Wide P2P hydration can reuse the transfer row
                    // instead of declining with `SnapshotRingFull` and admitting cold.
                    self.drain_pending_async_reply_if_needed();
                    let tier = self.overflow.as_ref()?;
                    if !tier.scratch_available() {
                        return None;
                    }
                    tier.transfer_row()?
                }
                None => return None,
            }
        };
        if transfer_row < 0
            || (transfer_row as usize) >= state_pool_rows
            || self.snapshot_alias(transfer_row).is_some()
            || lives.iter().any(|lane| {
                lane.resume.snapshot_slot == transfer_row
                    || lane.resume.prefix_slot == transfer_row
                    || lane.state_slot == transfer_row
            })
        {
            return None;
        }
        let protected_lineage = self.cached_slot_ancestor_lineage(local_parent_slot);
        let mut flipped_seqs: Vec<u64> = Vec::with_capacity(protected_lineage.len());
        if !protected_lineage.is_empty() {
            for entry in &mut self.cached {
                if !entry.in_use && protected_lineage.contains(&entry.slot) {
                    entry.in_use = true;
                    flipped_seqs.push(entry.seq);
                }
            }
        }
        let virtual_slot = self.alloc_virtual_snapshot_slot();
        if !flipped_seqs.is_empty() {
            for entry in &mut self.cached {
                if flipped_seqs.contains(&entry.seq) {
                    entry.in_use = false;
                }
            }
        }
        let virtual_slot = virtual_slot?;
        Some(WideHydrationDstTarget::VirtualViaTransfer {
            virtual_slot,
            transfer_row,
        })
    }

    /// Attempt to hydrate a deeper parked prefix checkpoint from a sibling GPU
    /// over BAR1 PCIe P2P directly into this rank's local `self.cached` before
    /// admission runs.
    ///
    /// Automatic and fail-closed: declines with zero side effects on
    /// `--deterministic`, Narrow mode, multimodal prompts, already-deep local
    /// hits, insufficient KV headroom, full snapshot ring, dirty un-clearable
    /// pages, or any transfer error.
    #[cfg(test)]
    pub(super) fn try_hydrate_wide_peer_prefix_for_input(
        &mut self,
        input: &ChatInput,
        lives: &[Live],
    ) -> bool {
        let (hydrated, _) = self.try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains(
            input,
            lives,
            lives.len().saturating_add(1),
            WidePeerHydrationPolicy::default(),
            None,
            None,
        );
        hydrated
    }

    /// Lane-aware variant of [`Self::try_hydrate_wide_peer_prefix_for_input`]
    /// that consumes off-rank pre-computed `BlockChain`s from `dp-ep-prep` and
    /// returns the resident [`CachedResidentLookup`] when hydration did not
    /// mutate `self.cached`, eliminating the duplicate `resident_prefix_lookup`
    /// and `PromptTokenCache` lock in `admit_prepared_dp_ep_join`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn try_hydrate_wide_peer_prefix_for_lane(
        &mut self,
        lane: &BatchLane,
        lives: &[Live],
    ) -> (bool, Option<crate::serve::CachedResidentLookup>) {
        self.try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains(
            &lane.input,
            lives,
            lives.len().saturating_add(1),
            WidePeerHydrationPolicy::default(),
            lane.precomputed_local_chain.as_ref(),
            lane.precomputed_dm_chain.as_ref(),
        )
    }

    /// Deferred-join variant of [`Self::try_hydrate_wide_peer_prefix_for_lane`]
    /// that submits physical-row Wide P2P hydrations asynchronously on
    /// `self.dual_mode_p2p_stream` (`PeerTransferSync::RecordEvent`) when
    /// `allow_async` is true (active local or peer lanes), avoiding blocking
    /// `cuStreamSynchronize` stalls before `world.dp_ep_agree_step`.
    pub(super) fn try_hydrate_wide_peer_prefix_for_lane_async(
        &mut self,
        lane: &BatchLane,
        lives: &[Live],
        allow_async: bool,
    ) -> WidePeerHydrationStep {
        let input_key = (lane.input.ids.as_ptr() as usize, lane.input.ids.len());
        if allow_async {
            self.poll_async_wide_peer_hydration();
            if self.pending_async_hydration_matches_input(input_key) {
                return WidePeerHydrationStep::AsyncInFlight;
            }
        }
        let recently_hydrated = self.take_completed_async_hydration_match(input_key);
        let mut async_in_flight = false;
        let (hydrated, cached_lookup) = self
            .try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains_impl(
                &lane.input,
                lives,
                lives.len().saturating_add(1),
                WidePeerHydrationPolicy::default(),
                lane.precomputed_local_chain.as_ref(),
                lane.precomputed_dm_chain.as_ref(),
                allow_async,
                &mut async_in_flight,
            );
        if async_in_flight {
            WidePeerHydrationStep::AsyncInFlight
        } else {
            WidePeerHydrationStep::Ready {
                hydrated: hydrated || recently_hydrated,
                cached_lookup,
            }
        }
    }

    #[cfg(test)]
    fn try_hydrate_wide_peer_prefix_for_input_with_policy(
        &mut self,
        input: &ChatInput,
        lives: &[Live],
        policy: WidePeerHydrationPolicy,
    ) -> bool {
        let (hydrated, _) = self.try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains(
            input,
            lives,
            lives.len().saturating_add(1),
            policy,
            None,
            None,
        );
        hydrated
    }

    fn try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains(
        &mut self,
        input: &ChatInput,
        lives: &[Live],
        cohort: usize,
        policy: WidePeerHydrationPolicy,
        precomputed_local_chain: Option<&Arc<crate::session_cache::BlockChain>>,
        precomputed_dm_chain: Option<&Arc<crate::session_cache::BlockChain>>,
    ) -> (bool, Option<crate::serve::CachedResidentLookup>) {
        let mut async_in_flight = false;
        self.try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains_impl(
            input,
            lives,
            cohort,
            policy,
            precomputed_local_chain,
            precomputed_dm_chain,
            false,
            &mut async_in_flight,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_hydrate_wide_peer_prefix_for_input_with_policy_and_chains_impl(
        &mut self,
        input: &ChatInput,
        lives: &[Live],
        cohort: usize,
        policy: WidePeerHydrationPolicy,
        precomputed_local_chain: Option<&Arc<crate::session_cache::BlockChain>>,
        precomputed_dm_chain: Option<&Arc<crate::session_cache::BlockChain>>,
        allow_async: bool,
        async_in_flight: &mut bool,
    ) -> (bool, Option<crate::serve::CachedResidentLookup>) {
        if !self.session_cache
            || self.deterministic
            || self.abandoned_launch
            || input.test.bypasses_cache()
            || !self.has_snapshot_ring()
            || !input.images.is_empty()
            || input.audio.is_some()
            || !input.media.is_empty()
        {
            return (false, None);
        }
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode_arc()) else {
            return (false, None);
        };
        if dm.active_mode() != ExecutionMode::Wide {
            return (false, None);
        }
        // Lock-free ~2 ns exit when no sibling rank holds a parked snapshot.
        if !dm.has_wide_peer_parked_checkpoints(self.rank) {
            return (false, None);
        }
        let Some(memory) = dm.peer_memory_table() else {
            return (false, None);
        };
        let state_pool_rows = memory
            .rank_memory(self.rank)
            .map_or(0, |m| m.state_pool.rows);
        let Some((ring_lo, ring_hi)) = self.wide_hydration_ring_bounds(state_pool_rows) else {
            return (false, None);
        };
        #[cfg(test)]
        let test_backend = dm.test_backend();
        #[cfg(test)]
        let has_backend = self.s.session.is_some() || test_backend.is_some();
        #[cfg(not(test))]
        let has_backend = self.s.session.is_some();
        if !has_backend {
            return (false, None);
        }
        let Some(pool) = self.kv_pool.as_ref().cloned() else {
            return (false, None);
        };
        let Some(boot) = self.prefix_boot.as_ref().cloned() else {
            return (false, None);
        };
        let page_tokens = self.page_tokens.max(1);
        let prompt_tokens = input.ids.len();
        if prompt_tokens <= policy.min_gain_tokens {
            return (false, None);
        }

        // Check local resident prefix hit first so already-warm ranks pay zero
        // dual-mode lookup or snapshot-row reservation overhead. Match
        // `admit_prepared_inner`'s exact `requires_spec_checkpoint` flag (passed
        // as `prefix_admit_inner_checked`'s `dense_reader` parameter, which
        // rejects `StateArm::Dense` entries when true) and `budget.max(1)` so
        // `CachedResidentLookup` actually reuses on MTP/speculative boots
        // instead of mismatching `c.dense_reader != dense_reader` on 100% of
        // requests.
        let render = prefix_render(input.reasoning_expected, &self.render);
        let state_arm = StateArm::staged(self.mtp);
        let masked =
            input.packed_grammar.is_some() || self.masks_native_request(input.native.as_deref());
        let dense_reader = self.requires_spec_checkpoint(
            cohort.max(1),
            self.prefills_dense(input.logprobs.is_some(), &input.sampling),
            masked,
        );
        let meta_key = boot.key_with_salt(Vec::new(), render, input.cache_salt);
        let local_domain = meta_key.domain_digest();
        let local_chain = precomputed_local_chain
            .filter(|c| {
                c.block_tokens() == page_tokens
                    && c.domain() == local_domain
                    && c.tokens() == prompt_tokens
            })
            .cloned()
            .unwrap_or_else(|| {
                crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                    &self.prompt_tokens,
                    input.ids.as_slice(),
                    page_tokens,
                    local_domain,
                )
            });
        let budget = u32::try_from(input.budget.max(1)).unwrap_or(u32::MAX);
        let lookup = self.resident_prefix_lookup(
            &meta_key,
            input.ids.as_slice(),
            Some(Arc::clone(&local_chain)),
            budget,
            dense_reader,
        );
        let cached_lookup = crate::serve::CachedResidentLookup {
            ring_key: (self.cached.ring_id(), self.cached.epoch()),
            domain: local_domain,
            page_tokens,
            tokens_ptr: input.ids.as_ptr() as usize,
            tokens_len: prompt_tokens,
            dense_reader,
            budget,
            chain: Arc::clone(&local_chain),
            lookup,
        };
        let local_hit_tokens = lookup.index.map_or(0, |i| self.cached[i].key.span());
        if prompt_tokens.saturating_sub(local_hit_tokens) < policy.min_gain_tokens {
            return (false, Some(cached_lookup));
        }

        // Lock-free ~4 ns peer upper-bound check: when no sibling rank holds a
        // parked snapshot deep enough to beat `local_hit_tokens + min_gain_tokens`,
        // record the declined attempt and bail BEFORE computing `dm_chain`
        // (up to 3,250 SHA-256 blocks at 416k context) or allocating any
        // `dst_cached_blocks` `BTreeSet`.
        let min_required_tokens = local_hit_tokens
            .saturating_add(policy.min_gain_tokens)
            .max(1);
        if dm.max_wide_peer_snapshot_tokens(self.rank) < min_required_tokens {
            dm.record_wide_peer_hydration_no_candidate_attempt();
            return (false, Some(cached_lookup));
        }

        let local_parent = lookup.index.and_then(|idx| {
            let entry = &self.cached[idx];
            let span = entry.key.span();
            let whole_pages = span / page_tokens;
            (entry.in_chain()
                && !entry.poisoned
                && !entry.row_reuse_inflight
                && entry.lease.is_some()
                && entry.pages.len() == whole_pages
                && entry.stored_pages == whole_pages
                && (state_arm == StateArm::Dense || entry.arm == StateArm::Speculative))
                .then(|| (entry.slot, whole_pages, entry.pages.clone()))
        });
        let local_parent_slot = local_parent.as_ref().map(|(p_slot, _, _)| *p_slot);

        let dm_domain = CacheSalt::dual_mode_domain(input.cache_salt);
        let dm_chain = precomputed_dm_chain
            .filter(|c| {
                c.block_tokens() == page_tokens
                    && c.domain() == dm_domain
                    && c.tokens() == prompt_tokens
            })
            .cloned()
            .unwrap_or_else(|| {
                crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                    &self.prompt_tokens,
                    input.ids.as_slice(),
                    page_tokens,
                    dm_domain,
                )
            });
        let prompt_blocks = dm_chain.hashes();

        let mut parent_slot: Option<i64> = None;
        let mut expected_parent_pages = 0usize;
        if let Some((p_slot, whole_pages, _)) = local_parent.as_ref() {
            if *whole_pages <= prompt_blocks.len() {
                parent_slot = Some(*p_slot);
                expected_parent_pages = *whole_pages;
            }
        }
        let build_dst_cached_blocks = || -> BTreeSet<BlockDigest> {
            let mut set = BTreeSet::new();
            if let Some((_, whole_pages, ref p_pages)) = local_parent {
                if whole_pages <= prompt_blocks.len() {
                    for (block_idx, &page_id) in p_pages.iter().enumerate() {
                        if u32::try_from(page_id).is_ok() {
                            set.insert(prompt_blocks[block_idx]);
                        }
                    }
                }
            }
            set
        };
        let dst_cached_cell = std::cell::OnceCell::<BTreeSet<BlockDigest>>::new();

        // Parked checkpoints copy one snapshot row, not a full live block of
        // `state_block_rows` (which would overestimate by up to 16x under SA-16).
        let mut geometry = dm.transfer_geometry(page_tokens);
        geometry.state_row_bytes = memory.state_row_bytes();
        let prefix_exact = self.prefix_exact(true);
        let allow_exact_resume = prefix_exact.full_hit();
        let validate_pinned =
            |pinned: &crate::dual_mode::runtime::PinnedWidePeerHydration| -> bool {
                let hit_tokens = pinned.hit_tokens;
                let hit_blocks = pinned.hit_blocks;
                let needed_pages = pinned.plan.page_copies.len();
                if hit_tokens == 0
                    || hit_tokens > prompt_tokens
                    || hit_blocks != hit_tokens / page_tokens
                    || boot
                        .capacity_pages
                        .is_some_and(|cap| cap > 0 && (hit_blocks as u64) > cap)
                    || (!hit_tokens.is_multiple_of(page_tokens) && !prefix_exact.unaligned())
                {
                    return false;
                }
                if parent_slot.is_some()
                    && (pinned.plan.cached_binds.len() != expected_parent_pages
                        || expected_parent_pages.saturating_add(needed_pages) != hit_blocks
                        || !pinned
                            .plan
                            .cached_binds
                            .iter()
                            .enumerate()
                            .all(|(i, b)| b.block_index == i))
                {
                    return false;
                }
                true
            };

        // Probe & pin a profitable peer match BEFORE touching, evicting, or
        // demoting any local cache entry or hot snapshot row, so cold/unmatched
        // arrivals incur zero eviction or snapshot-ring scan overhead and never
        // spuriously demote a hot row into `--snapshot-overflow`.
        // BAR1 P2P destinations must reside in physical VRAM (`page_id < vram_page_limit`),
        // never in Two-Tier Host-NUMA VMM pages; count immediately reclaimable
        // idle VRAM pages (excluding `local_parent_slot` and its ancestors) so
        // a warm resident prefix cache does not starve peer hydration.
        let dst_free_pages = self.wide_vram_headroom_pages(&pool, local_parent_slot);
        // A waiting join whose own input is already in flight must not resubmit;
        // it defers until the completion poll commits the checkpoint.
        let input_key = (input.ids.as_ptr() as usize, input.ids.len());
        if allow_async && self.pending_async_hydration_matches_input(input_key) {
            *async_in_flight = true;
            return (false, Some(cached_lookup));
        }
        // At the concurrent-slot cap, probe without incrementing `attempts`:
        // cold/unmatched joins admit immediately, while another matching join
        // defers briefly until a slot clears instead of falling back to a
        // blocking `StreamSync`.
        if allow_async && !self.has_async_wide_hydration_capacity() {
            let dst_cached_blocks = dst_cached_cell.get_or_init(build_dst_cached_blocks);
            if let Ok(Some(probe_pin)) = dm.reacquire_wide_peer_hydration(
                self.rank,
                0,
                prompt_blocks,
                prompt_tokens,
                Some(input.ids.as_slice()),
                local_hit_tokens,
                dst_cached_blocks,
                dst_free_pages,
                geometry,
                policy,
                allow_exact_resume,
            ) {
                let valid = validate_pinned(&probe_pin);
                drop(probe_pin);
                if valid {
                    *async_in_flight = true;
                    return (false, None);
                }
            }
            return (false, Some(cached_lookup));
        }
        let mut pinned = match dm.acquire_wide_peer_hydration_lazy(
            self.rank,
            0,
            prompt_blocks,
            prompt_tokens,
            Some(input.ids.as_slice()),
            local_hit_tokens,
            &dst_cached_cell,
            build_dst_cached_blocks,
            dst_free_pages,
            geometry,
            policy,
            allow_exact_resume,
        ) {
            Ok(Some(pinned)) => pinned,
            Ok(None) => return (false, Some(cached_lookup)),
            Err(err) => {
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::ValidationFailed,
                );
                serve_err!("[  warn  ] Wide P2P hydration plan failed: {err:#}");
                return (false, Some(cached_lookup));
            }
        };
        if !validate_pinned(&pinned) {
            drop(pinned);
            dm.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::ValidationFailed);
            return (false, Some(cached_lookup));
        }
        let dst_cached_blocks = dst_cached_cell.get_or_init(build_dst_cached_blocks);

        // Now that a profitable, validated peer match is confirmed, take the
        // zero-overhead fast path when raw free VRAM already covers
        // `needed_pages` AND an uncontested hot snapshot row is free.
        //
        // Otherwise (raw VRAM needs idle-prefix reclamation OR the hot snapshot
        // ring is 100% full), drop `pinned` FIRST (preserving wait-for depth
        // `<= 1` and strict deadlock-freedom), reclaim idle VRAM pages (while
        // protecting `local_parent_slot` and its ancestors) and/or demote one
        // unpinned hot row into `--snapshot-overflow`, then re-acquire the pin
        // without double-counting `attempts`.
        // Match the planner's headroom, not just the DMA list. A partial
        // page packed in the snapshot needs a fresh page at restore; an
        // explicit tail is already included in the rounded-up span.
        let initial_needed_pages = pinned
            .hit_tokens
            .div_ceil(page_tokens)
            .saturating_sub(pinned.plan.cached_binds.len());
        let need_vram_reclaim = pool.tier_stats().vram_free < initial_needed_pages;
        let (free_row, non_cached_busy) =
            self.find_free_wide_hydration_snapshot_row(ring_lo, ring_hi, lives, local_parent_slot);
        let dst_target = if !need_vram_reclaim {
            if let Some(row) = free_row {
                let Ok(dst_snapshot_row) = usize::try_from(row) else {
                    drop(pinned);
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::ValidationFailed,
                    );
                    return (false, None);
                };
                self.commit_wide_hydration_snapshot_reservation(row, ring_lo, ring_hi);
                pinned.plan.rebind_dst_snapshot_row(dst_snapshot_row);
                WideHydrationDstTarget::Physical {
                    row,
                    demoted: false,
                }
            } else {
                // Release pin BEFORE any overflow demotion or eviction check.
                drop(pinned);
                if self.overflow.is_none() {
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::SnapshotRingFull,
                    );
                    return (false, None);
                }
                let target = if let Some(demoted_row) = self
                    .demote_for_room_in(ring_lo, ring_hi, |r| {
                        r >= ring_lo
                            && r <= ring_hi
                            && !non_cached_busy.contains((r - ring_lo) as usize)
                    })
                    .filter(|&r| r >= ring_lo && r <= ring_hi && Some(r) != local_parent_slot)
                {
                    self.commit_wide_hydration_snapshot_reservation(demoted_row, ring_lo, ring_hi);
                    WideHydrationDstTarget::Physical {
                        row: demoted_row,
                        demoted: true,
                    }
                } else if let Some(virt) = self.try_reserve_virtual_wide_hydration_dst(
                    state_pool_rows,
                    lives,
                    local_parent_slot,
                ) {
                    virt
                } else {
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::SnapshotRingFull,
                    );
                    return (false, None);
                };
                let dst_cache_slot = target.cache_slot();
                let Ok(dst_snapshot_row) = usize::try_from(target.dma_row()) else {
                    self.reserved_snapshots.remove(&dst_cache_slot);
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::ValidationFailed,
                    );
                    return (false, None);
                };
                let (refreshed_free_pages, reacquire_policy) =
                    self.wide_reacquire_budget(&pool, local_parent_slot, policy);
                pinned = match dm.reacquire_wide_peer_hydration(
                    self.rank,
                    dst_snapshot_row,
                    prompt_blocks,
                    prompt_tokens,
                    Some(input.ids.as_slice()),
                    local_hit_tokens,
                    dst_cached_blocks,
                    refreshed_free_pages,
                    geometry,
                    reacquire_policy,
                    allow_exact_resume,
                ) {
                    Ok(Some(reacquired)) => reacquired,
                    Ok(None) => {
                        self.reserved_snapshots.remove(&dst_cache_slot);
                        return (false, None);
                    }
                    Err(err) => {
                        dm.record_wide_peer_hydration_decline(
                            WidePeerHydrationDeclineReason::ValidationFailed,
                        );
                        serve_err!("[  warn  ] Wide P2P hydration re-plan failed: {err:#}");
                        self.reserved_snapshots.remove(&dst_cache_slot);
                        return (false, None);
                    }
                };
                if !validate_pinned(&pinned) {
                    drop(pinned);
                    self.reserved_snapshots.remove(&dst_cache_slot);
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::ValidationFailed,
                    );
                    return (false, None);
                }
                target
            }
        } else {
            // Release pin BEFORE reclaiming idle VRAM prefixes or demoting a
            // hot snapshot row so owner-side pin retirement can never deadlock.
            drop(pinned);
            // If the hot ring is already full without `--snapshot-overflow`,
            // fail closed before reclaiming unless VRAM eviction itself can
            // vacate an uncontested hot-ring `self.cached` slot.
            if free_row.is_none()
                && self.overflow.is_none()
                && !self.vram_reclaim_can_free_hot_row(
                    &pool,
                    initial_needed_pages,
                    ring_lo,
                    ring_hi,
                    &non_cached_busy,
                    local_parent_slot,
                )
            {
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::SnapshotRingFull,
                );
                return (false, None);
            }
            self.reclaim_vram_for_wide_peer_hydration(
                &pool,
                initial_needed_pages,
                local_parent_slot,
                free_row.is_some() || self.overflow.is_some(),
            );
            // Reclaiming idle cached prefixes may also have freed hot snapshot rows.
            let (free_row_after, non_cached_busy_after) = self
                .find_free_wide_hydration_snapshot_row(ring_lo, ring_hi, lives, local_parent_slot);
            let target = if let Some(row) = free_row_after {
                self.commit_wide_hydration_snapshot_reservation(row, ring_lo, ring_hi);
                WideHydrationDstTarget::Physical {
                    row,
                    demoted: false,
                }
            } else {
                if self.overflow.is_none() {
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::SnapshotRingFull,
                    );
                    return (false, None);
                }
                if let Some(demoted_row) = self
                    .demote_for_room_in(ring_lo, ring_hi, |r| {
                        r >= ring_lo
                            && r <= ring_hi
                            && !non_cached_busy_after.contains((r - ring_lo) as usize)
                    })
                    .filter(|&r| r >= ring_lo && r <= ring_hi && Some(r) != local_parent_slot)
                {
                    self.commit_wide_hydration_snapshot_reservation(demoted_row, ring_lo, ring_hi);
                    WideHydrationDstTarget::Physical {
                        row: demoted_row,
                        demoted: true,
                    }
                } else if let Some(virt) = self.try_reserve_virtual_wide_hydration_dst(
                    state_pool_rows,
                    lives,
                    local_parent_slot,
                ) {
                    virt
                } else {
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::SnapshotRingFull,
                    );
                    return (false, None);
                }
            };
            let dst_cache_slot = target.cache_slot();
            let Ok(dst_snapshot_row) = usize::try_from(target.dma_row()) else {
                self.reserved_snapshots.remove(&dst_cache_slot);
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::ValidationFailed,
                );
                return (false, None);
            };
            let (refreshed_free_pages, reacquire_policy) =
                self.wide_reacquire_budget(&pool, local_parent_slot, policy);
            pinned = match dm.reacquire_wide_peer_hydration(
                self.rank,
                dst_snapshot_row,
                prompt_blocks,
                prompt_tokens,
                Some(input.ids.as_slice()),
                local_hit_tokens,
                dst_cached_blocks,
                refreshed_free_pages,
                geometry,
                reacquire_policy,
                allow_exact_resume,
            ) {
                Ok(Some(reacquired)) => reacquired,
                Ok(None) => {
                    self.reserved_snapshots.remove(&dst_cache_slot);
                    return (false, None);
                }
                Err(err) => {
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::ValidationFailed,
                    );
                    serve_err!("[  warn  ] Wide P2P hydration re-plan failed: {err:#}");
                    self.reserved_snapshots.remove(&dst_cache_slot);
                    return (false, None);
                }
            };
            if !validate_pinned(&pinned) {
                drop(pinned);
                self.reserved_snapshots.remove(&dst_cache_slot);
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::ValidationFailed,
                );
                return (false, None);
            }
            target
        };
        let dst_slot_i64 = dst_target.cache_slot();
        let dst_dma_row = dst_target.dma_row();

        let hit_tokens = pinned.hit_tokens;
        let hit_blocks = pinned.hit_blocks;
        let needed_pages = pinned.plan.page_copies.len();

        // Pre-lease missing delta pages strictly from already-free VRAM pool
        // headroom (never evicting while holding `WidePeerHydrationPin` and
        // never taking Two-Tier Host-NUMA VMM pages for BAR1 P2P DMA), and
        // clear dirty `KvHygiene::ReuseAsync` pages pre-DMA. Even when
        // `needed_pages == 0` (e.g. an exact-end chained child inside its
        // parent's final partial page), lease an empty 0-page VRAM `PageLease`
        // so `insert_checkpoint_releasing_with_victims_and_chain` accepts the link.
        let (delta_lease, had_dirty_pages) = {
            let mut lease = match pool.lease_in_tier(ember_core::PageTier::Vram, needed_pages) {
                Ok(lease) => lease,
                Err(_) => {
                    drop(pinned);
                    self.reserved_snapshots.remove(&dst_slot_i64);
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::LeaseOrHygieneFailed,
                    );
                    return (false, None);
                }
            };
            let had_dirty = !lease.clear_list().is_empty();
            if had_dirty {
                self.clear_lease_pages(&mut lease);
                if !lease.clear_list().is_empty() {
                    drop(lease);
                    drop(pinned);
                    self.reserved_snapshots.remove(&dst_slot_i64);
                    dm.record_wide_peer_hydration_decline(
                        WidePeerHydrationDeclineReason::LeaseOrHygieneFailed,
                    );
                    return (false, None);
                }
            }
            (Some(lease), had_dirty)
        };

        let leased_slice: &[u64] = delta_lease
            .as_ref()
            .map_or(&[], ember_core::PageLease::pages);
        // When `dst_dma_row` aliases KV pages, ensure the newly leased delta
        // pages do not fall inside that alias range before issuing P2P DMA.
        if let Some(alias) = self.snapshot_alias(dst_dma_row) {
            if leased_slice
                .iter()
                .any(|&p| u32::try_from(p).is_ok_and(|pid| pid >= alias.start && pid < alias.end))
            {
                drop(delta_lease);
                drop(pinned);
                self.reserved_snapshots.remove(&dst_slot_i64);
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::LeaseOrHygieneFailed,
                );
                return (false, None);
            }
        }
        let local_blocks = if parent_slot.is_some() {
            let mut blocks = Vec::with_capacity(expected_parent_pages);
            if let Some((_, _, ref p_pages)) = local_parent {
                for (block_idx, &page_id) in p_pages.iter().enumerate() {
                    if let Ok(p32) = u32::try_from(page_id) {
                        blocks.push((prompt_blocks[block_idx], p32));
                    }
                }
            }
            blocks
        } else {
            Vec::new()
        };
        let resources = match WideHydrationResources::new(self.rank, local_blocks, leased_slice) {
            Ok(res) => res,
            Err(_) => {
                drop(delta_lease);
                drop(pinned);
                self.reserved_snapshots.remove(&dst_slot_i64);
                dm.record_wide_peer_hydration_decline(
                    WidePeerHydrationDeclineReason::LeaseOrHygieneFailed,
                );
                return (false, None);
            }
        };

        self.execute_or_submit_wide_peer_hydration(
            &dm,
            pinned,
            &memory,
            #[cfg(test)]
            &test_backend,
            resources,
            dst_target,
            dst_slot_i64,
            parent_slot,
            delta_lease,
            had_dirty_pages,
            hit_tokens,
            hit_blocks,
            state_arm,
            page_tokens,
            &boot,
            input,
            &local_chain,
            allow_async,
            async_in_flight,
        )
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod virtual_tests;

#[cfg(test)]
mod pinned_tests;

#[cfg(test)]
mod vmm_demote_tests;
