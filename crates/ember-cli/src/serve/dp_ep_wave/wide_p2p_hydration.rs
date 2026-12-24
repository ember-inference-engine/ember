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
    /// `CachedPrefix` at `row`.
    Physical(i64),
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
            Self::Physical(row) => row,
            Self::VirtualViaTransfer { transfer_row, .. } => transfer_row,
        }
    }

    #[inline]
    fn cache_slot(self) -> i64 {
        match self {
            Self::Physical(row) => row,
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
                WideHydrationDstTarget::Physical(row)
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
                    WideHydrationDstTarget::Physical(demoted_row)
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
                WideHydrationDstTarget::Physical(row)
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
                    WideHydrationDstTarget::Physical(demoted_row)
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
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use ember_core::{EpCodec, EpExpertLayout, KvHygiene, PagePool, ParallelismContract};

    use super::*;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerMemoryTable, PeerRankMemory, PeerRowPool};
    use crate::dual_mode::DualModeObservation;
    use crate::prefix_cache::CacheSalt;
    use crate::rank_group::RankWorld;
    use crate::serve::tests::join_restore_serving;
    use crate::session::KvPlane;
    use crate::session_cache::BlockChain;

    pub(super) const PAGE_TOKENS: usize = 128;
    pub(super) const POOL_PAGES: usize = 128;
    pub(super) const SNAP_ROWS: usize = 16;
    pub(super) const MAX_BATCH: usize = 4;
    pub(super) const PLANE_PAGE_BYTES: u64 = 64;
    pub(super) const SNAP_ROW_BYTES: usize = 128;

    pub(super) fn write_kv_page(
        table: &PeerMemoryTable,
        backend: &MockVramPeerBackend,
        rank: usize,
        plane: usize,
        phys: u32,
        bytes: &[u8],
    ) {
        let (va, ctx, len) = table.kv_run_va(rank, plane, phys, 1).expect("kv page va");
        assert_eq!(bytes.len(), len);
        backend.write_bytes(ctx, va, bytes);
    }

    pub(super) fn read_kv_page(
        table: &PeerMemoryTable,
        backend: &MockVramPeerBackend,
        rank: usize,
        plane: usize,
        phys: u32,
    ) -> Vec<u8> {
        let (va, ctx, len) = table.kv_run_va(rank, plane, phys, 1).expect("kv page va");
        backend.read_bytes(ctx, va, len)
    }

    pub(super) fn write_state_row(
        table: &PeerMemoryTable,
        backend: &MockVramPeerBackend,
        rank: usize,
        row: usize,
        bytes: &[u8],
    ) {
        let (va, ctx, len) = table.state_row_va(rank, row).expect("state row va");
        assert_eq!(bytes.len(), len);
        backend.write_bytes(ctx, va, bytes);
    }

    pub(super) fn read_state_row(
        table: &PeerMemoryTable,
        backend: &MockVramPeerBackend,
        rank: usize,
        row: usize,
    ) -> Vec<u8> {
        let (va, ctx, len) = table.state_row_va(rank, row).expect("state row va");
        backend.read_bytes(ctx, va, len)
    }

    pub(super) fn make_mock_world(
        world_size: usize,
    ) -> (
        Arc<RankWorld>,
        Arc<PeerMemoryTable>,
        Arc<MockVramPeerBackend>,
    ) {
        let world =
            RankWorld::with_gate_timeout((0..world_size as i32).collect(), Duration::from_secs(5))
                .expect("4-rank world");
        let contract = ParallelismContract::dp_ep(
            world_size,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP4-EP4 contract")
        .with_dp_ep_narrow_lanes(8)
        .expect("dual-mode narrow cap");
        world
            .install_parallelism(contract)
            .expect("install DP4-EP4 dual-mode contract");
        let dm = world.dual_mode_arc().expect("dual-mode world");
        // Move dual-mode controller into `Wide` mode (exceeding narrow cap).
        let _ = dm.observe_wave(DualModeObservation {
            active_lanes: 32,
            active_fleet_pages: 0,
            pages_per_rank: POOL_PAGES,
            min_peer_free_pages: POOL_PAGES,
            pending_mirror_pages: 0,
        });
        assert_eq!(dm.active_mode(), ExecutionMode::Wide);

        let mut ranks = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let base = (r as u64 + 1) << 32;
            let mut kv_planes = Vec::new();
            for plane in 0..8usize {
                kv_planes.push(KvPlane {
                    va: base + ((plane as u64 + 1) << 24),
                    pages: POOL_PAGES as u64,
                    page_bytes: PLANE_PAGE_BYTES,
                    ..Default::default()
                });
            }
            let state_pool = PeerRowPool {
                base_va: base + (1 << 29),
                row_stride: SNAP_ROW_BYTES as u64,
                rows: SNAP_ROWS,
            };
            ranks.push(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes,
                state_pool,
                state_block_rows: 1,
                histogram_pool: None,
            });
        }
        let table = Arc::new(PeerMemoryTable::new(ranks.clone()).expect("valid mock peer table"));
        for mem in ranks {
            let _ = dm.register_peer_memory(mem).expect("register peer");
        }
        let backend = Arc::new(MockVramPeerBackend::from_memory(&table));
        dm.install_test_backend(Arc::clone(&backend));
        (world, table, backend)
    }

    pub(super) fn make_wide_serving(rank: usize, world: &Arc<RankWorld>, mtp: bool) -> Serving {
        let mut s = join_restore_serving(PAGE_TOKENS);
        s.rank = rank;
        s.test_world = Some(Arc::clone(world));
        s.max_batch = MAX_BATCH;
        s.kv_pool = Some(PagePool::new(POOL_PAGES));
        if let Some(boot) = s.prefix_boot.as_mut() {
            boot.capacity_pages = Some(POOL_PAGES as u64);
        }
        s.mtp = mtp;
        s.prefix_cache = true;
        s.session_cache = true;
        s.deterministic = false;
        s.exact_resume = true;
        s.exact_continue = true;
        crate::serve::tests::declare_restore_graph(&mut s);
        s.contracts.model.graphs.push(ember_core::GraphContract {
            pending_token: Some("request_pending_token".to_string()),
            name: "resume1".to_string(),
            kind: crate::contract_stage::kind::RESUME,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
        assert!(s.prefix_exact(true).unaligned());
        s.slot_lo = MAX_BATCH as i64 + 1;
        s.slot_hi = (SNAP_ROWS - 1) as i64;
        s.snapshot_row_lo = s.slot_lo;
        s.next_slot = s.slot_lo;
        s.snapshot_pages = vec![0..0; SNAP_ROWS];
        s.kv_planes = (0..8)
            .map(|plane| KvPlane {
                va: ((rank as u64 + 1) << 32) + ((plane as u64 + 1) << 24),
                pages: POOL_PAGES as u64,
                page_bytes: PLANE_PAGE_BYTES,
                ..Default::default()
            })
            .collect();
        s
    }

    pub(super) fn make_text_input(tokens: Vec<u32>, cache_salt: Option<CacheSalt>) -> ChatInput {
        ChatInput {
            ids: Arc::new(tokens),
            budget: 64,
            eos: EosPolicy::default(),
            token_stops: Vec::new(),
            sampling: ember_core::stage::Sampling::default(),
            logprobs: None,
            grammar: None,
            packed_grammar: None,
            tool: false,
            native: None,
            reasoning_expected: false,
            session_boundary: 0,
            own_session_boundary: 0,
            replay_anchor: 0,
            structural_shared_boundary: 0,
            exact_end_ok: true,
            shared_head: false,
            images: Vec::new(),
            audio: None,
            media: crate::modality::MediaSpans::default(),
            streaming: false,
            include_usage: false,
            include_timings: false,
            continuous_usage_stats: false,
            test: TestControls::default(),
            cache_salt,
            prefix_requirement: crate::serve::PrefixRequirement::default(),
            n: 1,
        }
    }

    pub(super) fn park_checkpoint_with_vram_pattern(
        serving: &mut Serving,
        table: &PeerMemoryTable,
        backend: &MockVramPeerBackend,
        tokens: &[u32],
        slot: i64,
        cache_salt: Option<CacheSalt>,
        pattern_seed: u8,
    ) -> Vec<i32> {
        let page_tokens = serving.page_tokens;
        let whole_pages = tokens.len() / page_tokens;
        let pool = serving.kv_pool.as_ref().cloned().expect("kv pool");
        let mut lease = pool.lease(whole_pages).expect("lease pages");
        let page_ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        for (logical, &phys) in lease.pages().iter().enumerate() {
            for plane in 0..8usize {
                let mut bytes = vec![0u8; PLANE_PAGE_BYTES as usize];
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = pattern_seed
                        .wrapping_add((logical as u8).wrapping_mul(17))
                        .wrapping_add((plane as u8).wrapping_mul(31))
                        .wrapping_add(i as u8);
                }
                write_kv_page(table, backend, serving.rank, plane, phys as u32, &bytes);
            }
        }
        let mut snap = vec![0u8; SNAP_ROW_BYTES];
        for (i, b) in snap.iter_mut().enumerate() {
            *b = pattern_seed ^ 0xA5 ^ (i as u8);
        }
        write_state_row(table, backend, serving.rank, slot as usize, &snap);

        let boot = serving.prefix_boot.as_ref().cloned().expect("prefix boot");
        let arm = StateArm::staged(serving.mtp);
        let key = store_key_with_salt(
            &boot,
            tokens,
            false,
            &serving.render,
            tokens.len(),
            cache_salt,
        )
        .expect("store key");
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let page_base = page_ids.first().copied().map_or(0, i64::from);
        let now_ms = serving.cache_now_ms();
        let out = insert_checkpoint_releasing_with_victims_and_chain(
            &mut serving.cached,
            page_tokens,
            boot.capacity_pages,
            Some(&serving.continuations),
            now_ms,
            key,
            slot,
            None,
            page_base,
            page_ids.clone(),
            Some(&mut lease),
            0,
            whole_pages,
            arm,
            CHECKPOINTS_PER_CONVERSATION,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
            &mut victims,
            None,
        );
        assert!(matches!(out, StoreOutcome::Stored));
        serving.sync_wide_parked_checkpoints_if_dirty();
        page_ids
    }

    #[test]
    fn wide_p2p_hydration_populates_dst_cache_bit_exact_and_subsequent_hit_is_local() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        // 16 pages = 2,048 tokens parked on rank 0 at slot 6.
        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 100 + i).collect();
        let src_pages =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 6, None, 0x3C);

        // Request arriving on rank 1 extends prefix by 256 tokens (2,304 total).
        let mut prompt = prefix.clone();
        prompt.extend((0..256u32).map(|i| 50_000 + i));
        let input = make_text_input(prompt.clone(), None);

        assert!(r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]));
        assert!(r1.reserved_snapshots.is_empty());

        let dm = world.dual_mode().expect("dm");
        let stats_after_first = dm.wide_peer_hydration_stats();
        assert_eq!(stats_after_first.hits, 1);
        assert_eq!(stats_after_first.pages_copied, 16);
        assert_eq!(stats_after_first.hydrated_tokens, (16 * PAGE_TOKENS) as u64);
        assert_eq!(
            stats_after_first.recompute_avoided_tokens,
            (16 * PAGE_TOKENS) as u64
        );
        assert_eq!(stats_after_first.active_pins, 0);

        // Verify rank 1 now has a resident entry matching `prefix` with bit-exact
        // 8-plane KV bytes and sealed snapshot row bytes.
        let entry = r1.cached.front().expect("hydrated entry on rank 1");
        assert_eq!(entry.key.span(), prefix.len());
        assert_eq!(entry.pages.len(), 16);
        assert_eq!(entry.arm, StateArm::Speculative);
        let dst_slot = entry.slot as usize;
        assert_eq!(
            read_state_row(&table, &backend, 1, dst_slot),
            read_state_row(&table, &backend, 0, 6),
            "sealed snapshot row bytes must match bit-exact"
        );
        for (logical, (&sp, &dp)) in src_pages.iter().zip(entry.pages.iter()).enumerate() {
            for plane in 0..8usize {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dp as u32),
                    read_kv_page(&table, &backend, 0, plane, sp as u32),
                    "KV plane {plane} logical block {logical} mismatch"
                );
            }
        }

        // A second request on rank 1 with the same prefix now hits locally at
        // 0 B P2P (no second hydration attempt).
        let mut prompt2 = prefix;
        prompt2.extend((0..256u32).map(|i| 60_000 + i));
        let input2 = make_text_input(prompt2, None);
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(&input2, &[]));
        assert_eq!(dm.wide_peer_hydration_stats().hits, 1);
    }

    #[test]
    fn wide_p2p_hydration_chains_under_local_parent_with_zero_duplicate_prefix_p2p() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        // Rank 0 holds 16 pages (2,048 tokens). Rank 1 already holds the first
        // 4 pages (512 tokens) locally.
        let prefix16: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 200 + i).collect();
        let prefix4: Vec<u32> = prefix16[..(4 * PAGE_TOKENS)].to_vec();
        let src_pages =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix16, 7, None, 0x55);
        let local4_pages =
            park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &prefix4, 5, None, 0x99);

        let mut prompt = prefix16.clone();
        prompt.extend((0..128u32).map(|i| 70_000 + i));
        let input = make_text_input(prompt, None);

        let free_before = r1.kv_pool.as_ref().unwrap().free_pages();
        assert!(r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]));
        let free_after = r1.kv_pool.as_ref().unwrap().free_pages();
        // Only the 12 missing delta pages should be leased from `r1`'s pool.
        assert_eq!(free_before - free_after, 12);

        let dm = world.dual_mode().expect("dm");
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.cached_blocks_reused, 4);
        assert_eq!(st.pages_copied, 12);
        assert_eq!(st.hydrated_tokens, (16 * PAGE_TOKENS) as u64);
        assert_eq!(st.recompute_avoided_tokens, (12 * PAGE_TOKENS) as u64);

        let child = r1.cached.front().expect("hydrated child on rank 1");
        assert_eq!(child.parent_slot(), Some(5));
        assert_eq!(&child.pages[..4], local4_pages.as_slice());
        assert_eq!(child.pages.len(), 16);
        for (&dp, &sp) in child.pages[4..16].iter().zip(&src_pages[4..16]) {
            for plane in 0..8usize {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dp as u32),
                    read_kv_page(&table, &backend, 0, plane, sp as u32)
                );
            }
        }
    }

    #[test]
    fn wide_p2p_hydration_respects_cache_salt_and_deterministic_and_exact_continue_gates() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        let salt_a = CacheSalt::from_raw("tenant-alpha").expect("salt a");
        let salt_b = CacheSalt::from_raw("tenant-beta").expect("salt b");
        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS + 37) as u32)
            .map(|i| 300 + i)
            .collect();
        let src_pages = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &prefix,
            6,
            Some(salt_a),
            0x21,
        );

        let mut prompt = prefix.clone();
        prompt.extend((0..128u32).map(|i| 80_000 + i));

        // Different salt and unsalted must never match tenant-alpha's checkpoint.
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(prompt.clone(), Some(salt_b)),
            &[]
        ));
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt.clone(), None), &[])
        );

        // `--deterministic` must decline even for matching salt.
        r1.deterministic = true;
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(prompt.clone(), Some(salt_a)),
            &[]
        ));
        r1.deterministic = false;

        // Without `--exact-continue`, an unaligned checkpoint must decline.
        r1.exact_continue = false;
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(prompt.clone(), Some(salt_a)),
            &[]
        ));
        r1.exact_continue = true;

        // Matching salt with `--exact-continue` hydrates both the 12 whole pages
        // and the snapshot row carrying the 37-token partial tail page bit-exact.
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, Some(salt_a)), &[])
        );
        let entry = r1.cached.front().unwrap();
        assert_eq!(entry.key.cache_salt(), Some(salt_a));
        assert_eq!(entry.key.span(), prefix.len());
        assert_eq!(entry.pages.len(), 12);
        assert_eq!(
            read_state_row(&table, &backend, 1, entry.slot as usize),
            read_state_row(&table, &backend, 0, 6)
        );
        for (logical, (&sp, &dp)) in src_pages.iter().zip(entry.pages.iter()).enumerate() {
            for plane in 0..8usize {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dp as u32),
                    read_kv_page(&table, &backend, 0, plane, sp as u32),
                    "unaligned KV plane {plane} logical block {logical} mismatch"
                );
            }
        }
    }

    #[test]
    fn wide_p2p_reclaim_leaves_room_for_packed_restore_tail() {
        let (world, table, backend) = make_mock_world(4);
        let mut owner = make_wide_serving(0, &world, true);
        let mut dst = make_wide_serving(1, &world, true);
        let mut prompt: Vec<u32> = (0..(12 * PAGE_TOKENS + 37) as u32).collect();
        park_checkpoint_with_vram_pattern(&mut owner, &table, &backend, &prompt, 6, None, 0x21);

        // 11 free + two one-page victims + 64 spare reclaimable pages.
        // Reclaiming only one victim makes reacquisition fail at 12 < 13.
        let pool = dst.kv_pool.as_ref().cloned().unwrap();
        let filler = vec![99_999; 64 * PAGE_TOKENS];
        park_checkpoint_with_vram_pattern(&mut dst, &table, &backend, &filler, 6, None, 0x31);
        for key in [1, 2] {
            let lease = pool.lease(1).unwrap();
            let pid = lease.pages()[0] as u32;
            dst.peer_block_cache.insert([key; 16], pid, Some(lease));
        }
        let _held = pool.lease(POOL_PAGES - 77).unwrap();
        assert_eq!(pool.tier_stats().vram_free, 11);
        let span = prompt.len();
        prompt.extend(80_000..80_128);
        assert!(dst.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]));
        let entry = dst.cached.iter().find(|e| e.key.span() == span).unwrap();
        assert_eq!(entry.pages.len(), 12);
        assert_eq!(pool.tier_stats().vram_free, 1);
        assert!(dst.peer_block_cache.is_empty());
        assert_eq!(
            read_state_row(&table, &backend, 1, entry.slot as usize),
            read_state_row(&table, &backend, 0, 6)
        );
    }

    #[test]
    fn owner_clear_released_entries_defers_until_peer_p2p_pin_releases() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 400 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x77);

        let dm = world.dual_mode_arc().expect("dm");
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let pinned = dm
            .acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
            .expect("pinned");
        assert!(r0.is_slot_p2p_pinned(8));

        let released_entry = r0.cached.pop_front().expect("entry");
        let evicted_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let evicted_flag_bg = Arc::clone(&evicted_flag);
        let dm_bg = Arc::clone(&dm);
        let handle = std::thread::spawn(move || {
            // Simulate owner-side retirement waiting on `(rank 0, slot 8)` while
            // rank 1 holds `WidePeerHydrationPin`.
            let mut spins = 0u32;
            while dm_bg.try_retire_parked_slot_for_eviction(0, 8)
                == EvictionRetireOutcome::PinnedByPeer
            {
                spins = spins.wrapping_add(1);
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            evicted_flag_bg.store(true, std::sync::atomic::Ordering::Release);
        });

        // Wait until the owner hits at least one `PinnedByPeer` deferral.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while dm.wide_peer_hydration_stats().evictions_deferred_by_pin == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "owner eviction thread did not observe PinnedByPeer"
            );
            std::thread::yield_now();
        }
        assert!(
            !evicted_flag.load(std::sync::atomic::Ordering::Acquire),
            "owner must not retire slot 8 while peer pin is held"
        );

        // Releasing the peer pin unblocks the owner immediately.
        pinned.pin.release();
        handle.join().expect("owner thread");
        assert!(evicted_flag.load(std::sync::atomic::Ordering::Acquire));
        assert!(!r0.is_slot_p2p_pinned(8));
        // Now calling `clear_released_entries` on `r0` completes cleanly.
        r0.clear_released_entries(vec![released_entry]);
    }

    #[test]
    fn wide_p2p_hydration_clears_reuse_async_dirty_pages_and_fails_closed_on_clear_error() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};

        struct FailingClearDevice {
            calls: Arc<AtomicUsize>,
        }
        impl crate::session::KvClearDevice for FailingClearDevice {
            fn clear_bytes(&self, _va: u64, _len: usize) -> Result<()> {
                bail!("unexpected sync clear under ReuseAsync")
            }
            fn fence_stream(&self, _stream: u64) -> Result<()> {
                Ok(())
            }
            fn supports_async_clear(&self) -> bool {
                true
            }
            fn clear_bytes_on(&self, _stream: u64, _va: u64, _len: usize) -> Result<()> {
                self.calls.fetch_add(1, AtomicOrd::Relaxed);
                bail!("injected reuse-async clear failure")
            }
        }

        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.hygiene = KvHygiene::ReuseAsync;
        r1.kv_pool = Some(PagePool::with_hygiene(POOL_PAGES, KvHygiene::ReuseAsync));

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 500 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 6, None, 0x42);

        // Dirty every page in `r1`'s pool by leasing and dropping them under
        // ReuseAsync hygiene.
        let pool1 = r1.kv_pool.as_ref().cloned().expect("pool1");
        {
            let _dirty = pool1.lease(POOL_PAGES).expect("dirty all pages");
        }
        let clear_calls = Arc::new(AtomicUsize::new(0));
        r1.clear_probe = Some(Rc::new(FailingClearDevice {
            calls: Arc::clone(&clear_calls),
        }));

        let mut prompt = prefix.clone();
        prompt.extend((0..128u32).map(|i| 90_000 + i));
        let input = make_text_input(prompt, None);

        // Must reach `clear_lease_pages` and fail closed: no partial hydration,
        // no leaked pages, no leaked reserved snapshot row, no leaked peer pin.
        let free_before = pool1.free_pages();
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]));
        assert!(
            clear_calls.load(AtomicOrd::Relaxed) > 0,
            "expected pre-DMA ReuseAsync clear attempt before failing closed"
        );
        assert_eq!(pool1.free_pages(), free_before);
        assert!(r1.reserved_snapshots.is_empty());
        assert_eq!(
            world
                .dual_mode()
                .unwrap()
                .wide_peer_hydration_stats()
                .active_pins,
            0
        );
        assert_eq!(
            world.dual_mode().unwrap().wide_peer_hydration_stats().hits,
            0
        );

        // Also verify tight free-page headroom (< 64 free pages after copy)
        // declines cleanly without acquiring any clear calls or leaking pins.
        let _hold = pool1.lease(POOL_PAGES - 64).expect("hold headroom");
        let calls_before = clear_calls.load(AtomicOrd::Relaxed);
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]));
        assert_eq!(clear_calls.load(AtomicOrd::Relaxed), calls_before);
        assert!(r1.reserved_snapshots.is_empty());
    }

    #[test]
    fn wide_p2p_hydration_skips_bypasses_cache_and_allows_safe_snapshot_alias() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 600 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 6, None, 0x63);

        let mut prompt = prefix.clone();
        prompt.extend((0..128u32).map(|i| 95_000 + i));

        // 1. Cache-bypassing requests (`input.test.bypasses_cache()`) must
        //    decline with zero hydration, zero cache insertions, and zero pins.
        let mut bypass_input = make_text_input(prompt.clone(), None);
        bypass_input.test = TestControls::default().self_test_window(true);
        assert!(bypass_input.test.bypasses_cache());
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(&bypass_input, &[]));
        assert!(r1.cached.is_empty());
        assert_eq!(
            world.dual_mode().unwrap().wide_peer_hydration_stats().hits,
            0
        );

        // 2. When snapshot rows alias KV pages, rows whose alias overlaps a
        //    protected live page are skipped while safe non-overlapping alias
        //    rows hydrate cleanly.
        let protected_page: u32 = 90;
        let (conn, _client) = crate::serve::tests::pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.pages = vec![protected_page as i32];
        // Configure `slot_lo` (5) to alias protected page 90..91, and `slot_lo + 1`
        // (6) to alias an unused page range 120..121 (above the first 12 leased pages).
        r1.snapshot_pages = vec![0..0; SNAP_ROWS];
        r1.snapshot_pages[0] = protected_page..(protected_page + 1);
        r1.snapshot_pages[1] = 120..121;
        r1.next_slot = r1.slot_lo;

        let normal_input = make_text_input(prompt, None);
        assert!(r1.try_hydrate_wide_peer_prefix_for_input(&normal_input, &[live]));
        let entry = r1.cached.front().expect("hydrated into safe alias row");
        assert_eq!(
            entry.slot,
            r1.slot_lo + 1,
            "must skip slot_lo (aliased to protected live page 90) and pick safe alias row slot_lo + 1"
        );
    }

    #[test]
    fn single_authoritative_parked_sync_survives_interleaved_wide_and_epoch_evictions() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        let prefix_a: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 1_000 + i).collect();
        let prefix_b: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 20_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_a, 6, None, 0x11);
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_b, 7, None, 0x22);

        // Interleave epoch sync (`sync_parked_checkpoints_to_dual_mode`) and Wide
        // dirty sync (`sync_wide_parked_checkpoints_if_dirty`), then evict only
        // prefix_b (slot 7) and sync from both paths: surviving prefix_a (slot 6)
        // must NEVER vanish from cross-rank lookup.
        let dm = world.dual_mode_arc().expect("dm");
        let mut epoch = super::super::dual_mode_step::DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        r0.sync_parked_checkpoints_to_dual_mode(&mut epoch);
        r0.sync_wide_parked_checkpoints_if_dirty();

        // Evict only slot 7 (`prefix_b`), keeping slot 6 (`prefix_a`).
        let pos = r0
            .cached
            .iter()
            .position(|e| e.slot == 7)
            .expect("slot 7 cached");
        let evicted = vec![r0.cached.remove(pos).expect("remove slot 7")];
        r0.clear_released_entries(evicted);
        r0.sync_parked_checkpoints_to_dual_mode(&mut epoch);
        r0.sync_wide_parked_checkpoints_if_dirty();

        let mut prompt_a = prefix_a.clone();
        prompt_a.extend((0..128u32).map(|i| 99_000 + i));
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_a, None), &[]),
            "surviving checkpoint prefix_a must remain visible after interleaved epoch + Wide eviction sync"
        );
        let mut prompt_b = prefix_b;
        prompt_b.extend((0..128u32).map(|i| 99_500 + i));
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_b, None), &[]),
            "evicted checkpoint prefix_b must be pruned"
        );
    }

    #[test]
    fn admission_call_sites_hydrate_wide_peer_prefix_on_initial_wave_and_deferred_join() {
        let (world, table, backend) = make_mock_world(4);
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: MAX_BATCH,
            page_tokens: PAGE_TOKENS,
            mtp: true,
            ..Default::default()
        };
        let setup_sim = |rank: usize| {
            let mut s = crate::serve::sim4::sim::sim_serving(&cfg, rank, &world);
            s.kv_pool = Some(PagePool::new(POOL_PAGES));
            if let Some(boot) = s.prefix_boot.as_mut() {
                boot.capacity_pages = Some(POOL_PAGES as u64);
            }
            s.prefix_cache = true;
            s.session_cache = true;
            s.deterministic = false;
            s.slot_lo = MAX_BATCH as i64 + 1;
            s.slot_hi = (SNAP_ROWS - 1) as i64;
            s.snapshot_row_lo = s.slot_lo;
            s.next_slot = s.slot_lo;
            s.snapshot_pages = vec![0..0; SNAP_ROWS];
            s.kv_planes = (0..8)
                .map(|plane| KvPlane {
                    va: ((rank as u64 + 1) << 32) + ((plane as u64 + 1) << 24),
                    pages: POOL_PAGES as u64,
                    page_bytes: PLANE_PAGE_BYTES,
                    ..Default::default()
                })
                .collect();
            s
        };
        let mut r0 = setup_sim(0);
        let mut r1 = setup_sim(1);
        let mut r2 = setup_sim(2);

        // Build a real tokenized prompt of ~12-20 pages (fitting cleanly inside
        // the 128-page mock pool while keeping >= 64 free headroom pages) so
        // both `admit_dp_ep_initial_wave` and `admit_deferred_dp_ep_joins` parse
        // the exact same prefix tokens that Rank 0 parks.
        let shared_text =
            "Shared DP4-EP4 coding harness preamble and repository context. ".repeat(24);
        let body_wave = serde_json::json!({
            "messages": [
                {"role": "system", "content": shared_text},
                {"role": "user", "content": "Solve initial wave task alpha."}
            ],
            "max_tokens": 8,
            "temperature": 0.0,
        });
        let body_join = serde_json::json!({
            "messages": [
                {"role": "system", "content": shared_text},
                {"role": "user", "content": "Solve deferred join task beta."}
            ],
            "max_tokens": 8,
            "temperature": 0.0,
        });
        let wave_input = crate::serve::chat::chat_input(
            &r0,
            r0.tokenizer.as_ref(),
            &body_wave,
            "/v1/chat/completions",
        )
        .expect("wave chat_input");
        let join_input = crate::serve::chat::chat_input(
            &r0,
            r0.tokenizer.as_ref(),
            &body_join,
            "/v1/chat/completions",
        )
        .expect("join chat_input");
        let common_len = wave_input
            .ids
            .iter()
            .zip(join_input.ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let aligned_prefix_len = (common_len / PAGE_TOKENS) * PAGE_TOKENS;
        assert!(
            aligned_prefix_len >= 8 * PAGE_TOKENS,
            "expected >= 8 shared pages, got {aligned_prefix_len} tokens"
        );
        let shared_prefix = wave_input.ids[..aligned_prefix_len].to_vec();

        // Park the shared prefix on Rank 0 ONLY (Ranks 1 and 2 start cold).
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &shared_prefix,
            6,
            None,
            0x71,
        );
        assert!(r1.cached.is_empty());
        assert!(r2.cached.is_empty());

        // 1. Initial-wave admission on Rank 1 (`host_return.rs:43-44`):
        //    `admit_dp_ep_initial_wave` must hydrate from Rank 0 before local
        //    admission so the admitted lane restores `prefix_len == aligned_prefix_len`.
        let (conn1, _client1) = crate::serve::tests::pair();
        let cand = WaveCandidate {
            stamp: RequestStamp::now(),
            session: None,
            conn: conn1,
            req: Arc::new(body_wave),
            reply: LaneReply::Chat,
            input: wave_input,
            ownership: PrefixOwnership::Single,
            page_base: 0,
            enqueued_at: std::time::Instant::now(),
        };
        let wave_lives = r1.admit_dp_ep_initial_wave(vec![cand], 0);
        assert_eq!(wave_lives.len(), 1);
        assert_eq!(
            wave_lives[0].resume.prefix_len, aligned_prefix_len,
            "initial wave on Rank 1 must hit peer-hydrated prefix"
        );

        // 2. Deferred-join admission on Rank 2 (`deferred_joins.rs:517,646`):
        //    `admit_deferred_dp_ep_joins` must hydrate from Rank 0 before
        //    `admit_prepared_dp_ep_join` so the joined lane hits the same prefix.
        let (conn2, _client2) = crate::serve::tests::pair();
        let mut joins = std::collections::VecDeque::from([DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: conn2.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&body_join).unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        }]);
        let mut join_lives = Vec::new();
        let admitted = r2.admit_deferred_dp_ep_joins(&mut joins, &mut join_lives, &mut Vec::new());
        assert_eq!(admitted, 1);
        assert_eq!(join_lives.len(), 1);
        assert_eq!(
            join_lives[0].resume.prefix_len, aligned_prefix_len,
            "deferred join on Rank 2 must hit peer-hydrated prefix"
        );
        assert_eq!(
            world.dual_mode().unwrap().wide_peer_hydration_stats().hits,
            2,
            "expected exactly 2 Wide P2P hydrations (Rank 1 initial wave + Rank 2 deferred join)"
        );
    }

    #[test]
    fn invalidate_prefix_entry_defers_kv_page_release_until_peer_p2p_pin_drops() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 600 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x55);
        let pool = r0.kv_pool.as_ref().expect("kv_pool").clone();
        let free_before = pool.free_pages();

        let dm = world.dual_mode_arc().expect("dm");
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let pinned = dm
            .acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
            .expect("pinned");
        assert!(r0.is_slot_p2p_pinned(8));

        let dm_bg = Arc::clone(&dm);
        let pool_bg = pool.clone();
        let handle = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while dm_bg.wide_peer_hydration_stats().evictions_deferred_by_pin == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "invalidate_prefix_entry did not wait on active peer P2P pin"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                pool_bg.free_pages(),
                free_before,
                "KV pages were returned to PagePool while peer P2P pin was still active"
            );
            drop(pinned);
        });

        r0.invalidate_prefix_entry(8, "test p2p pin barrier");
        handle.join().expect("pin releaser thread");

        assert!(r0.cached.is_empty());
        assert!(!r0.is_slot_p2p_pinned(8));
        assert_eq!(pool.free_pages(), free_before + 12);
    }

    #[test]
    fn poisoned_finalizer_and_wave_abort_defer_kv_page_release_until_peer_p2p_pin_drops() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 700 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x66);
        let pool = r0.kv_pool.as_ref().expect("kv_pool").clone();
        let free_before = pool.free_pages();

        // Simulate an active local reader + peer P2P pin on slot 8, then poison slot 8.
        r0.cached.front_mut().expect("entry").claim_reader();
        let dm = world.dual_mode_arc().expect("dm");
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let pinned = dm
            .acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
            .expect("pinned");
        r0.invalidate_prefix_entry(8, "deferred while local reader active");
        assert_eq!(r0.cached.len(), 1);
        assert!(r0.cached[0].poisoned);
        assert!(r0.is_slot_p2p_pinned(8));

        let dm_bg = Arc::clone(&dm);
        let pool_bg = pool.clone();
        let handle = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while dm_bg.wide_peer_hydration_stats().evictions_deferred_by_pin == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "prefix_finish_hit did not wait on active peer P2P pin before dropping poisoned entry"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                pool_bg.free_pages(),
                free_before,
                "poisoned entry freed KV pages while peer P2P pin was active"
            );
            drop(pinned);
        });

        // Unpinning the last local reader retires the poisoned entry, which must
        // drain the active peer P2P pin before dropping its KV PageLease.
        r0.prefix_finish_hit(None, prefix.len(), 8, 9);
        handle.join().expect("pin releaser thread");

        assert!(r0.cached.is_empty());
        assert!(!r0.is_slot_p2p_pinned(8));
        assert_eq!(pool.free_pages(), free_before + 12);

        // Repeat for wave-abort lease release (`release_lease_pairs_releasing` + `retire_p2p_pinned_entries`).
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x67);
        let free_before_abort = pool.free_pages();
        r0.cached.front_mut().expect("entry").claim_reader();
        let pinned2 = dm
            .acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
            .expect("pinned2");
        r0.invalidate_prefix_entry(8, "deferred before wave abort");
        let defer_before = dm.wide_peer_hydration_stats().evictions_deferred_by_pin;

        let dm_bg2 = Arc::clone(&dm);
        let pool_bg2 = pool.clone();
        let handle2 = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while dm_bg2.wide_peer_hydration_stats().evictions_deferred_by_pin <= defer_before {
                assert!(
                    std::time::Instant::now() < deadline,
                    "wave-abort release path did not wait on active peer P2P pin"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                pool_bg2.free_pages(),
                free_before_abort,
                "wave abort freed poisoned KV pages while peer P2P pin was active"
            );
            drop(pinned2);
        });

        let mut released = Vec::new();
        let (retired, _) = crate::serve::cache::release_lease_pairs_releasing(
            &[(8, 9)],
            &mut r0.cached,
            &mut r0.reserved_snapshots,
            &mut released,
        );
        assert_eq!(retired, 1);
        assert_eq!(released.len(), 1);
        r0.retire_p2p_pinned_entries(&released);
        drop(released);
        handle2.join().expect("pin releaser thread 2");

        assert!(r0.cached.is_empty());
        assert_eq!(pool.free_pages(), free_before_abort + 12);
    }

    #[test]
    fn try_retire_parked_slot_for_mutation_rejects_pinned_and_resync_republishes() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 800 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x88);

        let dm = world.dual_mode_arc().expect("dm");
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let acquire = || {
            dm.acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
        };

        let pinned = acquire().expect("pinned");
        assert!(
            !r0.try_retire_parked_slot_for_mutation(8),
            "must refuse mutation retirement while peer holds BAR1 P2P pin"
        );
        drop(pinned);

        assert!(
            r0.try_retire_parked_slot_for_mutation(8),
            "must atomically retire unpinned slot before mutation"
        );
        assert!(
            acquire().is_none(),
            "retired slot must be invisible to sibling ranks immediately"
        );

        // If a subsequent overflow copy fails, resync republishes the intact slot.
        r0.resync_wide_parked_checkpoints();
        assert!(
            acquire().is_some(),
            "resync_wide_parked_checkpoints must republish the surviving hot slot"
        );
    }

    #[test]
    fn hit_reuses_entry_row_refuses_p2p_pinned_slot_and_retires_unpinned_slot() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 900 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 8, None, 0x99);
        // Make the entry non-chained so `hit_reuses_entry_row` is eligible.
        r0.cached.front_mut().expect("entry").link = None;

        let dm = world.dual_mode_arc().expect("dm");
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let acquire = || {
            dm.acquire_wide_peer_hydration(
                1,
                9,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
        };

        let pinned = acquire().expect("pinned");
        let entry_ref = r0.cached.front().expect("entry");
        assert!(
            !r0.hit_reuses_entry_row(
                entry_ref,
                false,
                PrefixRoute::ChatCompletions,
                crate::serve::PrefixOwnership::Single,
            ),
            "must refuse in-place row reuse while sibling rank holds BAR1 P2P pin"
        );
        drop(pinned);

        let entry_ref = r0.cached.front().expect("entry");
        assert!(
            r0.hit_reuses_entry_row(
                entry_ref,
                false,
                PrefixRoute::ChatCompletions,
                crate::serve::PrefixOwnership::Single,
            ),
            "must permit in-place row reuse once peer P2P pin drops"
        );
        assert!(
            acquire().is_none(),
            "hit_reuses_entry_row must atomically retire slot from DualModeWorldState before reuse"
        );
    }

    #[test]
    fn wide_p2p_hydration_leases_vram_only_and_chains_zero_page_exact_tail() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r0.exact_continue = true;
        r1.exact_continue = true;

        // 1. Two-Tier VMM pool on Rank 1: 4 VRAM pages + 64 Host-VMM pages.
        //    Rank 0 parks a 12-page checkpoint; Rank 1 has only 4 VRAM pages free
        //    (despite 64 Host-VMM pages free), so Wide P2P MUST refuse rather than
        //    leasing Host-VMM pages as BAR1 P2P destinations.
        let tiered_pool = ember_core::PagePool::with_tiers(
            4,
            64,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        r1.kv_pool = Some(tiered_pool.clone());

        let parent_prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 1100 + i).collect();
        let mut exact_child_prefix = parent_prefix.clone();
        exact_child_prefix.extend((0..37u32).map(|i| 5000 + i));
        let mut prompt = exact_child_prefix.clone();
        prompt.extend((0..20u32).map(|i| 6000 + i));

        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &exact_child_prefix,
            6,
            None,
            0xaa,
        );
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt.clone(), None), &[]),
            "Wide P2P hydration must refuse when VRAM tier has < needed_pages even if Host-VMM has headroom"
        );
        assert_eq!(tiered_pool.tier_stats().host_vmm_in_use, 0);

        // 2. Exact-end chained child inside local parent's final partial page
        //    (`needed_pages == 0`, `parent_slot.is_some()`): restore full VRAM pool on
        //    Rank 1, park the 12-page local parent on Rank 1 at slot 6, then hydrate
        //    the 12-page + 37-token exact child from Rank 0. Must succeed with a
        //    0-page VRAM lease and chain under parent slot 6 on a distinct slot.
        r1.kv_pool = Some(ember_core::PagePool::new(POOL_PAGES));
        let _ = park_checkpoint_with_vram_pattern(
            &mut r1,
            &table,
            &backend,
            &parent_prefix,
            6,
            None,
            0xab,
        );
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input_with_policy(
                &make_text_input(prompt, None),
                &[],
                WidePeerHydrationPolicy {
                    min_gain_tokens: 16,
                    ..WidePeerHydrationPolicy::default()
                },
            ),
            "exact-end child with needed_pages == 0 must hydrate and chain cleanly under local parent"
        );
        let dm = world.dual_mode().expect("dm");
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.pages_copied, 0);
        assert_eq!(st.cached_blocks_reused, 12);
        assert_eq!(st.hydrated_tokens, exact_child_prefix.len() as u64);
        assert_eq!(st.recompute_avoided_tokens, 37);
        let child = r1
            .cached
            .iter()
            .find(|e| e.key.span() == exact_child_prefix.len())
            .expect("hydrated exact-end child");
        assert_eq!(child.parent_slot(), Some(6));
        assert_ne!(child.slot, 6);
        assert!(child.lease.is_some());
    }

    #[test]
    fn wide_p2p_hydration_rejects_checkpoint_exceeding_capacity_pages_before_dma() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        // Cap Rank 1's session cache at 8 pages while Rank 0 parks a 16-page checkpoint.
        if let Some(boot) = r1.prefix_boot.as_mut() {
            boot.capacity_pages = Some(8);
        }

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 900 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 6, None, 0x33);
        let mut prompt = prefix;
        prompt.extend((0..128u32).map(|i| 80_000 + i));
        let input = make_text_input(prompt, None);

        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]),
            "peer checkpoint larger than destination capacity_pages must be rejected pre-DMA"
        );
        let st = world.dual_mode().expect("dm").wide_peer_hydration_stats();
        assert_eq!(st.hits, 0);
        assert_eq!(st.bytes_copied, 0);
        assert_eq!(st.hydrated_tokens, 0);
        assert_eq!(st.recompute_avoided_tokens, 0);
        assert_eq!(st.active_pins, 0);
    }

    #[test]
    fn wide_p2p_hydration_full_hot_ring_does_not_spuriously_demote_on_miss_and_demotes_once_on_hit()
    {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        // Give rank 1 plenty of KV headroom so only the hot snapshot ring
        // (`slot_lo=5 ..= slot_hi=15`, 11 rows) is saturated.
        r1.kv_pool = Some(PagePool::new(512));
        if let Some(boot) = r1.prefix_boot.as_mut() {
            boot.capacity_pages = Some(512);
        }
        // Park an unaligned 12-page + 37-token checkpoint on rank 0 at slot 6.
        let peer_prefix: Vec<u32> = (0..(12 * PAGE_TOKENS + 37) as u32)
            .map(|i| 4_000 + i)
            .collect();
        let src_pages = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &peer_prefix,
            6,
            None,
            0x5A,
        );

        // Saturate EVERY hot snapshot row on rank 1 (`5..=15`) with distinct
        // 1-page cached prefixes, and install `--snapshot-overflow` above top=15.
        let ring_lo = r1.slot_lo;
        let ring_hi = r1.slot_hi;
        for slot in ring_lo..=ring_hi {
            let local_toks: Vec<u32> = (0..PAGE_TOKENS as u32)
                .map(|i| 900_000 + (slot as u32) * 1024 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &local_toks,
                slot,
                None,
                (slot as u8).wrapping_mul(7),
            );
        }
        let hot_count = (ring_hi - ring_lo + 1) as usize;
        assert_eq!(r1.cached.len(), hot_count);
        r1.overflow = Some(
            crate::serve::snapshot_overflow::SnapshotOverflow::new(
                8,
                8,
                ring_hi,
                &[],
                SNAP_ROW_BYTES as u64,
            )
            .expect("mock overflow tier"),
        );

        // 1. Cold/unmatched arrival on a 100%-full hot ring MUST perform ZERO
        //    demotions and leave every hot row intact in the package ring.
        let cold_prompt: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
            .map(|i| 700_000 + i)
            .collect();
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(cold_prompt, None), &[])
        );
        assert_eq!(
            r1.overflow.as_ref().unwrap().demotions,
            0,
            "cold/unmatched Wide arrival must not spuriously demote any hot snapshot row"
        );
        assert!(
            r1.cached.iter().all(|e| !r1.overflow_virtual(e.slot)),
            "all hot rows must remain in the hot ring after an unmatched arrival"
        );
        assert!(r1.reserved_snapshots.is_empty());

        // 2. Peer-matching prompt rejected by post-acquire validation
        //    (`exact_continue == false` vs unaligned peer checkpoint) MUST ALSO
        //    perform ZERO demotions and leak ZERO pins.
        let mut match_prompt = peer_prefix.clone();
        match_prompt.extend((0..128u32).map(|i| 800_000 + i));
        r1.exact_continue = false;
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(match_prompt.clone(), None),
            &[]
        ));
        assert_eq!(
            r1.overflow.as_ref().unwrap().demotions,
            0,
            "declined unaligned peer match must not spuriously demote any hot row"
        );
        assert_eq!(
            world
                .dual_mode()
                .unwrap()
                .wide_peer_hydration_stats()
                .active_pins,
            0
        );
        r1.exact_continue = true;

        // 3. With `overflow == None` and hot ring 100% full, a matching arrival
        //    declines cleanly with zero leaked pins or reserved rows.
        let saved_overflow = r1.overflow.take();
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(match_prompt.clone(), None),
            &[]
        ));
        assert!(r1.reserved_snapshots.is_empty());
        assert_eq!(
            world
                .dual_mode()
                .unwrap()
                .wide_peer_hydration_stats()
                .active_pins,
            0
        );
        r1.overflow = saved_overflow;

        // 4. With `overflow == Some(...)` and `exact_continue == true`, a
        //    confirmed peer match drops the probe pin before demoting, demotes
        //    EXACTLY ONE hot row, and hydrates bit-exact into the freed row.
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(match_prompt, None), &[])
        );
        assert_eq!(
            r1.overflow.as_ref().unwrap().demotions,
            1,
            "confirmed peer match on full hot ring should demote exactly one hot row"
        );
        let virtual_entries = r1
            .cached
            .iter()
            .filter(|e| r1.overflow_virtual(e.slot))
            .count();
        assert_eq!(virtual_entries, 1);
        assert!(r1.reserved_snapshots.is_empty());
        let dm = world.dual_mode().unwrap();
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.active_pins, 0);

        let hydrated = r1
            .cached
            .iter()
            .find(|e| e.key.span() == peer_prefix.len())
            .expect("hydrated entry in freed hot row");
        assert!(
            hydrated.slot >= ring_lo && hydrated.slot <= ring_hi,
            "hydrated checkpoint must occupy the freed physical hot row"
        );
        assert_eq!(
            read_state_row(&table, &backend, 1, hydrated.slot as usize),
            read_state_row(&table, &backend, 0, 6)
        );
        for (logical, (&sp, &dp)) in src_pages.iter().zip(hydrated.pages.iter()).enumerate() {
            for plane in 0..8usize {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dp as u32),
                    read_kv_page(&table, &backend, 0, plane, sp as u32),
                    "demote-then-hydrate KV plane {plane} logical block {logical} mismatch"
                );
            }
        }
    }

    #[test]
    fn ring_bitset_and_free_row_finder_match_naive_oracle() {
        // 1. Exhaustive RingBitset parity across inline (<= 4096) & heap (> 4096)
        //    edge lengths and word boundaries.
        for &len in &[0usize, 1, 2, 63, 64, 65, 127, 128, 129, 4096, 4097, 4200] {
            let mut bits = RingBitset::new(len);
            let mut oracle = vec![false; len];
            // Populate deterministic pseudo-random ranges + single bits.
            let mut rng = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            let next_u64 = |state: &mut u64| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            if len > 0 {
                // Fill almost everything except a few sparse clear bits to stress
                // multi-word scans and wraparound.
                bits.mark_range(0, len);
                oracle.fill(true);
                let mut rebuilt = RingBitset::new(len);
                let mut rebuilt_oracle = vec![false; len];
                let clear_positions: Vec<usize> = (0..5)
                    .map(|_| (next_u64(&mut rng) as usize) % len)
                    .collect();
                for (i, slot) in rebuilt_oracle.iter_mut().enumerate() {
                    if !clear_positions.contains(&i) {
                        rebuilt.set(i);
                        *slot = true;
                    }
                }
                for start in [0, 1, 63.min(len - 1), 64.min(len - 1), len / 2, len - 1] {
                    let expected = (0..len)
                        .map(|d| (start + d) % len)
                        .find(|&idx| !rebuilt_oracle[idx]);
                    assert_eq!(
                        rebuilt.first_clear_wrapping(start),
                        expected,
                        "first_clear_wrapping mismatch for len={len} start={start}"
                    );
                }
                // All-set must return None.
                assert_eq!(bits.first_clear_wrapping(0), None);
                assert_eq!(bits.first_clear_wrapping(len - 1), None);

                // Range mark + range query parity across word boundaries.
                let mut rb = RingBitset::new(len);
                let mut ro = vec![false; len];
                for _ in 0..24 {
                    let a = (next_u64(&mut rng) as usize) % len;
                    let b = a + ((next_u64(&mut rng) as usize) % (len - a + 1)).min(150);
                    rb.mark_range(a, b);
                    for v in &mut ro[a..b] {
                        *v = true;
                    }
                }
                for _ in 0..64 {
                    let a = (next_u64(&mut rng) as usize) % len;
                    let b = a + ((next_u64(&mut rng) as usize) % (len - a + 1)).min(200);
                    let expected_any = ro[a..b].iter().any(|&v| v);
                    assert_eq!(
                        rb.any_in_range(a, b),
                        expected_any,
                        "any_in_range mismatch for len={len} range={a}..{b}"
                    );
                }
            } else {
                assert_eq!(bits.first_clear_wrapping(0), None);
                assert!(!bits.any_in_range(0, 0));
            }
        }

        // 2. `find_free_wide_hydration_snapshot_row` oracle parity across
        //    no-alias, dense-bitset alias, and sparse >1M-page BTreeSet fallback.
        let (world, _table, _backend) = make_mock_world(4);
        let naive_find = |serving: &Serving,
                          ring_lo: i64,
                          ring_hi: i64,
                          lives: &[Live],
                          exclude_slot: Option<i64>|
         -> (Option<i64>, Vec<bool>) {
            let has_aliases = !serving.snapshot_pages.iter().all(std::ops::Range::is_empty);
            let mut protected = BTreeSet::new();
            if has_aliases {
                for lane in lives.iter().filter(|l| !l.done) {
                    for &p in &lane.pages {
                        if let Ok(pid) = u32::try_from(p) {
                            protected.insert(pid);
                        }
                    }
                }
                for pid in serving.peer_block_cache.all_page_ids() {
                    protected.insert(pid);
                }
                for entry in &serving.cached {
                    if !entry.pages.is_empty() {
                        for &p in &entry.pages {
                            if let Ok(pid) = u32::try_from(p) {
                                protected.insert(pid);
                            }
                        }
                    } else if entry.stored_pages > 0 {
                        for i in 0..entry.stored_pages {
                            if let Ok(pid) = u32::try_from(entry.page_base + i as i64) {
                                protected.insert(pid);
                            }
                        }
                    }
                }
            }
            let row_alias_safe = |row: i64| {
                if !has_aliases {
                    return true;
                }
                match crate::serve::pages::snapshot_alias_at(
                    serving.snapshot_row_lo,
                    &serving.snapshot_pages,
                    row,
                ) {
                    Some(alias) => protected.range(alias.start..alias.end).next().is_none(),
                    None => true,
                }
            };
            let span = (ring_hi - ring_lo + 1) as usize;
            let mut non_cached = vec![false; span];
            for (offset, busy) in non_cached.iter_mut().enumerate() {
                let r = ring_lo + offset as i64;
                *busy = Some(r) == exclude_slot
                    || serving.reserved_snapshots.contains(&r)
                    || lives.iter().any(|l| {
                        l.resume.snapshot_slot == r
                            || l.resume.prefix_slot == r
                            || l.state_slot == r
                    })
                    || !row_alias_safe(r);
            }
            let start = serving.next_slot.clamp(ring_lo, ring_hi);
            let mut row = start;
            let mut chosen = None;
            for _ in 0..span {
                let off = (row - ring_lo) as usize;
                let busy = non_cached[off] || serving.cached.iter().any(|e| e.slot == row);
                if !busy {
                    chosen = Some(row);
                    break;
                }
                row = if row >= ring_hi { ring_lo } else { row + 1 };
            }
            (chosen, non_cached)
        };

        for mode in 0..3 {
            let mut s = make_wide_serving(1, &world, true);
            s.slot_lo = 5;
            s.slot_hi = 140;
            s.snapshot_row_lo = 5;
            s.snapshot_pages = vec![0..0; 136];
            s.kv_pool = Some(PagePool::new(512));
            if let Some(boot) = s.prefix_boot.as_mut() {
                boot.capacity_pages = Some(512);
            }
            // Populate cached rows with both `pages` and contiguous `stored_pages`
            // across > 64 rows (spanning multiple `RingBitset` u64 words).
            let boot = s.prefix_boot.as_ref().unwrap().clone();
            let template_key = store_key_with_salt(&boot, &[1, 2, 3, 4], false, &s.render, 4, None)
                .expect("template key");
            for (idx, slot) in [5i64, 6, 7, 68, 69, 139].into_iter().enumerate() {
                let use_contiguous = idx == 5;
                s.cached.push_back(CachedPrefix {
                    key: template_key.clone(),
                    slot,
                    page_base: if use_contiguous {
                        -2
                    } else {
                        (idx as i64) * 10
                    },
                    pages: if use_contiguous {
                        Vec::new()
                    } else {
                        vec![((idx as i32) * 10), ((idx as i32) * 10 + 1)]
                    },
                    lease: None,
                    stored_pages: if use_contiguous { 8 } else { 2 }, // contiguous -2..6 -> valid u32 pages 0..6
                    page_count: 2,
                    snapshot_pages: 0..0,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                    poisoned: false,
                    host_origin: None,
                    writer: None,
                    seq: idx as u64,
                    arm: StateArm::Speculative,
                    link: None,
                    last_used: 0,
                    last_active_ms: 0,
                    chain: None,
                });
            }
            s.reserved_snapshots.insert(8);
            s.reserved_snapshots.insert(140);

            let (conn_a, _ca) = crate::serve::tests::pair();
            let mut live_a = crate::serve::tests::test_live(conn_a);
            live_a.state_slot = 9;
            live_a.resume.snapshot_slot = 10;
            live_a.resume.prefix_slot = 11;
            live_a.pages = vec![42, 43, 2_000_050];

            let (conn_b, _cb) = crate::serve::tests::pair();
            let mut live_done = crate::serve::tests::test_live(conn_b);
            live_done.done = true;
            live_done.state_slot = 12;
            live_done.pages = vec![99]; // done lane's pages are NOT protected

            let lives = [live_a, live_done];
            match mode {
                0 => {} // no aliases
                1 => {
                    // Dense bitset alias window.
                    s.snapshot_pages[8] = 42..44; // slot 13 conflicts with live_a
                    s.snapshot_pages[9] = 3..5; // slot 14 conflicts with stored_pages 0..6
                    s.snapshot_pages[10] = 99..100; // slot 15 safe (live_done is done!)
                    s.snapshot_pages[66] = 400..405; // slot 71 safe
                }
                _ => {
                    // Sparse > MAX_DENSE_ALIAS_PAGE_SPAN window -> BTreeSet fallback.
                    s.snapshot_pages[8] = 2..4; // slot 13 conflicts with stored_pages 0..6
                    s.snapshot_pages[9] = 2_000_049..2_000_055; // slot 14 conflicts with live_a
                    s.snapshot_pages[10] = 2_000_100..2_000_105; // slot 15 safe
                }
            }

            for next_slot in [5i64, 13, 68, 139, 140] {
                for exclude in [None, Some(15), Some(70)] {
                    s.next_slot = next_slot;
                    let (got_free, got_busy) =
                        s.find_free_wide_hydration_snapshot_row(5, 140, &lives, exclude);
                    let (exp_free, exp_busy) = naive_find(&s, 5, 140, &lives, exclude);
                    assert_eq!(
                        got_free, exp_free,
                        "free row mismatch mode={mode} next={next_slot} exclude={exclude:?}"
                    );
                    for (off, &exp) in exp_busy.iter().enumerate() {
                        assert_eq!(
                            got_busy.contains(off),
                            exp,
                            "non_cached_busy mismatch mode={mode} off={off} exclude={exclude:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn lock_free_parked_and_pin_atomics_stay_linearizable_including_pinned_retired() {
        let (world, _table, _backend) = make_mock_world(4);
        let dm = world.dual_mode_arc().expect("dm");

        // 1. Empty store: lock-free peer check and pin check are false, eviction
        //    retirement returns NotRegistered.
        for r in 0..4 {
            assert!(!dm.has_wide_peer_parked_checkpoints(r));
            assert!(!dm.is_parked_slot_p2p_pinned(r, 6));
            assert_eq!(
                dm.try_retire_parked_slot_for_eviction(r, 6),
                EvictionRetireOutcome::NotRegistered
            );
        }

        // 2. Registering a snapshot_row=None checkpoint does NOT mark rank 0 as
        //    having Wide peer snapshots.
        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
        let dm_chain = BlockChain::new(PAGE_TOKENS, CacheSalt::dual_mode_domain(None), &prefix);
        let pages: Vec<u32> = (0..12u32).collect();
        let _id_nosnap = dm.register_parked_checkpoint(
            0,
            prefix.len(),
            dm_chain.hashes().to_vec(),
            Vec::new(),
            pages.clone(),
            None,
        );
        for r in 0..4 {
            assert!(
                !dm.has_wide_peer_parked_checkpoints(r),
                "snapshot_row=None checkpoint must not wake Wide peer hydration"
            );
        }

        // 3. Registering a snapshot_row=Some(6) checkpoint on rank 0 wakes ranks
        //    1..3 while keeping rank 0 itself false.
        let _id_snap = dm.register_parked_checkpoint(
            0,
            prefix.len(),
            dm_chain.hashes().to_vec(),
            Vec::new(),
            pages,
            Some(6),
        );
        assert!(!dm.has_wide_peer_parked_checkpoints(0));
        for r in 1..4 {
            assert!(dm.has_wide_peer_parked_checkpoints(r));
        }

        // 4. Pin on rank 1, then prune ALL rank 0 live checkpoints via
        //    `retain_rank_parked_checkpoint_ids(0, empty)`: the pinned entry
        //    moves into `pinned_retired` (`parked_checkpoint_count == 0`,
        //    `active_p2p_pin_refs == 1`). Lock-free gates MUST STILL report
        //    `(0, 6)` pinned and `PinnedByPeer` until the pin drops!
        let pinned = dm
            .acquire_wide_peer_hydration(
                1,
                7,
                dm_chain.hashes(),
                prefix.len() + 128,
                Some(&prefix),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                dm.transfer_geometry(PAGE_TOKENS),
                WidePeerHydrationPolicy::default(),
                true,
            )
            .expect("plan")
            .expect("pinned");
        assert!(dm.is_parked_slot_p2p_pinned(0, 6));
        assert!(!dm.is_parked_slot_p2p_pinned(0, 7));

        dm.retain_rank_parked_checkpoint_ids(0, &std::collections::HashSet::new());
        assert_eq!(dm.parked_checkpoint_count(), 0);
        assert!(
            dm.is_parked_slot_p2p_pinned(0, 6),
            "pinned_retired entry must remain pinned after retain_rank_parked_checkpoint_ids(empty)"
        );
        assert_eq!(
            dm.try_retire_parked_slot_for_eviction(0, 6),
            EvictionRetireOutcome::PinnedByPeer,
            "try_retire_parked_slot_for_eviction must not fast-exit NotRegistered while pinned_retired holds a pin"
        );

        // 5. Dropping the pin zeroes `active_p2p_pin_refs` and `parked_or_pinned_count`.
        drop(pinned);
        assert!(!dm.is_parked_slot_p2p_pinned(0, 6));
        assert_eq!(
            dm.try_retire_parked_slot_for_eviction(0, 6),
            EvictionRetireOutcome::NotRegistered
        );
        for r in 0..4 {
            assert!(!dm.has_wide_peer_parked_checkpoints(r));
        }
    }

    #[test]
    fn wide_p2p_hydration_reuses_prompt_token_cache_for_dm_domain_and_store_chain() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);

        // Two distinct prompts sharing a 20-page system preamble (2,560 tokens).
        let preamble: Vec<u32> = (0..(20 * PAGE_TOKENS) as u32).map(|i| 30_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &preamble, 6, None, 0x44);

        let mut prompt_a = preamble.clone();
        prompt_a.extend((0..(2 * PAGE_TOKENS) as u32).map(|i| 400_000 + i));
        let mut prompt_b = preamble.clone();
        prompt_b.extend((0..(2 * PAGE_TOKENS) as u32).map(|i| 500_000 + i));

        // Seed `r1.prompt_tokens` with `prompt_a` and verify `dm_domain` chain
        // is attached and reused without evicting the local domain chain.
        let dm_domain = CacheSalt::dual_mode_domain(None);
        let meta_key = r1.prefix_boot.as_ref().unwrap().key_with_salt(
            Vec::new(),
            prefix_render(false, &r1.render),
            None,
        );
        let local_oracle = BlockChain::new(PAGE_TOKENS, meta_key.domain_digest(), &prompt_a);
        let dm_oracle = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt_a);

        // Hydrating `prompt_a` populates `r1.cached` with a valid `store_chain`
        // matching `preamble`'s exact local-domain digests.
        assert!(r1
            .try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_a.clone(), None), &[]));
        let hydrated = r1.cached.front().expect("hydrated entry");
        let preamble_oracle = BlockChain::new(PAGE_TOKENS, meta_key.domain_digest(), &preamble);
        assert_eq!(hydrated.key.span(), preamble.len());
        assert_eq!(
            r1.resident_prefix_lookup(&meta_key, &prompt_b, None, 64, false,)
                .index,
            Some(0),
            "hydrated entry's reused store_chain must match subsequent sibling prompt"
        );

        // Verify `PromptTokenCache::chain_for_mutex` produces bit-exact
        // digests for both domains.
        let got_local = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
            &r1.prompt_tokens,
            &prompt_a,
            PAGE_TOKENS,
            meta_key.domain_digest(),
        );
        let got_dm = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
            &r1.prompt_tokens,
            &prompt_a,
            PAGE_TOKENS,
            dm_domain,
        );
        assert_eq!(got_local.hashes(), local_oracle.hashes());
        assert_eq!(got_dm.hashes(), dm_oracle.hashes());
        assert_eq!(
            &got_local.hashes()[..preamble_oracle.blocks()],
            preamble_oracle.hashes()
        );
    }

    #[test]
    fn wide_p2p_hydration_reclaims_warm_vram_idle_prefixes_while_protecting_local_parent_and_two_tier_vram(
    ) {
        // 1. Full single-tier warm KV pool (`vram_free == 0`) with reclaimable
        //    `peer_block_cache` + idle `self.cached` prefixes: hydration must
        //    drop its probe pin, reclaim VRAM headroom, re-acquire WITHOUT
        //    double-counting `attempts`, and hydrate bit-exact.
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r0.exact_continue = true;
        r1.exact_continue = true;

        let peer_prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
        let src_pages = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &peer_prefix,
            6,
            None,
            0x61,
        );

        // Fill Rank 1's 128-page pool completely: 2 pages in `peer_block_cache`
        // + 6 idle cached prefixes of 21 pages each (= 126 pages) -> `vram_free == 0`.
        let r1_pool = r1.kv_pool.as_ref().cloned().expect("r1 pool");
        for k in 0..2u8 {
            let lease = r1_pool.lease(1).expect("peer block lease");
            let pid = lease.pages()[0] as u32;
            r1.peer_block_cache.insert([0xE0 + k; 16], pid, Some(lease));
        }
        for idx in 0..6i64 {
            let slot = 6 + idx;
            let filler: Vec<u32> = (0..(21 * PAGE_TOKENS) as u32)
                .map(|i| 500_000 + (idx as u32) * 10_000 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &filler,
                slot,
                None,
                (0x10 + idx) as u8,
            );
        }
        assert_eq!(r1_pool.tier_stats().vram_free, 0);
        assert_eq!(r1.wide_vram_headroom_pages(&r1_pool, None), POOL_PAGES);

        let mut prompt = peer_prefix.clone();
        prompt.extend((0..128u32).map(|i| 20_000 + i));
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
            "warm full KV pool must reclaim idle VRAM prefixes for Wide P2P hydration"
        );
        let dm = world.dual_mode().expect("dm");
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(
            st.attempts, 1,
            "reclaim + reacquire must not double-count attempts"
        );
        assert_eq!(st.hits, 1);
        assert_eq!(st.declines, 0);
        assert_eq!(st.active_pins, 0);
        assert_eq!(
            r1.peer_block_cache.len(),
            0,
            "unpinned peer_block_cache must be reclaimed before SessionCache entries"
        );
        let hydrated = r1
            .cached
            .iter()
            .find(|e| e.key.span() == peer_prefix.len())
            .expect("hydrated checkpoint on rank 1");
        for (logical, (&sp, &dp)) in src_pages.iter().zip(hydrated.pages.iter()).enumerate() {
            for plane in 0..8usize {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dp as u32),
                    read_kv_page(&table, &backend, 0, plane, sp as u32),
                    "reclaimed-pool hydration KV plane {plane} block {logical} mismatch"
                );
            }
        }

        // 2. Local parent chain protection under full KV pool (`vram_free == 0`):
        //    Rank 1 holds parent slot 6 (4 pages) -> child slot 7 (8 total pages,
        //    4 own pages) + unrelated idle prefixes filling all remaining pages.
        //    Rank 0 parks a 12-page extension (`needed_pages == 4`). Reclaiming
        //    must NEVER evict slot 6 or slot 7, and must reuse all 8 local blocks.
        let (world2, table2, backend2) = make_mock_world(4);
        let mut s0 = make_wide_serving(0, &world2, true);
        let mut s1 = make_wide_serving(1, &world2, true);
        let parent4: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32).map(|i| 30_000 + i).collect();
        let mut parent8 = parent4.clone();
        parent8.extend((0..(4 * PAGE_TOKENS) as u32).map(|i| 35_000 + i));
        let mut ext12 = parent8.clone();
        ext12.extend((0..(4 * PAGE_TOKENS) as u32).map(|i| 40_000 + i));
        let _ =
            park_checkpoint_with_vram_pattern(&mut s0, &table2, &backend2, &ext12, 6, None, 0x71);

        let p4_pages =
            park_checkpoint_with_vram_pattern(&mut s1, &table2, &backend2, &parent4, 6, None, 0x72);
        // Park chained child at slot 7 holding only its 4 delta pages, linking parent=Some(6).
        let s1_pool = s1.kv_pool.as_ref().cloned().expect("s1 pool");
        let child_delta_lease = s1_pool.lease(4).expect("child delta lease");
        let mut composed8: Vec<i32> = p4_pages.clone();
        composed8.extend(child_delta_lease.pages().iter().map(|&p| p as i32));
        let boot1 = s1.prefix_boot.as_ref().cloned().expect("boot");
        let child_key =
            store_key_with_salt(&boot1, &parent8, false, &s1.render, parent8.len(), None)
                .expect("child key");
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let mut opt_lease = Some(child_delta_lease);
        let out = insert_checkpoint_releasing_with_victims_and_chain(
            &mut s1.cached,
            s1.page_tokens,
            boot1.capacity_pages,
            Some(&s1.continuations),
            1,
            child_key,
            7,
            Some(6),
            composed8[0] as i64,
            composed8,
            opt_lease.as_mut(),
            0,
            8,
            StateArm::Speculative,
            CHECKPOINTS_PER_CONVERSATION,
            &mut s1.prefix_seq,
            &mut s1.prefix_hook,
            &mut released,
            &mut victims,
            None,
        );
        assert!(matches!(out, StoreOutcome::Stored));
        // Fill remaining 120 pages with 6 unrelated idle 20-page prefixes -> `vram_free == 0`.
        for idx in 0..6i64 {
            let slot = 8 + idx;
            let filler: Vec<u32> = (0..(20 * PAGE_TOKENS) as u32)
                .map(|i| 600_000 + (idx as u32) * 10_000 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut s1,
                &table2,
                &backend2,
                &filler,
                slot,
                None,
                (0x20 + idx) as u8,
            );
        }
        assert_eq!(s1_pool.tier_stats().vram_free, 0);
        // Protected lineage (slot 7 + ancestor slot 6 = 8 pages) must be excluded from headroom.
        assert_eq!(s1.wide_vram_headroom_pages(&s1_pool, Some(7)), 120);

        let mut ext_prompt = ext12.clone();
        ext_prompt.extend((0..128u32).map(|i| 45_000 + i));
        assert!(
            s1.try_hydrate_wide_peer_prefix_for_input_with_policy(
                &make_text_input(ext_prompt, None),
                &[],
                WidePeerHydrationPolicy {
                    min_gain_tokens: 256,
                    ..WidePeerHydrationPolicy::default()
                },
            ),
            "full-pool chained hydration must reclaim unrelated idle prefixes while preserving parent lineage"
        );
        assert!(
            s1.cached.iter().any(|e| e.slot == 6 && !e.in_use),
            "ancestor slot 6 must survive reclamation with in_use restored to false"
        );
        assert!(
            s1.cached.iter().any(|e| e.slot == 7 && !e.in_use),
            "local parent slot 7 must survive reclamation with in_use restored to false"
        );
        let child12 = s1
            .cached
            .iter()
            .find(|e| e.key.span() == ext12.len())
            .expect("hydrated 12-page child");
        assert_eq!(child12.parent_slot(), Some(7));
        let st2 = world2.dual_mode().expect("dm2").wide_peer_hydration_stats();
        assert_eq!(st2.attempts, 1);
        assert_eq!(st2.hits, 1);
        assert_eq!(st2.declines, 0);
        assert_eq!(st2.cached_blocks_reused, 8);
        assert_eq!(st2.pages_copied, 4);

        // 3. Two-Tier VMM strict VRAM-only reclamation safety with OLDER
        //    Host-NUMA VMM entries (`seq = 1`, `last_used = 1` + older Host-VMM
        //    `peer_block_cache` entries) sitting ahead of NEWER idle VRAM
        //    entries (`seq = 10..12` + newer VRAM `peer_block_cache` entries).
        //    16 VRAM pages + 64 Host-VMM pages; fill all 16 VRAM pages while
        //    older Host-VMM entries occupy 16 Host-VMM pages (`host_vmm_in_use == 16`).
        let (world3, table3, backend3) = make_mock_world(4);
        let mut t0 = make_wide_serving(0, &world3, true);
        let mut t1 = make_wide_serving(1, &world3, true);
        let tiered = ember_core::PagePool::with_tiers(
            16,
            64,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        t1.kv_pool = Some(tiered.clone());
        // Insert 2 OLDER unpinned Host-VMM peer blocks before 2 NEWER VRAM peer blocks.
        for k in 0..2u8 {
            let hl = tiered
                .lease_in_tier(ember_core::PageTier::HostVmm, 1)
                .expect("older host peer block");
            let pid = hl.pages()[0] as u32;
            assert!(pid >= 16);
            t1.peer_block_cache.insert([0xC0 + k; 16], pid, Some(hl));
        }
        for k in 0..2u8 {
            let vl = tiered
                .lease_in_tier(ember_core::PageTier::Vram, 1)
                .expect("newer vram peer block");
            let pid = vl.pages()[0] as u32;
            assert!(pid < 16);
            t1.peer_block_cache.insert([0xD0 + k; 16], pid, Some(vl));
        }
        // Insert OLDER idle Host-VMM cached prefix (`slot = 5`, `seq = 1`, `last_used = 1`, 14 pages).
        let host_lease = tiered
            .lease_in_tier(ember_core::PageTier::HostVmm, 14)
            .expect("older host cached prefix");
        let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
        let host_toks: Vec<u32> = (0..(14 * PAGE_TOKENS) as u32)
            .map(|i| 650_000 + i)
            .collect();
        let boot3 = t1.prefix_boot.as_ref().cloned().expect("t1 boot");
        let host_key =
            store_key_with_salt(&boot3, &host_toks, false, &t1.render, host_toks.len(), None)
                .expect("host key");
        t1.cached.push_back(CachedPrefix {
            key: host_key,
            slot: 5,
            page_base: host_pages[0] as i64,
            pages: host_pages,
            lease: Some(host_lease),
            stored_pages: 14,
            page_count: 14,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        });
        // Park 3 NEWER idle VRAM entries (`seq = 10..12`, `last_used = 10..12`,
        // 4 + 4 + 6 = 14 VRAM pages) -> `vram_free == 0`, `host_vmm_in_use == 16`.
        t1.prefix_seq = 9;
        for (idx, pages) in [4usize, 4, 6].into_iter().enumerate() {
            let slot = 6 + idx as i64;
            let filler: Vec<u32> = (0..(pages * PAGE_TOKENS) as u32)
                .map(|i| 700_000 + (idx as u32) * 2048 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut t1,
                &table3,
                &backend3,
                &filler,
                slot,
                None,
                (0x30 + idx) as u8,
            );
            if let Some(entry) = t1.cached.iter_mut().find(|e| e.slot == slot) {
                entry.seq = 10 + idx as u64;
                entry.last_used = 10 + idx as u64;
            }
        }
        assert_eq!(tiered.tier_stats().vram_free, 0);
        assert_eq!(tiered.tier_stats().host_vmm_in_use, 16);
        assert_eq!(tiered.tier_stats().host_vmm_free, 48);
        assert_eq!(t1.wide_vram_headroom_pages(&tiered, None), 16);

        // 20-page checkpoint exceeds 16-page VRAM capacity -> declines InsufficientHeadroom
        // without touching Host-VMM or any cached prefix.
        let big20: Vec<u32> = (0..(20 * PAGE_TOKENS) as u32).map(|i| 80_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut t0, &table3, &backend3, &big20, 6, None, 0x81);
        let mut big_prompt = big20;
        big_prompt.extend((0..128u32).map(|i| 90_000 + i));
        assert!(!t1.try_hydrate_wide_peer_prefix_for_input_with_policy(
            &make_text_input(big_prompt, None),
            &[],
            WidePeerHydrationPolicy {
                min_free_pages_headroom: 4,
                ..WidePeerHydrationPolicy::default()
            },
        ));
        assert_eq!(tiered.tier_stats().host_vmm_in_use, 16);
        let dm3 = world3.dual_mode().expect("dm3");
        assert_eq!(
            dm3.wide_peer_hydration_stats()
                .decline_count(WidePeerHydrationDeclineReason::InsufficientHeadroom),
            1
        );

        // 8-page checkpoint fits in 16-page VRAM with 4-page headroom (`8 + 4 <= 16`)
        // -> reclaims strictly physical VRAM (`peer_block_cache` VRAM + newer VRAM
        // `self.cached`), leaving `host_vmm_in_use == 16` and ALL older Host-VMM
        // entries strictly untouched, and hydrates strictly into VRAM (`pid < 16`).
        let small8: Vec<u32> = (0..(8 * PAGE_TOKENS) as u32).map(|i| 110_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut t0, &table3, &backend3, &small8, 7, None, 0x82);
        let mut small_prompt = small8.clone();
        small_prompt.extend((0..128u32).map(|i| 120_000 + i));
        assert!(
            t1.try_hydrate_wide_peer_prefix_for_input_with_policy(
                &make_text_input(small_prompt, None),
                &[],
                WidePeerHydrationPolicy {
                    min_free_pages_headroom: 4,
                    ..WidePeerHydrationPolicy::default()
                },
            ),
            "8-page peer prefix must reclaim idle VRAM pages on Two-Tier VMM pool without evicting older Host-VMM"
        );
        assert_eq!(
            tiered.tier_stats().host_vmm_in_use,
            16,
            "Two-Tier VMM hydration reclamation must NEVER evict older Host-NUMA VMM prefixes or peer blocks"
        );
        assert!(
            t1.cached.iter().any(|e| e.slot == 5 && e.seq == 1),
            "older idle Host-VMM cached prefix (slot 5, seq=1) must remain resident"
        );
        assert!(
            t1.peer_block_cache.lookup_page([0xC0; 16]).is_some()
                && t1.peer_block_cache.lookup_page([0xC1; 16]).is_some(),
            "older Host-VMM peer_block_cache entries must remain resident"
        );
        assert!(
            t1.peer_block_cache.lookup_page([0xD0; 16]).is_none()
                && t1.peer_block_cache.lookup_page([0xD1; 16]).is_none(),
            "newer VRAM peer_block_cache entries must be reclaimed first"
        );
        let hydrated8 = t1
            .cached
            .iter()
            .find(|e| e.key.span() == small8.len())
            .expect("hydrated 8-page VRAM entry");
        assert!(
            hydrated8.pages.iter().all(|&p| (0..16).contains(&p)),
            "Two-Tier VMM hydration pages must remain strictly inside VRAM (< 16)"
        );
    }

    #[test]
    fn wide_p2p_hydration_reacquire_budget_caps_to_raw_vram_free_and_avoids_spurious_lease_failure()
    {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        let dm = world.dual_mode_arc().expect("dm");

        // Rank 1 has 128 total VRAM pages: leave 16 raw free and occupy 112 with
        // idle cached prefixes (`vram_free == 16`, `wide_vram_headroom_pages == 128`).
        let r1_pool = r1.kv_pool.as_ref().cloned().expect("r1 pool");
        for idx in 0..7i64 {
            let filler: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
                .map(|i| 520_000 + (idx as u32) * 4096 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &filler,
                6 + idx,
                None,
                (0x40 + idx) as u8,
            );
        }
        assert_eq!(r1_pool.tier_stats().vram_free, 16);
        assert_eq!(r1.wide_vram_headroom_pages(&r1_pool, None), 128);

        let policy = WidePeerHydrationPolicy {
            min_free_pages_headroom: 64,
            ..WidePeerHydrationPolicy::default()
        };
        let (refreshed_free, reacquire_policy) = r1.wide_reacquire_budget(&r1_pool, None, policy);
        assert_eq!(
            refreshed_free, 16,
            "reacquire budget must cap to immediately leasable raw vram_free, not un-evicted headroom (128)"
        );
        assert_eq!(reacquire_policy.min_free_pages_headroom, 0);

        // Deeper 32-page peer prefix published while the initial probe pin was
        // dropped: `reacquire_wide_peer_hydration` must decline InsufficientHeadroom
        // cleanly instead of accepting 32 pages and failing at `lease_in_tier` with
        // `LeaseOrHygieneFailed`.
        let deep32: Vec<u32> = (0..(32 * PAGE_TOKENS) as u32).map(|i| 44_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &deep32, 6, None, 0x51);
        let mut deep_prompt = deep32;
        deep_prompt.extend((0..128u32).map(|i| 55_000 + i));
        let dm_domain = CacheSalt::dual_mode_domain(None);
        let deep_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &deep_prompt);
        let mut geom = dm.transfer_geometry(PAGE_TOKENS);
        geom.state_row_bytes = table.state_row_bytes();
        let empty = BTreeSet::new();
        let reacquired_deep = dm
            .reacquire_wide_peer_hydration(
                1,
                14,
                deep_chain.hashes(),
                deep_prompt.len(),
                Some(&deep_prompt),
                0,
                &empty,
                refreshed_free,
                geom,
                reacquire_policy,
                true,
            )
            .expect("reacquire deep");
        assert!(
            reacquired_deep.is_none(),
            "32-page match must decline when raw vram_free == 16"
        );
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(
            st.decline_count(WidePeerHydrationDeclineReason::InsufficientHeadroom),
            1
        );
        assert_eq!(
            st.decline_count(WidePeerHydrationDeclineReason::LeaseOrHygieneFailed),
            0
        );

        // 16-page peer prefix fits in both raw `vram_free` (16) and total headroom
        // (`16 + 64 <= 128`) -> re-acquires and `lease_in_tier(Vram, 16)` succeeds.
        let fit16: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 66_000 + i).collect();
        let _ = park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &fit16, 7, None, 0x52);
        let mut fit_prompt = fit16;
        fit_prompt.extend((0..128u32).map(|i| 77_000 + i));
        let fit_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &fit_prompt);
        let reacquired_fit = dm
            .reacquire_wide_peer_hydration(
                1,
                14,
                fit_chain.hashes(),
                fit_prompt.len(),
                Some(&fit_prompt),
                0,
                &empty,
                refreshed_free,
                geom,
                reacquire_policy,
                true,
            )
            .expect("reacquire fit")
            .expect("16-page match must fit immediately leasable raw vram_free == 16");
        let needed = reacquired_fit.plan.page_copies.len();
        assert_eq!(needed, 16);
        let lease = r1_pool
            .lease_in_tier(ember_core::PageTier::Vram, needed)
            .expect("re-acquired plan must always fit in immediate raw VRAM lease");
        drop(lease);
        drop(reacquired_fit);

        // When total headroom itself is below `min_free_pages_headroom`, even a
        // 0-page match must be declined.
        let tight_policy = WidePeerHydrationPolicy {
            min_free_pages_headroom: 200,
            ..WidePeerHydrationPolicy::default()
        };
        let (tight_free, tight_reacquire_policy) =
            r1.wide_reacquire_budget(&r1_pool, None, tight_policy);
        assert!(tight_free < tight_reacquire_policy.min_free_pages_headroom);
    }

    #[test]
    fn wide_p2p_hydration_retry_never_double_counts_attempts_and_records_typed_declines() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.kv_pool = Some(PagePool::new(512));
        if let Some(boot) = r1.prefix_boot.as_mut() {
            boot.capacity_pages = Some(512);
        }

        let peer_prefix: Vec<u32> = (0..(12 * PAGE_TOKENS + 37) as u32)
            .map(|i| 14_000 + i)
            .collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &peer_prefix,
            6,
            None,
            0x91,
        );

        // Saturate rank 1's hot ring (`5..=15`) and attach overflow tier.
        let ring_lo = r1.slot_lo;
        let ring_hi = r1.slot_hi;
        for slot in ring_lo..=ring_hi {
            let local_toks: Vec<u32> = (0..PAGE_TOKENS as u32)
                .map(|i| 950_000 + (slot as u32) * 1024 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &local_toks,
                slot,
                None,
                (slot as u8).wrapping_mul(3),
            );
        }
        r1.overflow = Some(
            crate::serve::snapshot_overflow::SnapshotOverflow::new(
                8,
                8,
                ring_hi,
                &[],
                SNAP_ROW_BYTES as u64,
            )
            .expect("overflow tier"),
        );

        // Attempt 1: cold prompt -> `no_candidate`.
        let cold: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
            .map(|i| 777_000 + i)
            .collect();
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(cold, None), &[]));

        // Attempt 2: unaligned peer match with `exact_continue = false` -> `validation_failed`.
        let mut match_prompt = peer_prefix.clone();
        match_prompt.extend((0..128u32).map(|i| 888_000 + i));
        r1.exact_continue = false;
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(match_prompt.clone(), None),
            &[]
        ));
        r1.exact_continue = true;

        // Attempt 3: full hot ring with `overflow = None` -> `snapshot_ring_full`
        // with zero eviction side effects.
        let saved_ov = r1.overflow.take();
        let cached_before = r1.cached.len();
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(match_prompt.clone(), None),
            &[]
        ));
        assert_eq!(r1.cached.len(), cached_before);
        // Attempt 4: full hot ring with `overflow = None` AND `vram_free < needed_pages`
        // where `peer_block_cache` alone would satisfy `missing` -> declines
        // `snapshot_ring_full` BEFORE reclaiming `peer_block_cache` (zero churn).
        let r1_pool = r1.kv_pool.as_ref().cloned().expect("r1 pool");
        let drain_raw = r1_pool.free_pages();
        let mut peer_leases = Vec::new();
        for k in 0..drain_raw {
            let l = r1_pool.lease(1).expect("drain peer lease");
            let pid = l.pages()[0] as u32;
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&(k as u64).to_le_bytes());
            d[8] = 0xFE;
            r1.peer_block_cache.insert(d, pid, Some(l));
            peer_leases.push(d);
        }
        assert_eq!(r1_pool.tier_stats().vram_free, 0);
        let peer_len_before = r1.peer_block_cache.len();
        assert!(!r1.try_hydrate_wide_peer_prefix_for_input(
            &make_text_input(match_prompt.clone(), None),
            &[]
        ));
        assert_eq!(
            r1.peer_block_cache.len(),
            peer_len_before,
            "full hot ring with overflow=None must not evict peer_block_cache when reclamation cannot free a hot row"
        );
        assert_eq!(r1.cached.len(), cached_before);
        for d in peer_leases {
            assert!(r1.peer_block_cache.remove_if_unpinned(d));
        }
        r1.overflow = saved_ov;

        // Attempt 5: full hot ring with `overflow = Some(...)` -> demotes once,
        // re-acquires WITHOUT double-counting `attempts`, and commits hit.
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(match_prompt, None), &[])
        );

        let dm = world.dual_mode().expect("dm");
        let st = dm.wide_peer_hydration_stats();
        assert_eq!(
            st.attempts, 5,
            "demote-and-reacquire must count 1 attempt, not 2"
        );
        assert_eq!(st.hits, 1);
        assert_eq!(st.declines, 4);
        assert_eq!(st.rollbacks, 0);
        assert_eq!(st.attempts, st.hits + st.declines + st.rollbacks);
        assert_eq!(
            st.declines_by_reason.iter().sum::<u64>(),
            st.declines,
            "per-reason declines must partition aggregate declines exactly"
        );
        assert_eq!(
            st.decline_count(WidePeerHydrationDeclineReason::NoCandidate),
            1
        );
        assert_eq!(
            st.decline_count(WidePeerHydrationDeclineReason::ValidationFailed),
            1
        );
        assert_eq!(
            st.decline_count(WidePeerHydrationDeclineReason::SnapshotRingFull),
            2
        );

        let health = dm.health_snapshot().to_json();
        let dbr = &health["wide_peer_hydration"]["declines_by_reason"];
        assert_eq!(dbr["no_candidate"], 1);
        assert_eq!(dbr["validation_failed"], 1);
        assert_eq!(dbr["snapshot_ring_full"], 2);
        assert_eq!(dbr["insufficient_headroom"], 0);
    }

    #[test]
    #[ignore = "CPU-only Zen-3 microbenchmark for Wide P2P hydration hot paths"]
    fn bench_wide_p2p_hydration_hot_paths_zen3() {
        use std::hint::black_box;
        use std::time::Instant;

        let (world, _table, _backend) = make_mock_world(4);
        let dm = world.dual_mode_arc().expect("dm");
        let mut s = make_wide_serving(1, &world, true);

        // Model DSV41 C=256..1024 Wide geometry: 1,024 hot rows, 2,560 cached
        // entries (hot + overflow), 256 live lanes, 32k-token prompt (256 pages).
        const HOT_ROWS: i64 = 1_024;
        const RING_LO: i64 = 257;
        const RING_HI: i64 = RING_LO + HOT_ROWS - 1;
        s.max_batch = 256;
        s.slot_lo = RING_LO;
        s.slot_hi = RING_HI;
        s.snapshot_row_lo = RING_LO;
        s.next_slot = RING_LO;
        s.snapshot_pages = vec![0..0; HOT_ROWS as usize];
        s.kv_pool = Some(PagePool::new(4_096));

        let boot = s.prefix_boot.as_ref().unwrap().clone();
        let template_key = store_key_with_salt(&boot, &[1, 2, 3, 4], false, &s.render, 4, None)
            .expect("template key");
        // Fill 1,023 hot rows (leaving only the last row free to model near-full ring)
        // plus 1,536 virtual overflow entries.
        for i in 0..2_559i64 {
            let slot = if i < HOT_ROWS - 1 {
                RING_LO + i
            } else {
                RING_HI + 1 + (i - (HOT_ROWS - 1))
            };
            s.cached.push_back(CachedPrefix {
                key: template_key.clone(),
                slot,
                page_base: i * 4,
                pages: vec![(i * 4) as i32, (i * 4 + 1) as i32],
                lease: None,
                stored_pages: 2,
                page_count: 2,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq: i as u64,
                arm: StateArm::Speculative,
                link: None,
                last_used: 0,
                last_active_ms: 0,
                chain: None,
            });
        }
        let mut lives = Vec::with_capacity(256);
        for i in 0..256i64 {
            let (conn, _c) = crate::serve::tests::pair();
            let mut l = crate::serve::tests::test_live(conn);
            l.state_slot = i;
            l.resume.snapshot_slot = -1;
            l.resume.prefix_slot = -1;
            l.pages = vec![(20_000 + i * 2) as i32, (20_001 + i * 2) as i32];
            lives.push(l);
        }

        // 1. Old quadratic O(span * (cached + lives)) vs new O(cached + lives + span/64).
        let naive_no_alias = |serving: &Serving, lives: &[Live]| -> Option<i64> {
            let start = serving.next_slot.clamp(RING_LO, RING_HI);
            let span = (RING_HI - RING_LO + 1) as usize;
            let mut row = start;
            for _ in 0..span {
                let busy = serving.reserved_snapshots.contains(&row)
                    || serving.cached.iter().any(|e| e.slot == row)
                    || lives.iter().any(|l| {
                        l.resume.snapshot_slot == row
                            || l.resume.prefix_slot == row
                            || l.state_slot == row
                    });
                if !busy {
                    return Some(row);
                }
                row = if row >= RING_HI { RING_LO } else { row + 1 };
            }
            None
        };

        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(naive_no_alias(black_box(&s), black_box(&lives)));
        }
        let naive_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let iters_fast = 2_000;
        let t1 = Instant::now();
        for _ in 0..iters_fast {
            black_box(s.find_free_wide_hydration_snapshot_row(
                RING_LO,
                RING_HI,
                black_box(&lives),
                None,
            ));
        }
        let fast_us = t1.elapsed().as_secs_f64() * 1e6 / iters_fast as f64;

        // 2. Alias-guarded BTreeSet vs bounded RingBitset.
        s.snapshot_pages[0] = 20_000..20_002;
        s.snapshot_pages[HOT_ROWS as usize - 1] = 25_000..25_002;
        let naive_alias = |serving: &Serving, lives: &[Live]| -> Option<i64> {
            let mut protected = BTreeSet::new();
            for lane in lives.iter().filter(|l| !l.done) {
                for &p in &lane.pages {
                    if let Ok(pid) = u32::try_from(p) {
                        protected.insert(pid);
                    }
                }
            }
            for entry in &serving.cached {
                for &p in &entry.pages {
                    if let Ok(pid) = u32::try_from(p) {
                        protected.insert(pid);
                    }
                }
            }
            let aliases = serving.snapshot_pages.clone();
            let start = serving.next_slot.clamp(RING_LO, RING_HI);
            let span = (RING_HI - RING_LO + 1) as usize;
            let mut row = start;
            for _ in 0..span {
                let alias_ok =
                    crate::serve::pages::snapshot_alias_at(serving.snapshot_row_lo, &aliases, row)
                        .is_none_or(|a| protected.range(a.start..a.end).next().is_none());
                let busy = !alias_ok
                    || serving.reserved_snapshots.contains(&row)
                    || serving.cached.iter().any(|e| e.slot == row)
                    || lives.iter().any(|l| {
                        l.resume.snapshot_slot == row
                            || l.resume.prefix_slot == row
                            || l.state_slot == row
                    });
                if !busy {
                    return Some(row);
                }
                row = if row >= RING_HI { RING_LO } else { row + 1 };
            }
            None
        };
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(naive_alias(black_box(&s), black_box(&lives)));
        }
        let naive_alias_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters_fast {
            black_box(s.find_free_wide_hydration_snapshot_row(
                RING_LO,
                RING_HI,
                black_box(&lives),
                None,
            ));
        }
        let fast_alias_us = t3.elapsed().as_secs_f64() * 1e6 / iters_fast as f64;

        // 3. Lock-free 0-peer fast exit on 32k-token cold prompt vs mutex+SHA-256.
        let prompt32k: Vec<u32> = (0..32_768u32).map(|i| 1000 + i).collect();
        let input32k = make_text_input(prompt32k.clone(), None);
        let t4 = Instant::now();
        for _ in 0..50_000 {
            black_box(s.try_hydrate_wide_peer_prefix_for_input(black_box(&input32k), &[]));
        }
        let zero_peer_ns = t4.elapsed().as_secs_f64() * 1e9 / 50_000.0;

        let dm_domain = CacheSalt::dual_mode_domain(None);
        let t5 = Instant::now();
        for _ in 0..200 {
            black_box(BlockChain::new(
                PAGE_TOKENS,
                dm_domain,
                black_box(&prompt32k),
            ));
        }
        let uncached_sha_us = t5.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 4. Lock-free `is_parked_slot_p2p_pinned` (0 active pins) vs mutex lock.
        let t6 = Instant::now();
        for _ in 0..500_000 {
            black_box(dm.is_parked_slot_p2p_pinned(1, 300));
        }
        let pin_check_ns = t6.elapsed().as_secs_f64() * 1e9 / 500_000.0;

        eprintln!(
            "\n=== Wide P2P Hydration Zen-3 Microbench (hot={HOT_ROWS}, cached=2559, lives=256, prompt=32k) ===\n\
             free-row scan (no alias):    naive={naive_us:.1} us -> new={fast_us:.2} us ({:.1}x)\n\
             free-row scan (with alias):  naive={naive_alias_us:.1} us -> new={fast_alias_us:.2} us ({:.1}x)\n\
             0-peer Wide cold arrival:    new={zero_peer_ns:.1} ns (vs uncached 32k SHA-256 alone={uncached_sha_us:.1} us, {:.0}x)\n\
             0-pin p2p pin check:         new={pin_check_ns:.2} ns\n",
            naive_us / fast_us,
            naive_alias_us / fast_alias_us,
            (uncached_sha_us * 1e3) / zero_peer_ns.max(0.1),
        );
    }

    #[test]
    fn epoch_digest_cache_persists_across_epochs_and_incremental_parked_sync_skips_unchanged() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        let dm = world.dual_mode_arc().expect("dm");

        // Park 6 distinct 12-page checkpoints on rank 0.
        let mut prefixes = Vec::new();
        for idx in 0..6usize {
            let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32)
                .map(|i| (idx as u32 + 1) * 10_000 + i)
                .collect();
            let slot = 6 + idx as i64;
            let _ = park_checkpoint_with_vram_pattern(
                &mut r0,
                &table,
                &backend,
                &prefix,
                slot,
                None,
                0x20 + idx as u8,
            );
            prefixes.push((slot, prefix));
        }
        assert_eq!(dm.wide_parked_sync_calls(0), 6);

        // Epoch 1: build warm `DualModeDigestCache` from `r0.dual_mode_digests`,
        // record a live lane, and restore on epoch exit after final parked sync.
        let mut ep1 = super::super::dual_mode_step::DualModeEpochState::with_digests(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
            std::mem::take(&mut r0.dual_mode_digests),
        );
        r0.sync_parked_checkpoints_to_dual_mode(&mut ep1);
        let ring_key = (r0.cached.ring_id(), r0.cached.epoch());
        let blocks1 = ep1.digests.refresh_cached_with_peer_versioned(
            &r0.cached,
            ring_key,
            &r0.peer_block_cache,
            PAGE_TOKENS,
        );
        let lane_ids = Arc::new((0..(4 * PAGE_TOKENS) as u32).collect::<Vec<_>>());
        let _ = ep1
            .digests
            .lane_block_digests(777, &lane_ids, &[], 4, PAGE_TOKENS);
        assert!(ep1.digests.has_lanes());
        r0.cleanup_dual_mode_epoch(&mut ep1);
        r0.sync_parked_checkpoints_to_dual_mode(&mut ep1);
        r0.restore_dual_mode_digests(&mut ep1);
        assert!(
            !r0.dual_mode_digests.has_lanes(),
            "restore_dual_mode_digests must clear stale per-lane digest state"
        );
        assert_eq!(
            dm.wide_parked_sync_calls(0),
            6,
            "epoch sync on unchanged cached ring must not re-register surviving checkpoints"
        );
        let rebuilds_after_ep1 = r0.dual_mode_digests.cached_rebuilds();
        let full_after_ep1 = r0.dual_mode_digests.full_index_rebuilds();

        // Epoch 2 (idle-to-active gap with unchanged cache): 0 cached rebuilds,
        // 0 full index rebuilds, 0 parked checkpoint re-registrations.
        let mut ep2 = super::super::dual_mode_step::DualModeEpochState::with_digests(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
            std::mem::take(&mut r0.dual_mode_digests),
        );
        r0.sync_parked_checkpoints_to_dual_mode(&mut ep2);
        let blocks2 = ep2.digests.refresh_cached_with_peer_versioned(
            &r0.cached,
            (r0.cached.ring_id(), r0.cached.epoch()),
            &r0.peer_block_cache,
            PAGE_TOKENS,
        );
        assert_eq!(blocks2, blocks1);
        assert_eq!(ep2.digests.cached_rebuilds(), rebuilds_after_ep1);
        assert_eq!(ep2.digests.full_index_rebuilds(), full_after_ep1);
        assert_eq!(dm.wide_parked_sync_calls(0), 6);
        r0.restore_dual_mode_digests(&mut ep2);

        // Epoch 3 (cached hit promotes entry 4 -> 0 between epochs):
        // 0 full index rebuilds and 0 parked checkpoint re-registrations.
        r0.cached
            .promote_hit_to_front(4, &mut r0.resident_chain_index, |e| {
                e.last_used = e.last_used.saturating_add(1);
            });
        let mut ep3 = super::super::dual_mode_step::DualModeEpochState::with_digests(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
            std::mem::take(&mut r0.dual_mode_digests),
        );
        r0.sync_parked_checkpoints_to_dual_mode(&mut ep3);
        let blocks3 = ep3.digests.refresh_cached_with_peer_versioned(
            &r0.cached,
            (r0.cached.ring_id(), r0.cached.epoch()),
            &r0.peer_block_cache,
            PAGE_TOKENS,
        );
        assert_eq!(blocks3, blocks1);
        assert_eq!(ep3.digests.full_index_rebuilds(), full_after_ep1);
        assert_eq!(dm.wide_parked_sync_calls(0), 6);
        r0.restore_dual_mode_digests(&mut ep3);

        // Epoch 4 (1 newly parked checkpoint): incremental sync registers ONLY
        // the 1 new entry (total 7, never wiping the 6 existing `synced_ids`).
        let extra_prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 90_000 + i).collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &extra_prefix,
            15,
            None,
            0x77,
        );
        assert_eq!(dm.wide_parked_sync_calls(0), 7);
        let mut ep4 = super::super::dual_mode_step::DualModeEpochState::with_digests(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
            std::mem::take(&mut r0.dual_mode_digests),
        );
        r0.sync_parked_checkpoints_to_dual_mode(&mut ep4);
        assert_eq!(dm.wide_parked_sync_calls(0), 7);
        r0.restore_dual_mode_digests(&mut ep4);

        // Optimistic retirement + rollback (`resync_wide_parked_checkpoints` uses
        // `ForceRepublishAll`) still republishes the surviving slot for peers.
        let (target_slot, target_prefix) = &prefixes[0];
        assert!(r0.try_retire_parked_slot_for_mutation(*target_slot));
        let mut prompt = target_prefix.clone();
        prompt.extend((0..128u32).map(|i| 99_000 + i));
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt.clone(), None), &[]),
            "retired slot must stay hidden until rollback resync"
        );
        r0.resync_wide_parked_checkpoints();
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
            "ForceRepublishAll resync must republish surviving slot after aborted mutation"
        );
    }

    #[test]
    fn refused_wide_p2p_hydrated_restore_quarantines_peer_source_across_retries() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        let mut r2 = make_wide_serving(2, &world, true);

        let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 44_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix, 9, None, 0x5A);
        let mut prompt = prefix;
        prompt.extend((0..128u32).map(|i| 88_000 + i));
        let input = make_text_input(prompt, None);

        // Attempt 1 on Rank 1 hydrates Rank 0's checkpoint and records its peer
        // source checkpoint_id keyed by monotonic local `entry.seq`.
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]),
            "Attempt 1 must hydrate Rank 0's parked checkpoint"
        );
        let (hydrated_slot, hydrated_seq) = r1
            .cached
            .front()
            .map(|e| (e.slot, e.seq))
            .expect("hydrated entry on Rank 1");
        assert!(
            r1.wide_p2p_hydrated_sources.contains_key(&hydrated_seq),
            "hydrated entry must record its peer source checkpoint_id by seq"
        );

        // Simulated `restore1 status 3, error 72` refusal on Rank 1 invalidates
        // the hydrated local row and quarantines Rank 0's peer source.
        r1.invalidate_prefix_entry(hydrated_slot, "restore1 status 3, error 72");
        assert!(
            !r1.wide_p2p_hydrated_sources.contains_key(&hydrated_seq),
            "source tracking entry must be cleared on invalidation"
        );

        // Even after Rank 0 forces a full resync, Retry #2 on Rank 1 and sibling
        // Rank 2 must NOT re-hydrate the refused Rank 0 checkpoint.
        r0.resync_wide_parked_checkpoints();
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&input, &[]),
            "Retry #2 on Rank 1 must not re-hydrate quarantined peer checkpoint"
        );
        assert!(
            !r2.try_hydrate_wide_peer_prefix_for_input(&input, &[]),
            "sibling Rank 2 must not re-hydrate quarantined peer checkpoint"
        );
    }

    #[test]
    fn rekeyed_overflow_hydrated_entry_quarantines_peer_source_and_clears_on_eviction() {
        let (world, table, backend) = make_mock_world(4);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        let mut r2 = make_wide_serving(2, &world, true);

        // Case A: Hydrated hot row demoted to virtual overflow slot (`rekey_slot_in_place`)
        // then refused on `restore1` must still quarantine Rank 0's peer source and
        // leave `wide_p2p_hydrated_sources` empty (no missed quarantine, no leak).
        let prefix_a: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 61_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_a, 9, None, 0x6A);
        let mut prompt_a = prefix_a;
        prompt_a.extend((0..128u32).map(|i| 91_000 + i));
        let input_a = make_text_input(prompt_a, None);
        assert!(r1.try_hydrate_wide_peer_prefix_for_input(&input_a, &[]));
        let (hot_slot_a, seq_a) = r1
            .cached
            .front()
            .map(|e| (e.slot, e.seq))
            .expect("hydrated entry A");
        let virt_slot_a = 325i64;
        assert!(r1.try_retire_parked_slot_for_mutation(hot_slot_a));
        assert!(r1.cached.rekey_slot_in_place(
            0,
            hot_slot_a,
            virt_slot_a,
            &mut r1.resident_chain_index
        ));
        assert!(r1.wide_p2p_hydrated_sources.contains_key(&seq_a));

        r1.invalidate_prefix_entry(virt_slot_a, "restore1 status 3, error 72");
        assert!(
            r1.wide_p2p_hydrated_sources.is_empty(),
            "invalidation after overflow rekey must remove seq tracking with zero leak"
        );
        r0.resync_wide_parked_checkpoints();
        assert!(
            !r1.try_hydrate_wide_peer_prefix_for_input(&input_a, &[]),
            "Retry #2 on Rank 1 must not re-hydrate quarantined source after overflow rekey"
        );
        assert!(
            !r2.try_hydrate_wide_peer_prefix_for_input(&input_a, &[]),
            "Rank 2 must not re-hydrate quarantined source after overflow rekey"
        );

        // Case B: Hydrated hot row demoted to virtual overflow slot then evicted
        // normally via `clear_released_entries` must leave `wide_p2p_hydrated_sources` empty.
        let prefix_b: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 71_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_b, 10, None, 0x7B);
        let mut prompt_b = prefix_b;
        prompt_b.extend((0..128u32).map(|i| 92_000 + i));
        let input_b = make_text_input(prompt_b, None);
        assert!(r1.try_hydrate_wide_peer_prefix_for_input(&input_b, &[]));
        let (hot_slot_b, seq_b) = r1
            .cached
            .front()
            .map(|e| (e.slot, e.seq))
            .expect("hydrated entry B");
        let virt_slot_b = 330i64;
        assert!(r1.try_retire_parked_slot_for_mutation(hot_slot_b));
        assert!(r1.cached.rekey_slot_in_place(
            0,
            hot_slot_b,
            virt_slot_b,
            &mut r1.resident_chain_index
        ));
        assert!(r1.wide_p2p_hydrated_sources.contains_key(&seq_b));

        let removed =
            crate::serve::cache::take_with_descendants(&mut r1.cached, |e| e.slot == virt_slot_b);
        assert_eq!(removed.len(), 1);
        r1.clear_released_entries(removed);
        assert!(
            r1.wide_p2p_hydrated_sources.is_empty(),
            "normal eviction after overflow rekey must remove seq tracking with zero leak"
        );
    }
}

#[cfg(test)]
mod virtual_tests;

#[cfg(test)]
mod pinned_tests;

#[cfg(test)]
mod vmm_demote_tests;
