use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::*;

pub(super) const INLINE_BITSET_WORDS: usize = 64;
pub(super) const TRANSFER_RING_DENSE_LIMIT: usize = 65_536;
pub(super) const TRANSFER_ALIAS_PAGE_DENSE_LIMIT: usize = 262_144;
pub(super) const UNIQUE_PAGE_DENSE_LIMIT: usize = 1 << 20;
pub(super) const UNIQUE_PAGE_RETAIN_CAP: usize = 8_192;
pub(super) const UNIQUE_PAGE_SHRINK_STREAK: u32 = 32;
pub(super) const UNIQUE_PAGE_OVERFLOW_RETAIN_CAP: usize = 4_096;

/// Fast zero-`unsafe` SplitMix64 hasher for trusted internal `u64`/`i64` keys
/// (`lane_id`, `CachePrefix.slot`) in dual-mode transition and release maps.
#[derive(Default)]
pub(super) struct FastIntHasher(u64);

impl Hasher for FastIntHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
}

pub(super) type FastIntBuildHasher = BuildHasherDefault<FastIntHasher>;
pub(super) type FastU64Map<V> = HashMap<u64, V, FastIntBuildHasher>;
pub(super) type FastSlotMap<V> = HashMap<i64, V, FastIntBuildHasher>;
pub(super) type FastSlotSet = std::collections::HashSet<i64, FastIntBuildHasher>;
pub(super) type FastI32Set = std::collections::HashSet<i32, FastIntBuildHasher>;

#[inline]
pub(super) fn fast_u64_map<V>(cap: usize) -> FastU64Map<V> {
    HashMap::with_capacity_and_hasher(cap, FastIntBuildHasher::default())
}

#[inline]
pub(super) fn fast_slot_map<V>(cap: usize) -> FastSlotMap<V> {
    HashMap::with_capacity_and_hasher(cap, FastIntBuildHasher::default())
}

/// Compact per-lane block-index bitset storing up to `256` blocks (`32k`
/// tokens at `128` tokens/page) inline with zero heap allocation, growing to a
/// single `Vec<u64>` for longer contexts.
pub(super) enum LaneBlockBits {
    Inline([u64; 4]),
    Heap(Vec<u64>),
}

impl Default for LaneBlockBits {
    #[inline]
    fn default() -> Self {
        Self::Inline([0u64; 4])
    }
}

impl LaneBlockBits {
    #[inline]
    pub(super) fn insert(&mut self, block_index: usize) {
        let word = block_index >> 6;
        let bit = 1u64 << (block_index & 63);
        match self {
            Self::Inline(w) if word < w.len() => {
                w[word] |= bit;
            }
            Self::Inline(w) => {
                let mut v = Vec::with_capacity(word + 1);
                v.extend_from_slice(w);
                v.resize(word + 1, 0);
                v[word] |= bit;
                *self = Self::Heap(v);
            }
            Self::Heap(v) => {
                if word >= v.len() {
                    v.resize(word + 1, 0);
                }
                v[word] |= bit;
            }
        }
    }

    #[inline]
    pub(super) fn contains(&self, block_index: usize) -> bool {
        let word = block_index >> 6;
        let bit = 1u64 << (block_index & 63);
        match self {
            Self::Inline(w) => word < w.len() && (w[word] & bit) != 0,
            Self::Heap(v) => word < v.len() && (v[word] & bit) != 0,
        }
    }
}

/// O(1) `(lane_id, block_index)` membership index replacing
/// `BTreeSet<(u64, usize)>` in `commit_rank_phase2`.
pub(super) struct BoundBlockSet {
    by_lane: FastU64Map<LaneBlockBits>,
}

impl BoundBlockSet {
    #[inline]
    pub(super) fn with_lane_capacity(lanes: usize) -> Self {
        Self {
            by_lane: fast_u64_map(lanes),
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, lane_id: u64, block_index: usize) {
        self.by_lane.entry(lane_id).or_default().insert(block_index);
    }

    #[inline]
    pub(super) fn contains(&self, lane_id: u64, block_index: usize) -> bool {
        self.by_lane
            .get(&lane_id)
            .is_some_and(|bits| bits.contains(block_index))
    }
}

/// Precomputed O(1) / O(log K) alias lookup index over `Serving::snapshot_pages`
/// for `harvest_mirror_blocks`, `clear_all_mirrors`, `prune_retired_mirrors`,
/// and `apply_mirror_outcomes`.
///
/// Exact equivalence: `self.contains(pid) == ranges.iter().any(|r| r.contains(&pid))`
/// for every `pid: u32`, while reducing empty-range checks to zero work and
/// populated alias checks from `O(|snapshot_pages|)` per block to `O(1)`
/// (dense bitset) or `O(log K)` (merged intervals).
pub(super) enum SnapshotPageAliasIndex {
    Empty,
    InlineBitset {
        base: u32,
        end: u32,
        words: [u64; INLINE_BITSET_WORDS],
    },
    HeapBitset {
        base: u32,
        end: u32,
        words: Vec<u64>,
    },
    SortedIntervals(Vec<(u32, u32)>),
}

impl SnapshotPageAliasIndex {
    const INLINE_SPAN: u64 = (INLINE_BITSET_WORDS * 64) as u64;
    const HEAP_SPAN: u64 = TRANSFER_ALIAS_PAGE_DENSE_LIMIT as u64;

    pub(super) fn from_ranges(ranges: &[std::ops::Range<u32>]) -> Self {
        let mut min_start = u32::MAX;
        let mut max_end = 0u32;
        let mut non_empty = 0usize;
        for r in ranges {
            if r.start < r.end {
                min_start = min_start.min(r.start);
                max_end = max_end.max(r.end);
                non_empty += 1;
            }
        }
        if non_empty == 0 {
            return Self::Empty;
        }
        let span = u64::from(max_end) - u64::from(min_start);
        if span <= Self::INLINE_SPAN {
            let mut words = [0u64; INLINE_BITSET_WORDS];
            for r in ranges {
                if r.start < r.end {
                    bitset_set_range(
                        &mut words,
                        (r.start - min_start) as usize,
                        (r.end - min_start) as usize,
                    );
                }
            }
            return Self::InlineBitset {
                base: min_start,
                end: max_end,
                words,
            };
        }
        if span <= Self::HEAP_SPAN {
            let mut words = vec![0u64; (span as usize).div_ceil(64)];
            for r in ranges {
                if r.start < r.end {
                    bitset_set_range(
                        &mut words,
                        (r.start - min_start) as usize,
                        (r.end - min_start) as usize,
                    );
                }
            }
            return Self::HeapBitset {
                base: min_start,
                end: max_end,
                words,
            };
        }
        let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(non_empty);
        for r in ranges {
            if r.start < r.end {
                intervals.push((r.start, r.end));
            }
        }
        intervals.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
        for (start, end) in intervals {
            if let Some(last) = merged.last_mut() {
                if start <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            merged.push((start, end));
        }
        Self::SortedIntervals(merged)
    }

    #[inline]
    pub(super) fn contains(&self, pid: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::InlineBitset { base, end, words } => {
                if pid < *base || pid >= *end {
                    return false;
                }
                let off = (pid - *base) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::HeapBitset { base, end, words } => {
                if pid < *base || pid >= *end {
                    return false;
                }
                let off = (pid - *base) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::SortedIntervals(intervals) => {
                let pos = intervals.partition_point(|&(start, _)| start <= pid);
                pos > 0 && pid < intervals[pos - 1].1
            }
        }
    }
}

#[derive(Clone)]
pub(super) enum SmallBitset {
    Inline([u64; INLINE_BITSET_WORDS], usize),
    Heap(Vec<u64>),
}

impl SmallBitset {
    pub(super) fn new(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        if words <= INLINE_BITSET_WORDS {
            Self::Inline([0u64; INLINE_BITSET_WORDS], words)
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    pub(super) fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w, n) => &w[..*n],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    pub(super) fn set(&mut self, idx: usize) {
        let w = match self {
            Self::Inline(w, _) => &mut w[idx >> 6],
            Self::Heap(v) => &mut v[idx >> 6],
        };
        *w |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(super) fn contains(&self, idx: usize) -> bool {
        (self.words()[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub(super) fn first_clear_from(&self, start_word: usize, bits: usize) -> Option<usize> {
        for (wi, &word) in self.words().iter().enumerate().skip(start_word) {
            let inv = !word;
            if inv != 0 {
                let idx = (wi << 6) + inv.trailing_zeros() as usize;
                return (idx < bits).then_some(idx);
            }
        }
        None
    }
}

#[inline]
fn bitset_range_masks(start: usize, end: usize) -> (usize, usize, u64, u64) {
    let hi_rem = end & 63;
    (
        start >> 6,
        (end - 1) >> 6,
        u64::MAX << (start & 63),
        if hi_rem == 0 {
            u64::MAX
        } else {
            (1u64 << hi_rem) - 1
        },
    )
}

#[inline]
pub(super) fn bitset_set_range(bits: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (first, last, lo, hi) = bitset_range_masks(start, end);
    if first == last {
        bits[first] |= lo & hi;
    } else {
        bits[first] |= lo;
        bits[first + 1..last].fill(u64::MAX);
        bits[last] |= hi;
    }
}

#[inline]
pub(super) fn bitset_any_set_in_range(bits: &[u64], start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    let (first, last, lo, hi) = bitset_range_masks(start, end);
    if first == last {
        (bits[first] & lo & hi) != 0
    } else {
        (bits[first] & lo) != 0
            || bits[first + 1..last].iter().any(|&w| w != 0)
            || (bits[last] & hi) != 0
    }
}

/// Pre-indexed dense bitset over a physical snapshot ring `[ring_lo..=ring_hi]`
/// amortizing occupied, reserved, pinned, and alias-safety checks across a
/// multi-lane dual-mode transfer batch.
///
/// # Monotonic-batch lifecycle invariant
/// A retained `TransferRowBatchCache` stays valid only across consecutive
/// allocations within a batch while `self.cached`, `lives`, `epoch.mirrors`,
/// `self.peer_block_cache`, `extra_pages`, and `self.reserved_snapshots`
/// removals (such as [`Serving::release_dual_mode_transfer_snapshot_rows`])
/// do not occur between allocations. Reclamation invalidates the cache via
/// `Option::take()`, and any caller that releases rows mid-batch must clear
/// `batch_cache = None` before allocating again.
pub(super) struct TransferRowBatchCache {
    pub(super) ring_lo: i64,
    pub(super) ring_hi: i64,
    pub(super) ring_span: usize,
    pub(super) unavailable: SmallBitset,
    pub(super) alias_unsafe: SmallBitset,
    pub(super) pinned: SmallBitset,
    pub(super) next_free_word: usize,
    #[cfg(debug_assertions)]
    pub(super) expected_reserved_len: usize,
}

/// Lazy fallback lookup index over live, non-poisoned, non-virtual physical
/// slots in `Serving::cached`, built only when the synced
/// `ResidentChainIndex` cannot serve an exact O(1) slot lookup during Narrow
/// published-head pruning (unsynced index or duplicate slots).
pub(super) struct LivePhysicalSlotIndex {
    slot_lo: i64,
    dense_span: usize,
    dense: SmallBitset,
    extra: Option<FastSlotSet>,
}

impl LivePhysicalSlotIndex {
    pub(super) fn build(
        cached: &std::collections::VecDeque<CachedPrefix>,
        slot_lo: i64,
        slot_hi: i64,
        is_virtual: impl Fn(i64) -> bool,
    ) -> Self {
        let dense_span = if slot_hi >= slot_lo {
            usize::try_from(slot_hi.saturating_sub(slot_lo).saturating_add(1))
                .ok()
                .filter(|&s| s <= TRANSFER_RING_DENSE_LIMIT)
                .unwrap_or(0)
        } else {
            0
        };
        let mut dense = SmallBitset::new(dense_span);
        let mut extra: Option<FastSlotSet> = None;
        let span_u64 = dense_span as u64;
        for entry in cached {
            if !entry.poisoned
                && !entry.row_reuse_inflight
                && entry.lease.is_some()
                && !is_virtual(entry.slot)
            {
                let rel = entry.slot.wrapping_sub(slot_lo) as u64;
                if rel < span_u64 {
                    dense.set(rel as usize);
                } else {
                    extra
                        .get_or_insert_with(FastSlotSet::default)
                        .insert(entry.slot);
                }
            }
        }
        Self {
            slot_lo,
            dense_span,
            dense,
            extra,
        }
    }

    #[inline]
    pub(super) fn contains(&self, slot: i64) -> bool {
        let rel = slot.wrapping_sub(self.slot_lo) as u64;
        if rel < self.dense_span as u64 {
            self.dense.contains(rel as usize)
        } else {
            self.extra.as_ref().is_some_and(|s| s.contains(&slot))
        }
    }
}

/// Per-thread generation-stamped page-ID deduplication scratch for
/// [`unique_active_lane_pages`].
///
/// # Per-thread retention bound
/// - Each word covers 64 pages and is reset lazily on first touch in a
///   generation. One million page IDs need at most 256 KiB on 64-bit hosts.
///   Shrink to 8,192 pages after 32 consecutive small rounds.
/// - Larger IDs use a hash set shrunk back to 4,096 entries after use.
pub(super) struct UniquePageScratch {
    pub(super) words: Vec<(u32, u64)>,
    pub(super) cur_gen: u32,
    small_streak: u32,
    pub(super) overflow: FastI32Set,
}

impl UniquePageScratch {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            cur_gen: 0,
            small_streak: 0,
            overflow: FastI32Set::default(),
        }
    }

    fn count(&mut self, lives: &[lanes::Live]) -> usize {
        if self.cur_gen == u32::MAX {
            self.words.fill((0, 0));
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        let gen = self.cur_gen;
        let mut count = 0usize;
        let mut max_dense = 0usize;
        let mut used_overflow = false;
        for lane in lives {
            if lane.done || lane.host_return_pending() {
                continue;
            }
            for &p in &lane.pages {
                if p < 0 {
                    continue;
                }
                let pu = p as usize;
                if pu < UNIQUE_PAGE_DENSE_LIMIT {
                    let word = pu >> 6;
                    if word >= self.words.len() {
                        self.words
                            .resize((word + 1).next_power_of_two().max(4), (0, 0));
                    }
                    max_dense = max_dense.max(pu);
                    let (stamp, bits) = &mut self.words[word];
                    let mask = 1u64 << (pu & 63);
                    if *stamp != gen {
                        *stamp = gen;
                        *bits = mask;
                        count += 1;
                    } else {
                        count += usize::from(*bits & mask == 0);
                        *bits |= mask;
                    }
                } else {
                    used_overflow = true;
                    if self.overflow.insert(p) {
                        count += 1;
                    }
                }
            }
        }
        if used_overflow {
            self.overflow.clear();
            if self.overflow.capacity() > UNIQUE_PAGE_OVERFLOW_RETAIN_CAP {
                self.overflow.shrink_to(UNIQUE_PAGE_OVERFLOW_RETAIN_CAP);
            }
        }
        const RETAIN_WORDS: usize = UNIQUE_PAGE_RETAIN_CAP / 64;
        if self.words.capacity() > RETAIN_WORDS && max_dense < UNIQUE_PAGE_RETAIN_CAP {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= UNIQUE_PAGE_SHRINK_STREAK {
                self.words.truncate(RETAIN_WORDS);
                self.words.shrink_to(RETAIN_WORDS);
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
        count
    }
}

thread_local! {
    pub(super) static UNIQUE_PAGE_SCRATCH: std::cell::RefCell<UniquePageScratch> =
        std::cell::RefCell::new(UniquePageScratch::new());
}

/// Count distinct non-negative KV page IDs held by active lanes using a
/// generation-stamped TLS bitmap with sparse overflow (see [`UniquePageScratch`]).
pub(in crate::serve::dp_ep_wave) fn unique_active_lane_pages(lives: &[lanes::Live]) -> usize {
    if lives.is_empty() {
        return 0;
    }
    UNIQUE_PAGE_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            scratch.count(lives)
        } else {
            lives
                .iter()
                .filter(|l| !l.done && !l.host_return_pending())
                .flat_map(|l| l.pages.iter().copied().filter(|&p| p >= 0))
                .collect::<FastI32Set>()
                .len()
        }
    })
}

impl Serving {
    /// Pin a resident physical KV page backing `digest` from either
    /// `SessionCache` (`claim_reader()`) or follower `DualModePeerBlockCache`
    /// before binding it into a `LiveMirror` or Phase-1 plan.
    pub(in crate::serve) fn pin_dual_mode_block(
        &mut self,
        epoch: &DualModeEpochState,
        digest: BlockDigest,
    ) -> Option<(u32, PinnedBlockSource)> {
        if let Some((pid, slot)) = self.pin_cached_block(epoch, digest) {
            return Some((pid, PinnedBlockSource::CacheSlot(slot)));
        }
        if let Some(pid) = self.peer_block_cache.pin(digest) {
            if self.vmm_vram_page_limit().is_some_and(|limit| pid >= limit) {
                self.peer_block_cache.unpin(digest);
                return None;
            }
            return Some((pid, PinnedBlockSource::PeerBlock(digest)));
        }
        None
    }

    pub(super) fn pin_dual_mode_block_with_slot_hint(
        &mut self,
        epoch: &DualModeEpochState,
        digest: BlockDigest,
        last_slot_hint: &mut Option<(i64, usize)>,
    ) -> Option<(u32, PinnedBlockSource)> {
        if let Some((pid, slot)) =
            self.pin_cached_block_with_slot_hint(epoch, digest, Some(last_slot_hint))
        {
            return Some((pid, PinnedBlockSource::CacheSlot(slot)));
        }
        if let Some(pid) = self.peer_block_cache.pin(digest) {
            if self.vmm_vram_page_limit().is_some_and(|limit| pid >= limit) {
                self.peer_block_cache.unpin(digest);
                return None;
            }
            return Some((pid, PinnedBlockSource::PeerBlock(digest)));
        }
        None
    }

    /// Pin a `CachedPrefix` entry backing `digest` via `claim_reader()` before
    /// binding its physical KV page into a `LiveMirror` or Phase-1 plan.
    pub(in crate::serve) fn pin_cached_block(
        &mut self,
        epoch: &DualModeEpochState,
        digest: BlockDigest,
    ) -> Option<(u32, i64)> {
        self.pin_cached_block_with_slot_hint(epoch, digest, None)
    }

    fn pin_cached_block_with_slot_hint(
        &mut self,
        epoch: &DualModeEpochState,
        digest: BlockDigest,
        last_slot_hint: Option<&mut Option<(i64, usize)>>,
    ) -> Option<(u32, i64)> {
        let (pid, slot, pos_hint) = epoch
            .digests
            .lookup_cached_block_page_slot_pos_with(&self.cached, digest)?;
        if self.vmm_vram_page_limit().is_some_and(|limit| pid >= limit) {
            return None;
        }
        let idx = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, slot)
        {
            Some(Some(idx)) => {
                let entry = &self.cached[idx];
                if !entry.poisoned
                    && !entry.row_reuse_inflight
                    && cached_entry_owns_page_hint(entry, pid, pos_hint)
                {
                    Some(idx)
                } else {
                    None
                }
            }
            Some(None) => None,
            None => {
                let hinted = last_slot_hint
                    .as_deref()
                    .copied()
                    .flatten()
                    .filter(|&(hint_slot, hint_idx)| {
                        hint_slot == slot
                            && self.cached.get(hint_idx).is_some_and(|entry| {
                                entry.slot == slot
                                    && !entry.poisoned
                                    && !entry.row_reuse_inflight
                                    && cached_entry_owns_page_hint(entry, pid, pos_hint)
                            })
                    })
                    .map(|(_, hint_idx)| hint_idx);
                if hinted.is_some() {
                    hinted
                } else {
                    let mut found = None;
                    let mut saw_same_slot = false;
                    for (i, entry) in self.cached.iter().enumerate() {
                        if entry.slot == slot {
                            if !entry.poisoned
                                && !entry.row_reuse_inflight
                                && cached_entry_owns_page_hint(entry, pid, pos_hint)
                            {
                                if !saw_same_slot {
                                    if let Some(hint_cell) = last_slot_hint {
                                        *hint_cell = Some((slot, i));
                                    }
                                }
                                found = Some(i);
                                break;
                            }
                            saw_same_slot = true;
                        }
                    }
                    found
                }
            }
        }?;
        self.cached
            .mutate_metadata_at(idx, &mut self.resident_chain_index, |entry| {
                entry.claim_reader();
            });
        Some((pid, slot))
    }

    #[inline]
    fn release_single_cached_slot_n(&mut self, slot: i64, count: usize) {
        if count == 0 {
            return;
        }
        let idx = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, slot)
        {
            Some(Some(idx)) => Some(idx),
            Some(None) => None,
            None => self.cached.iter().position(|e| e.slot == slot),
        };
        if let Some(idx) = idx {
            self.cached
                .mutate_metadata_at(idx, &mut self.resident_chain_index, |entry| {
                    release_readers_n(entry, count);
                });
        }
    }

    fn release_slot_counts_unsynced(&mut self, counts: &mut FastSlotMap<usize>) {
        if counts.is_empty() {
            return;
        }
        for idx in 0..self.cached.len() {
            let slot = self.cached[idx].slot;
            if let Some(count) = counts.remove(&slot) {
                self.cached
                    .mutate_metadata_at(idx, &mut self.resident_chain_index, |entry| {
                        release_readers_n(entry, count);
                    });
                if counts.is_empty() {
                    break;
                }
            }
        }
    }

    /// Release reader pins previously claimed by [`Self::pin_cached_block`].
    pub(in crate::serve) fn release_cached_pins(&mut self, slots: &[i64]) {
        if slots.is_empty() {
            return;
        }
        let indexed = self.resident_chain_index.is_synced_to_ring(&self.cached)
            && !self.resident_chain_index.has_duplicate_slots();
        if indexed {
            let mut run_slot = slots[0];
            let mut run_len = 1usize;
            for &slot in &slots[1..] {
                if slot == run_slot {
                    run_len += 1;
                } else {
                    self.release_single_cached_slot_n(run_slot, run_len);
                    run_slot = slot;
                    run_len = 1;
                }
            }
            self.release_single_cached_slot_n(run_slot, run_len);
            return;
        }
        let first = slots[0];
        let mut first_count = 1usize;
        let mut extra: Option<FastSlotMap<usize>> = None;
        for &slot in &slots[1..] {
            if slot == first && extra.is_none() {
                first_count += 1;
            } else {
                let map = extra.get_or_insert_with(|| {
                    let mut m = fast_slot_map(8);
                    m.insert(first, first_count);
                    m
                });
                *map.entry(slot).or_insert(0) += 1;
            }
        }
        if let Some(mut counts) = extra {
            self.release_slot_counts_unsynced(&mut counts);
        } else {
            self.release_single_cached_slot_n(first, first_count);
        }
    }

    /// Release reader pins previously claimed by [`Self::pin_dual_mode_block`].
    pub(in crate::serve) fn release_pinned_blocks(&mut self, pins: &[PinnedBlockSource]) {
        if pins.is_empty() {
            return;
        }
        let indexed = self.resident_chain_index.is_synced_to_ring(&self.cached)
            && !self.resident_chain_index.has_duplicate_slots();
        if indexed {
            let mut run: Option<(i64, usize)> = None;
            for &pin in pins {
                match pin {
                    PinnedBlockSource::CacheSlot(slot) => match &mut run {
                        Some((rslot, rlen)) if *rslot == slot => *rlen += 1,
                        Some((rslot, rlen)) => {
                            let (prev_slot, prev_len) = (*rslot, *rlen);
                            *rslot = slot;
                            *rlen = 1;
                            self.release_single_cached_slot_n(prev_slot, prev_len);
                        }
                        None => run = Some((slot, 1)),
                    },
                    PinnedBlockSource::PeerBlock(digest) => {
                        self.peer_block_cache.unpin(digest);
                    }
                }
            }
            if let Some((rslot, rlen)) = run {
                self.release_single_cached_slot_n(rslot, rlen);
            }
            return;
        }
        let mut first: Option<(i64, usize)> = None;
        let mut extra: Option<FastSlotMap<usize>> = None;
        for &pin in pins {
            match pin {
                PinnedBlockSource::CacheSlot(slot) => {
                    if let Some(map) = extra.as_mut() {
                        *map.entry(slot).or_insert(0) += 1;
                    } else if let Some((fslot, fcount)) = first.as_mut() {
                        if *fslot == slot {
                            *fcount += 1;
                        } else {
                            let mut m = fast_slot_map(8);
                            m.insert(*fslot, *fcount);
                            *m.entry(slot).or_insert(0) += 1;
                            extra = Some(m);
                        }
                    } else {
                        first = Some((slot, 1));
                    }
                }
                PinnedBlockSource::PeerBlock(digest) => {
                    self.peer_block_cache.unpin(digest);
                }
            }
        }
        if let Some(mut counts) = extra {
            self.release_slot_counts_unsynced(&mut counts);
        } else if let Some((fslot, fcount)) = first {
            self.release_single_cached_slot_n(fslot, fcount);
        }
    }

    /// Release a retired follower `LiveMirror`'s pins and harvest every
    /// exclusively owned, immutable completed whole-block KV page into
    /// `self.peer_block_cache` so future turns and `Wide -> Narrow` flips
    /// reuse them with 0-byte `PeerCachedPageBind` hits.
    pub(super) fn harvest_mirror_blocks_with_alias_index(
        &mut self,
        mut mirror: LiveMirror,
        alias_index: &mut Option<SnapshotPageAliasIndex>,
    ) {
        self.release_pinned_blocks(&mirror.pinned_blocks);
        if self.context_dead || self.abandoned_launch {
            return;
        }
        let page_tokens = self.page_tokens.max(1);
        let vram_limit = self.vmm_vram_page_limit();
        let complete_blocks = (mirror.consumed_tokens / page_tokens)
            .min(mirror.block_digests.len())
            .min(mirror.pages.len())
            .min(mirror.page_leases.len());
        for b in 0..complete_blocks {
            let Some(lease) = mirror.page_leases[b].take() else {
                continue;
            };
            let Ok(pid) = u32::try_from(mirror.pages[b]) else {
                continue;
            };
            if vram_limit.is_some_and(|limit| pid >= limit) {
                continue;
            }
            if lease.pages().first().copied() != Some(u64::from(pid)) {
                continue;
            }
            if !self.snapshot_pages.is_empty()
                && alias_index
                    .get_or_insert_with(|| {
                        SnapshotPageAliasIndex::from_ranges(&self.snapshot_pages)
                    })
                    .contains(pid)
            {
                continue;
            }
            self.peer_block_cache
                .insert(mirror.block_digests[b], pid, Some(lease));
        }
    }

    /// Insert or replace a follower `LiveMirror`, releasing any prior mirror's
    /// reader pins and prearmed Engram slot cleanly.
    pub(super) fn insert_mirror(
        &mut self,
        epoch: &mut DualModeEpochState,
        lane_id: u64,
        mirror: LiveMirror,
    ) {
        epoch.mirror_prearmed.remove(&lane_id);
        if let Some(prev) = epoch.mirrors.insert(lane_id, mirror) {
            self.release_pinned_blocks(&prev.pinned_blocks);
        }
    }

    /// Drop every follower `LiveMirror`, optionally harvesting completed whole
    /// blocks into `self.peer_block_cache` (true on quiesced `WidenImmediate`).
    pub(super) fn clear_all_mirrors(&mut self, epoch: &mut DualModeEpochState, harvest: bool) {
        epoch.mirror_prearmed.clear();
        let mirrors = std::mem::take(&mut epoch.mirrors);
        let mut alias_index = None;
        for (lane_id, mirror) in mirrors {
            if harvest {
                self.harvest_retired_mirror_auto(epoch, lane_id, mirror, &mut alias_index);
            } else {
                self.release_pinned_blocks(&mirror.pinned_blocks);
            }
        }
    }

    /// Visit every KV page protected against snapshot-row alias overlap;
    /// contiguous `stored_pages` runs arrive via `on_range(page_base, count)`.
    pub(super) fn for_each_transfer_protected_page<S>(
        &self,
        lives: &[Live],
        epoch: &DualModeEpochState,
        extra_pages: &[u32],
        state: &mut S,
        mut on_page: impl FnMut(&mut S, u32),
        mut on_range: impl FnMut(&mut S, i64, usize),
    ) {
        for lane in lives.iter().filter(|l| !l.done) {
            for &p in &lane.pages {
                if let Ok(pid) = u32::try_from(p) {
                    on_page(state, pid);
                }
            }
        }
        for mirror in epoch.mirrors.values() {
            for &p in &mirror.pages {
                if let Ok(pid) = u32::try_from(p) {
                    on_page(state, pid);
                }
            }
        }
        for &pid in extra_pages {
            on_page(state, pid);
        }
        for pid in self.peer_block_cache.all_page_ids() {
            on_page(state, pid);
        }
        for entry in &self.cached {
            if !entry.pages.is_empty() {
                for &p in &entry.pages {
                    if let Ok(pid) = u32::try_from(p) {
                        on_page(state, pid);
                    }
                }
            } else if entry.stored_pages > 0 {
                on_range(state, entry.page_base, entry.stored_pages);
            }
        }
    }

    pub(super) fn collect_transfer_protected_pages(
        &self,
        lives: &[Live],
        epoch: &DualModeEpochState,
        extra_pages: &[u32],
    ) -> BTreeSet<u32> {
        let mut protected = BTreeSet::new();
        self.for_each_transfer_protected_page(
            lives,
            epoch,
            extra_pages,
            &mut protected,
            |set, pid| {
                set.insert(pid);
            },
            |set, base, count| {
                for i in 0..count {
                    if let Ok(pid) = u32::try_from(base + i as i64) {
                        set.insert(pid);
                    }
                }
            },
        );
        protected
    }

    /// Synchronize `epoch.digests` with the rank's Two-Tier VMM residency
    /// bounds and page-swap epoch before any cached-block lookup or refresh
    /// (O(1) no-op on pure-VRAM boots or waves without physical page swaps).
    #[inline]
    pub(super) fn sync_epoch_digests_vmm_state(&self, epoch: &mut DualModeEpochState) {
        epoch
            .digests
            .sync_vmm_tier_state(self.vmm_vram_page_limit(), self.vmm_page_swap_epoch());
    }

    /// Count idle cached KV pages strictly in GDDR7 VRAM (`pid < vram_limit`)
    /// that can be reclaimed for BAR1 P2P mirrors without preempting any live
    /// request or active chain descendant.
    fn idle_cached_vram_reclaimable_pages(
        &self,
        vram_limit: u32,
        ctx: &EvictionContext<'_>,
    ) -> usize {
        if self.cached.is_empty() {
            return 0;
        }
        let vram_limit_u64 = u64::from(vram_limit);
        let entry_vram_pages = |entry: &CachedPrefix| -> usize {
            entry
                .lease
                .as_ref()
                .map_or(0, |lease| lease.pages_below(vram_limit_u64))
        };
        let blocked = crate::serve::cache::reclaim_slot_presence(&self.cached, ctx, true, None);
        self.cached
            .iter()
            .filter(|entry| {
                !blocked
                    .as_ref()
                    .is_some_and(|slots| slots.contains(entry.slot))
            })
            .map(entry_vram_pages)
            .sum()
    }

    /// Reclaim GDDR7 VRAM pages until `vram_free >= want_vram_free` on a
    /// Two-Tier VMM pool: first demote idle VRAM prefixes into L2
    /// `Host-NUMA VMM` (keeping checkpoints warm in `self.cached` with zero
    /// `HostTier` park / host-RAM growth when L2 has headroom), then fall back
    /// to [`Self::evict_idle_vram_prefixes_until`] only for any remaining
    /// shortfall that VMM demotion could not satisfy (e.g. active
    /// `phase1_source_hold`, non-demotable entries, or fixtures without a VMM
    /// runtime). Returns total cached prefixes evicted across both L2
    /// Host-VMM eviction (when Host-VMM is saturated) and the fallback pass.
    pub(in crate::serve) fn reclaim_idle_vram_prefixes_until(
        &mut self,
        want_vram_free: usize,
    ) -> usize {
        let mut evicted = 0usize;
        if let Some(ts) = self
            .kv_pool
            .as_ref()
            .filter(|pool| pool.has_host_vmm_tier())
            .map(ember_core::PagePool::tier_stats)
        {
            if ts.vram_free < want_vram_free && (ts.host_vmm_free > 0 || ts.host_vmm_in_use > 0) {
                let evictions_before = self.prefix_hook.metrics().evictions;
                self.reclaim_vram_to_host_vmm(want_vram_free);
                evicted = self
                    .prefix_hook
                    .metrics()
                    .evictions
                    .saturating_sub(evictions_before) as usize;
            }
            if self
                .kv_pool
                .as_ref()
                .is_some_and(|pool| pool.tier_stats().vram_free >= want_vram_free)
            {
                return evicted;
            }
        }
        evicted.saturating_add(self.evict_idle_vram_prefixes_until(want_vram_free))
    }

    /// Evict idle cached prefixes holding GDDR7 VRAM pages until the two-tier
    /// `PagePool` has at least `want_vram_free` free VRAM pages (leaving
    /// Host-NUMA-only cached prefixes untouched whenever direct VRAM leaves
    /// exist). Preserves leaves-first chain eviction order and never peels a
    /// Host-VMM child whose VRAM ancestor is pinned by an active or protected
    /// slot.
    pub(in crate::serve) fn evict_idle_vram_prefixes_until(
        &mut self,
        want_vram_free: usize,
    ) -> usize {
        #[derive(Default)]
        struct Slot {
            parent: Option<i64>,
            children: usize,
            entries: usize,
            blocked: bool,
            vram: bool,
        }

        let mut slots: FastSlotMap<Slot> = fast_slot_map(0);
        let mut evicted = 0usize;
        let now_ms = self.cache_now_ms();
        let pins = self.continuations.snapshot_pinned_anchors(now_ms);
        while let Some((vram_free, vram_limit)) = self.kv_pool.as_ref().map(|pool| {
            let ts = pool.tier_stats();
            (ts.vram_free, ts.vram_capacity as u64)
        }) {
            if vram_free >= want_vram_free {
                break;
            }
            let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            )
            .with_pinned_anchors(pins.as_deref());
            // A leaf release only changes child counts. Keep the graph for
            // the burst, but re-price survivors with the current host context.
            if slots.is_empty() {
                slots.reserve(self.cached.len());
                let mut any_vram = false;
                for entry in &self.cached {
                    let node = slots.entry(entry.slot).or_default();
                    node.entries += 1;
                    node.vram |= entry
                        .lease
                        .as_ref()
                        .is_some_and(|lease| lease.pages_below(vram_limit) != 0);
                    any_vram |= node.vram;
                    if node.entries == 1 {
                        node.parent = entry.parent_slot();
                    }
                    if let Some(parent) = entry.parent_slot() {
                        slots.entry(parent).or_default().children += 1;
                    }
                }
                if !any_vram {
                    break;
                }
                if let Some(blocked) =
                    crate::serve::cache::reclaim_slot_presence(&self.cached, &evict_ctx, true, None)
                {
                    for (&slot, node) in &mut slots {
                        node.blocked |= blocked.contains(slot);
                    }
                }
                if !self.phase1_source_hold.active_pages.is_empty() {
                    for entry in &self.cached {
                        let Some(lease) = entry.lease.as_ref() else {
                            continue;
                        };
                        if !self.phase1_source_hold_overlaps_lease(lease) {
                            continue;
                        }
                        if let Some(node) = slots.get_mut(&entry.slot) {
                            node.blocked = true;
                        }
                    }
                }
            }

            let leaves = self.cached.iter().enumerate().filter(|(_, entry)| {
                let node = &slots[&entry.slot];
                node.children == 0 && !node.blocked
            });
            let direct = leaves
                .clone()
                .filter(|(_, e)| slots[&e.slot].vram)
                .min_by_key(|(_, e)| idle_victim_rank_with(e, now_ms, &evict_ctx));
            let victim = direct.or_else(|| {
                // Only peel a host leaf if it exposes an unblocked VRAM
                // ancestor. Use each alias's own first edge as before.
                leaves
                    .filter(|(_, entry)| {
                        let mut cur = entry.parent_slot();
                        for _ in 0..=self.cached.len() {
                            let Some(parent) = cur else { break };
                            let node = &slots[&parent];
                            if node.blocked {
                                break;
                            }
                            if node.vram {
                                return true;
                            }
                            cur = node.parent;
                        }
                        false
                    })
                    .min_by_key(|(_, e)| idle_victim_rank_with(e, now_ms, &evict_ctx))
            });
            let Some((idx, entry)) = victim else { break };
            let slot = entry.slot;
            let mut removed = if slots[&slot].entries == 1 {
                vec![self.cached.remove(idx).expect("selected leaf")]
            } else {
                take_with_descendants(&mut self.cached, |entry| entry.slot == slot)
            };
            for entry in &removed {
                if let Some(parent) = entry.parent_slot() {
                    slots.get_mut(&parent).expect("indexed parent").children -= 1;
                }
            }
            let after_remove = self.cached.epoch();
            self.prefix_hook.evicted();
            self.note_reply_releases(&removed, "idle");
            self.park_policy_victims(&mut removed);
            self.host_tier.prune_prefix_hits(&removed);
            self.clear_released_entries_caused(removed, "idle");
            if self.cached.epoch() != after_remove {
                slots.clear();
            }
            evicted += 1;
        }
        evicted
    }

    /// Persist `epoch.digests` back onto `self` (with per-lane state cleared)
    /// so the next epoch reuses resident prefix chains and digest indices.
    pub(in crate::serve) fn restore_dual_mode_digests(&mut self, epoch: &mut DualModeEpochState) {
        let mut digests = std::mem::take(&mut epoch.digests);
        digests.clear_lanes();
        self.dual_mode_digests = digests;
    }

    /// Allocate one physical KV page from this rank's `kv_pool` (evicting
    /// unpinned follower `peer_block_cache` pages first and then idle
    /// `SessionCache` prefixes on demand so warm caches never starve Narrow
    /// mode), or return a synthetic ID in CPU-only unit tests (`session = None`).
    /// Fails closed on a live CUDA session without `kv_pool` so synthetic IDs
    /// can never alias static-slice KV pages.
    pub(super) fn alloc_rank_mirror_page(
        &mut self,
        fallback_next: &mut u32,
    ) -> Result<(u32, Option<ember_core::PageLease>)> {
        if let Some(pool) = self.kv_pool.as_ref().cloned() {
            if pool.has_host_vmm_tier() {
                return self.alloc_rank_mirror_page_vram();
            }
            // Never probe with a doomed `lease`: reclaim warm peer/prefix
            // caches first so `PagePoolStats::refusals` only increments on
            // genuine exhaustion (`serve/kv_boot.rs:773`).
            if pool.free_pages() == 0 {
                let _ = self.peer_block_cache.evict_unpinned(1);
            }
            if pool.free_pages() == 0 {
                let _ = self.evict_idle_prefixes_until(1);
            }
            let lease = pool.lease(1).context("allocating mirror KV page")?;
            let pid = u32::try_from(lease.pages()[0]).context("KV page id overflows u32")?;
            Ok((pid, Some(lease)))
        } else {
            let pid =
                alloc_synthetic_mirror_page(self.rank, self.s.session.is_some(), fallback_next)?;
            Ok((pid, None))
        }
    }

    /// Allocate one mirror KV page destined for stream-ordered graph writes on
    /// `self.stream` (tail/decode pages, not full-page `p2p_stream` copies)
    /// and apply [`Self::clear_lease_pages`] before returning it.
    pub(in crate::serve) fn alloc_rank_mirror_page_for_write(
        &mut self,
        fallback_next: &mut u32,
    ) -> Result<(u32, Option<ember_core::PageLease>)> {
        let (pid, mut lease) = self.alloc_rank_mirror_page(fallback_next)?;
        if let Some(ref mut l) = lease {
            self.clear_lease_pages(l);
        }
        Ok((pid, lease))
    }

    /// Allocate one physical GDDR7 VRAM KV page for BAR1 P2P mirrors on a
    /// Two-Tier VMM pool, reclaiming unpinned `peer_block_cache` entries first
    /// and idle VRAM prefixes second so Host-NUMA VMM pages are never handed to
    /// `cuMemcpyPeerAsync`.
    pub(super) fn alloc_rank_mirror_page_vram(
        &mut self,
    ) -> Result<(u32, Option<ember_core::PageLease>)> {
        let pool = self.kv_pool.as_ref().expect("checked kv_pool").clone();
        // Never probe with a doomed `lease_in_tier`: reclaim warm VRAM caches
        // before leasing so `PagePoolStats::refusals` stays zero on warm
        // reclamation (`serve/kv_boot.rs:773`).
        let ts = pool.tier_stats();
        if ts.vram_free == 0 {
            let _ = self
                .peer_block_cache
                .evict_unpinned_vram(1, ts.vram_capacity as u64);
        }
        if pool.tier_stats().vram_free == 0 {
            let _ = self.reclaim_idle_vram_prefixes_until(1);
        }
        let lease = pool
            .lease_in_tier(ember_core::PageTier::Vram, 1)
            .context("allocating VRAM mirror KV page")?;
        let pid = u32::try_from(lease.pages()[0]).context("KV page id overflows u32")?;
        Ok((pid, Some(lease)))
    }

    /// Batch-allocate `count` physical KV pages destined for stream-ordered
    /// graph writes on `self.stream` (follower mirror / tail / decode pages),
    /// issuing one pool lease + one coalesced [`Self::clear_lease_pages`] call
    /// and splitting into 1-page [`ember_core::PageLease`]s in O(`count`) time
    /// so each page retains independent ownership for `peer_block_cache`
    /// harvesting.
    pub(in crate::serve) fn alloc_rank_mirror_pages_for_write(
        &mut self,
        count: usize,
        fallback_next: &mut u32,
    ) -> Result<Vec<(u32, Option<ember_core::PageLease>)>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count == 1 {
            return Ok(vec![self.alloc_rank_mirror_page_for_write(fallback_next)?]);
        }
        let Some(pool) = self.kv_pool.clone() else {
            return alloc_synthetic_mirror_pages(
                self.rank,
                self.s.session.is_some(),
                count,
                fallback_next,
            );
        };
        let is_vmm = pool.has_host_vmm_tier();
        let free_now = |p: &ember_core::PagePool| {
            if is_vmm {
                p.tier_stats().vram_free
            } else {
                p.free_pages()
            }
        };
        // Reclaim warm peer/prefix caches BEFORE calling `lease` so
        // `PagePoolStats::refusals` never spikes on reclaimable caches
        // (`serve/kv_boot.rs:773`).
        if free_now(&pool) < count {
            if is_vmm {
                let ts = pool.tier_stats();
                let missing = count.saturating_sub(ts.vram_free).max(1);
                let _ = self
                    .peer_block_cache
                    .evict_unpinned_vram(missing, ts.vram_capacity as u64);
            } else {
                let missing = count.saturating_sub(pool.free_pages()).max(1);
                let _ = self.peer_block_cache.evict_unpinned(missing);
            }
        }
        if free_now(&pool) < count {
            if is_vmm {
                let _ = self.reclaim_idle_vram_prefixes_until(count);
            } else {
                let _ = self.evict_idle_prefixes_until(count);
            }
        }
        let mut batch = if is_vmm {
            pool.lease_in_tier(ember_core::PageTier::Vram, count)
        } else {
            pool.lease(count)
        }
        .with_context(|| {
            if is_vmm {
                format!("allocating {count} VRAM mirror KV pages")
            } else {
                format!("allocating {count} mirror KV pages")
            }
        })?;
        for &p in batch.pages() {
            let _ = u32::try_from(p).context("KV page id overflows u32")?;
        }
        self.clear_lease_pages(&mut batch);
        let mut out: Vec<(u32, Option<ember_core::PageLease>)> = Vec::with_capacity(count);
        while batch.len() > 1 {
            let prefix = batch
                .split_prefix(batch.len() - 1)
                .context("splitting batch mirror KV page lease")?;
            let pid = u32::try_from(batch.pages()[0]).context("KV page id overflows u32")?;
            out.push((pid, Some(batch)));
            batch = prefix;
        }
        // `split_prefix(0)` calls `Vec::split_off(0)`, moving page 0 into a tight
        // 1-element `Vec` inside `batch` while dropping the empty `count`-capacity
        // `Vec` inside the discarded prefix lease.
        let _ = batch
            .split_prefix(0)
            .context("trimming first split mirror KV page lease")?;
        let pid = u32::try_from(batch.pages()[0]).context("KV page id overflows u32")?;
        out.push((pid, Some(batch)));
        out.reverse();
        Ok(out)
    }

    pub(super) fn build_transfer_row_batch_cache(
        &self,
        ring_lo: i64,
        ring_hi: i64,
        ring_span: usize,
        lives: &[Live],
        epoch: &DualModeEpochState,
        extra_pages: &[u32],
    ) -> TransferRowBatchCache {
        let mut alias_unsafe = SmallBitset::new(ring_span);
        if !self.snapshot_pages.is_empty() && ring_hi >= self.snapshot_row_lo {
            let idx_lo = usize::try_from(ring_lo.saturating_sub(self.snapshot_row_lo).max(0))
                .unwrap_or(usize::MAX)
                .min(self.snapshot_pages.len());
            let idx_hi = usize::try_from(
                ring_hi
                    .saturating_sub(self.snapshot_row_lo)
                    .saturating_add(1),
            )
            .unwrap_or(usize::MAX)
            .min(self.snapshot_pages.len());
            let mut alias_min = u32::MAX;
            let mut alias_max = 0u32;
            for r in &self.snapshot_pages[idx_lo..idx_hi] {
                if !r.is_empty() {
                    alias_min = alias_min.min(r.start);
                    alias_max = alias_max.max(r.end);
                }
            }
            if alias_min < alias_max {
                let page_span = (alias_max - alias_min) as usize;
                if page_span <= TRANSFER_ALIAS_PAGE_DENSE_LIMIT {
                    let mut pbits = vec![0u64; page_span.div_ceil(64)];
                    self.for_each_transfer_protected_page(
                        lives,
                        epoch,
                        extra_pages,
                        &mut pbits,
                        |bits, pid| {
                            if pid >= alias_min && pid < alias_max {
                                let rel = (pid - alias_min) as usize;
                                bits[rel >> 6] |= 1u64 << (rel & 63);
                            }
                        },
                        |bits, base, count| {
                            let lo = base.max(i64::from(alias_min)) as i128;
                            let hi = (i128::from(base) + count as i128).min(i128::from(alias_max));
                            if lo < hi {
                                bitset_set_range(
                                    bits,
                                    (lo as u32 - alias_min) as usize,
                                    (hi as u32 - alias_min) as usize,
                                );
                            }
                        },
                    );
                    for (off, alias) in self.snapshot_pages[idx_lo..idx_hi].iter().enumerate() {
                        if !alias.is_empty()
                            && bitset_any_set_in_range(
                                &pbits,
                                (alias.start - alias_min) as usize,
                                (alias.end - alias_min) as usize,
                            )
                        {
                            let row = self.snapshot_row_lo + (idx_lo + off) as i64;
                            alias_unsafe.set((row - ring_lo) as usize);
                        }
                    }
                } else {
                    let protected =
                        self.collect_transfer_protected_pages(lives, epoch, extra_pages);
                    for (off, alias) in self.snapshot_pages[idx_lo..idx_hi].iter().enumerate() {
                        if !alias.is_empty()
                            && protected.range(alias.start..alias.end).next().is_some()
                        {
                            let row = self.snapshot_row_lo + (idx_lo + off) as i64;
                            alias_unsafe.set((row - ring_lo) as usize);
                        }
                    }
                }
            }
        }
        let mut unavailable = alias_unsafe.clone();
        let mut pinned = SmallBitset::new(ring_span);
        let span_u64 = ring_span as u64;
        for entry in &self.cached {
            let rel = entry.slot.wrapping_sub(ring_lo) as u64;
            if rel < span_u64 {
                unavailable.set(rel as usize);
                if entry.in_use || entry.shared_readers > 0 || entry.row_reuse_inflight {
                    pinned.set(rel as usize);
                }
            }
        }
        for &slot in &self.reserved_snapshots {
            let rel = slot.wrapping_sub(ring_lo) as u64;
            if rel < span_u64 {
                unavailable.set(rel as usize);
            }
        }
        TransferRowBatchCache {
            ring_lo,
            ring_hi,
            ring_span,
            unavailable,
            alias_unsafe,
            pinned,
            next_free_word: 0,
            #[cfg(debug_assertions)]
            expected_reserved_len: self.reserved_snapshots.len(),
        }
    }

    /// O(1) steady-state residency test for a Narrow published-head slot,
    /// preserving the exact [`LivePhysicalSlotIndex`] predicate. The synced
    /// `ResidentChainIndex` answers the exact slot lookup directly; only an
    /// unsynced index or duplicate slots build/query the lazy scan index once
    /// per sync.
    pub(super) fn narrow_published_head_resident(
        &self,
        slot: i64,
        fallback: &mut Option<LivePhysicalSlotIndex>,
    ) -> bool {
        if self.overflow_virtual(slot) {
            return false;
        }
        match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, slot)
        {
            Some(Some(idx)) => self.cached.get(idx).is_some_and(|entry| {
                entry.slot == slot
                    && !entry.poisoned
                    && !entry.row_reuse_inflight
                    && entry.lease.is_some()
            }),
            Some(None) => false,
            None => fallback
                .get_or_insert_with(|| {
                    LivePhysicalSlotIndex::build(&self.cached, self.slot_lo, self.slot_hi, |s| {
                        self.overflow_virtual(s)
                    })
                })
                .contains(slot),
        }
    }
}

impl DualModeEpochState {
    pub(super) fn cached_idle_reclaimable_pages(&mut self, serving: &Serving) -> usize {
        let vram_limit = serving.vmm_vram_page_limit();
        let vmm_epoch = serving.vmm_page_swap_epoch();
        let pins = serving
            .continuations
            .snapshot_pinned_anchors(serving.cache_now_ms());
        // Only the untiered, unpinned count ignores digests, physical page IDs
        // and row reuse. For that count clock-only mutations need no rescan.
        let generation = if pins.is_none() && vram_limit.is_none() {
            serving.cached.reclaim_epoch()
        } else {
            serving.cached.epoch()
        };
        let ring_key = (serving.cached.ring_id(), generation, vmm_epoch, vram_limit);
        // The store publishes a new immutable Arc on every rebuild. Retaining
        // the old Arc prevents address reuse while testing snapshot identity.
        let same_pins = match (&self.reclaimable_pins, &pins) {
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            (None, None) => true,
            _ => false,
        };
        if !same_pins {
            self.reclaimable_valid = false;
            self.reclaimable_pins = pins;
        }
        if self.reclaimable_valid && self.reclaimable_ring_key == Some(ring_key) {
            return self.reclaimable_cached;
        }
        let len = serving.cached.len();
        if len == 0 {
            self.reclaimable_sig.clear();
            self.reclaimable_cached = 0;
            self.reclaimable_valid = true;
            self.reclaimable_ring_key = Some(ring_key);
            return 0;
        }
        let vmm_unchanged =
            self.reclaimable_ring_key
                .is_some_and(|(_, _, prev_epoch, prev_lim)| {
                    prev_epoch == vmm_epoch && prev_lim == vram_limit
                });
        // The compact signature omits chain digests, reader/reuse state and
        // physical page IDs. Only pure, unpinned rings can use that shortcut.
        let unchanged = self.reclaimable_valid
            && self.reclaimable_pins.is_none()
            && vram_limit.is_none()
            && vmm_unchanged
            && self.reclaimable_sig.len() == len
            && serving.cached.iter().zip(self.reclaimable_sig.iter()).all(
                |(entry, &(slot, in_use, parent, pages))| {
                    entry.slot == slot
                        && entry.in_use == in_use
                        && entry.parent_slot() == parent
                        && entry.lease.as_ref().map_or(0, ember_core::PageLease::len) == pages
                },
            );
        if unchanged {
            self.reclaimable_ring_key = Some(ring_key);
            return self.reclaimable_cached;
        }
        let pins = self.reclaimable_pins.as_deref();
        let pages = match vram_limit {
            Some(limit) => serving.idle_cached_vram_reclaimable_pages(
                limit,
                &EvictionContext::default().with_pinned_anchors(pins),
            ),
            None if pins.is_none() => {
                crate::serve::cache::idle_cached_reclaimable_pages_fast(&serving.cached)
            }
            None => crate::serve::cache::idle_cached_reclaimable_pages_with_pinned_anchors(
                &serving.cached,
                pins,
            ),
        };
        self.reclaimable_sig.clear();
        if pins.is_none() && vram_limit.is_none() {
            self.reclaimable_sig.reserve(len);
            for entry in &serving.cached {
                self.reclaimable_sig.push((
                    entry.slot,
                    entry.in_use,
                    entry.parent_slot(),
                    entry.lease.as_ref().map_or(0, ember_core::PageLease::len),
                ));
            }
        }
        self.reclaimable_cached = pages;
        self.reclaimable_valid = true;
        self.reclaimable_ring_key = Some(ring_key);
        pages
    }
}

#[inline]
fn cached_entry_owns_page_hint(entry: &CachedPrefix, pid: u32, pos_hint: Option<usize>) -> bool {
    if entry.pages.is_empty() {
        let page = i64::from(pid);
        page >= entry.page_base && page < entry.page_base.saturating_add(entry.stored_pages as i64)
    } else if let Some(pos) = pos_hint {
        if entry.pages.get(pos).copied() == Some(pid as i32) {
            return true;
        }
        entry.owns_page(i64::from(pid))
    } else {
        entry.owns_page(i64::from(pid))
    }
}

/// Dense bitset / sorted-slice probe over `phase1_source_hold.active_pages`
/// eliminating the O(|cached| × |active_pages| × |entry.pages|) nested scan in
/// [`Serving::arm_phase1_source_hold`] while preserving exact equivalence with
/// `entry.lease` + `CachedPrefix::owns_page` across all `i32`/`u32`/`i64` ranges.
pub(super) enum Phase1ActivePageProbe {
    InlineBitset {
        min: u32,
        max: u32,
        words: [u64; INLINE_BITSET_WORDS],
    },
    HeapBitset {
        min: u32,
        max: u32,
        words: Vec<u64>,
    },
    Sorted {
        min: u32,
        max: u32,
        sorted: Vec<u32>,
    },
}

impl Phase1ActivePageProbe {
    const INLINE_SPAN: u64 = (INLINE_BITSET_WORDS * 64) as u64;
    const HEAP_SPAN: u64 = TRANSFER_ALIAS_PAGE_DENSE_LIMIT as u64;

    pub(super) fn from_set(active: &std::collections::HashSet<u32>, min: u32, max: u32) -> Self {
        debug_assert!(!active.is_empty() && min <= max);
        let span = u64::from(max) - u64::from(min) + 1;
        if span <= Self::INLINE_SPAN {
            let mut words = [0u64; INLINE_BITSET_WORDS];
            for &pid in active {
                let off = (pid - min) as usize;
                words[off >> 6] |= 1u64 << (off & 63);
            }
            return Self::InlineBitset { min, max, words };
        }
        if span <= Self::HEAP_SPAN {
            let mut words = vec![0u64; (span as usize).div_ceil(64)];
            for &pid in active {
                let off = (pid - min) as usize;
                words[off >> 6] |= 1u64 << (off & 63);
            }
            return Self::HeapBitset { min, max, words };
        }
        let mut sorted: Vec<u32> = active.iter().copied().collect();
        sorted.sort_unstable();
        Self::Sorted { min, max, sorted }
    }

    #[inline]
    pub(super) fn contains(&self, pid: u32) -> bool {
        match self {
            Self::InlineBitset { min, max, words } => {
                if pid < *min || pid > *max {
                    return false;
                }
                let off = (pid - *min) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::HeapBitset { min, max, words } => {
                if pid < *min || pid > *max {
                    return false;
                }
                let off = (pid - *min) as usize;
                (words[off >> 6] & (1u64 << (off & 63))) != 0
            }
            Self::Sorted { min, max, sorted } => {
                pid >= *min && pid <= *max && sorted.binary_search(&pid).is_ok()
            }
        }
    }

    #[inline]
    pub(super) fn intersects_i64_range(&self, base: i64, count: usize) -> bool {
        let end = base.saturating_add(count as i64);
        if base >= end {
            return false;
        }
        let (min, max) = match *self {
            Self::InlineBitset { min, max, .. }
            | Self::HeapBitset { min, max, .. }
            | Self::Sorted { min, max, .. } => (min, max),
        };
        if end <= i64::from(min) || base > i64::from(max) {
            return false;
        }
        let lo = base.max(i64::from(min)) as u32;
        let hi_incl = (end - 1).min(i64::from(max)) as u32;
        match self {
            Self::InlineBitset { min, words, .. } => {
                let start_off = (lo - *min) as usize;
                let end_off = (hi_incl - *min) as usize + 1;
                bitset_any_set_in_range(words, start_off, end_off)
            }
            Self::HeapBitset { min, words, .. } => {
                let start_off = (lo - *min) as usize;
                let end_off = (hi_incl - *min) as usize + 1;
                bitset_any_set_in_range(words, start_off, end_off)
            }
            Self::Sorted { sorted, .. } => {
                let pos = sorted.partition_point(|&pid| pid < lo);
                sorted.get(pos).is_some_and(|&pid| pid <= hi_incl)
            }
        }
    }

    #[inline]
    pub(super) fn overlaps_entry(&self, entry: &CachedPrefix) -> bool {
        if entry.lease.as_ref().is_some_and(|l| {
            l.pages()
                .iter()
                .any(|&p| u32::try_from(p).is_ok_and(|pid| self.contains(pid)))
        }) {
            return true;
        }
        if entry.pages.is_empty() {
            self.intersects_i64_range(entry.page_base, entry.stored_pages)
        } else {
            // For every `pid: u32`, `entry.owns_page(i64::from(pid))` checks
            // `entry.pages.contains(&(pid as i32))`; `i32 <-> u32` bit-cast is
            // bijective, so `p == (pid as i32)` iff `(p as u32) == pid`.
            entry.pages.iter().any(|&p| self.contains(p as u32))
        }
    }
}

impl Serving {
    /// Arm owner-rank source-page protection for every physical KV page on
    /// `self.rank` referenced by `plan.phase1_page_copies`, pinning any
    /// existing `SessionCache` entry whose pages overlap the outgoing set and
    /// deferring any subsequent lane/cache lease releases until all peer ranks'
    /// `p2p_stream`s have synchronized.
    pub(super) fn arm_phase1_source_hold(&mut self, plan: &WideToNarrowPlan) {
        if self.phase1_source_hold.is_active() {
            self.release_phase1_source_hold();
        }
        let my_rank = self.rank;
        let mut active_pages = std::mem::take(&mut self.phase1_source_hold.active_pages);
        active_pages.clear();
        let mut min_pid = u32::MAX;
        let mut max_pid = 0u32;
        for copy in &plan.phase1_page_copies {
            if copy.src_rank == my_rank {
                let pid = copy.src_page_id;
                if active_pages.insert(pid) {
                    min_pid = min_pid.min(pid);
                    max_pid = max_pid.max(pid);
                }
            }
        }
        if active_pages.is_empty() {
            self.phase1_source_hold.active_pages = active_pages;
            return;
        }
        let probe = Phase1ActivePageProbe::from_set(&active_pages, min_pid, max_pid);
        let mut pinned_seqs = Vec::new();
        for idx in 0..self.cached.len() {
            if probe.overlaps_entry(&self.cached[idx]) {
                let seq = self.cached[idx].seq;
                self.cached
                    .mutate_metadata_at(idx, &mut self.resident_chain_index, |entry| {
                        entry.claim_reader();
                    });
                pinned_seqs.push(seq);
            }
        }
        self.phase1_source_hold.active_pages = active_pages;
        self.phase1_source_hold.pinned_seqs = pinned_seqs;
    }

    /// Release all owner-rank Phase-1 source-page pins and flush any deferred
    /// lane/cache leases through the standard `kv_hygiene` release paths.
    /// Safe to call idempotently on both normal post-barrier completion and
    /// error/unwind teardown.
    pub(super) fn release_phase1_source_hold(&mut self) {
        if self.abandoned_launch || !self.phase1_source_hold.is_active() {
            return;
        }
        // Clear `active_pages` FIRST so flushing `held_leases` and
        // `held_entries` below cannot re-intercept them.
        self.phase1_source_hold.active_pages.clear();
        let pinned_seqs = std::mem::take(&mut self.phase1_source_hold.pinned_seqs);
        if !pinned_seqs.is_empty() {
            let mut remaining = pinned_seqs.len();
            let seq_set = if pinned_seqs.len() <= 8 {
                None
            } else {
                let mut set = std::collections::HashSet::with_capacity_and_hasher(
                    pinned_seqs.len(),
                    FastIntBuildHasher::default(),
                );
                set.extend(pinned_seqs.iter().copied());
                Some(set)
            };
            for idx in 0..self.cached.len() {
                let seq = self.cached[idx].seq;
                let matched = match seq_set.as_ref() {
                    Some(set) => set.contains(&seq),
                    None => pinned_seqs.contains(&seq),
                };
                if matched {
                    self.cached
                        .mutate_metadata_at(idx, &mut self.resident_chain_index, |entry| {
                            release_readers_n(entry, 1);
                        });
                    remaining = remaining.saturating_sub(1);
                    if remaining == 0 {
                        break;
                    }
                }
            }
            // Retire any poisoned entries/subtrees whose last reader pin was
            // held by `phase1_source_hold` (e.g. invalidated mid-Phase-1 while
            // `entry.in_use == true`).
            // Even a no-op mutable deque borrow invalidates the ring index.
            if !self.resident_chain_index.proves_unpoisoned(&self.cached) {
                let mut retired = Vec::new();
                let count =
                    crate::serve::cache::retire_poisoned_releasing(&mut self.cached, &mut retired);
                if count != 0 {
                    self.prefix_hook.invalidated(count as u64);
                    self.clear_released_entries(retired);
                }
            }
        }
        let held_leases = std::mem::take(&mut self.phase1_source_hold.held_leases);
        for lease in held_leases {
            self.release_leased_pages(lease);
        }
        let held_entries = std::mem::take(&mut self.phase1_source_hold.held_entries);
        if !held_entries.is_empty() {
            self.flush_held_phase1_entries(held_entries);
        }
    }

    /// Harvest immutable completed whole VRAM KV blocks copied during a cleanly
    /// synchronized `AbortPhase1Mirror` into `self.peer_block_cache` so the
    /// next `Wide -> Narrow` attempt, Wide rebalance, or Wide P2P hydration
    /// reuses them at `0 B` P2P instead of re-transferring them.
    pub(super) fn harvest_phase1_aborted_blocks(
        &mut self,
        epoch: &DualModeEpochState,
        allocated: Vec<(
            ResolvedPageCopy,
            Option<BlockDigest>,
            Option<ember_core::PageLease>,
        )>,
    ) -> usize {
        if self.context_dead
            || self.abandoned_launch
            || epoch.dual_mode.peer_memory_table().is_none()
        {
            return 0;
        }
        let vram_limit = self.vmm_vram_page_limit();
        let mut alias_index: Option<SnapshotPageAliasIndex> = None;
        let mut harvested = 0usize;
        for (copy, digest, lease) in allocated {
            let (Some(digest), Some(lease)) = (digest, lease) else {
                continue;
            };
            let pid = copy.dst_page_id;
            if vram_limit.is_some_and(|limit| pid >= limit) {
                continue;
            }
            if lease.pages().len() != 1 || lease.pages()[0] != u64::from(pid) {
                continue;
            }
            if !self.snapshot_pages.is_empty()
                && alias_index
                    .get_or_insert_with(|| {
                        SnapshotPageAliasIndex::from_ranges(&self.snapshot_pages)
                    })
                    .contains(pid)
            {
                continue;
            }
            if self.peer_block_cache.lookup_page(digest).is_none() {
                harvested += 1;
            }
            self.peer_block_cache.insert(digest, pid, Some(lease));
        }
        harvested
    }

    /// World-synchronized abort of an in-flight Phase-1 mirror: syncs each
    /// rank's `p2p_stream`, crosses an abortable world barrier so every owner
    /// rank knows all peer reads have finished before releasing
    /// `phase1_source_hold`, releases follower pins, and (when `harvest` is
    /// true) harvests completed whole VRAM blocks into `self.peer_block_cache`.
    pub(super) fn abort_rank_phase1_world(
        &mut self,
        epoch: &DualModeEpochState,
        mut p1: RankPhase1Mirror,
        harvest: bool,
    ) -> Result<()> {
        let sync_res = if self.s.session.is_some() {
            if let Some(st) = epoch.p2p_stream {
                self.s.cuda.stream_sync(st)
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        if let Err(err) = sync_res {
            let pins: Vec<PinnedBlockSource> =
                p1.pinned_blocks.drain(..).map(|(_, src)| src).collect();
            self.release_pinned_blocks(&pins);
            self.release_phase1_source_hold();
            p1.allocated_phase1.clear();
            return Err(err);
        }
        let barrier_res = epoch.dual_mode.world_barrier(self.rank);
        let pins: Vec<PinnedBlockSource> = p1.pinned_blocks.drain(..).map(|(_, src)| src).collect();
        self.release_pinned_blocks(&pins);
        self.release_phase1_source_hold();
        if barrier_res.is_ok() && harvest {
            let _ = self.harvest_phase1_aborted_blocks(epoch, p1.allocated_phase1);
        } else {
            p1.allocated_phase1.clear();
        }
        barrier_res
    }

    /// Non-blocking local unwind abort of an in-flight Phase-1 mirror used on
    /// epoch error/teardown paths where sibling ranks may already have failed
    /// and cannot participate in a world barrier.
    pub(super) fn abort_rank_phase1_local(
        &mut self,
        epoch: &DualModeEpochState,
        mut p1: RankPhase1Mirror,
    ) -> Result<()> {
        let sync_res = if self.s.session.is_some() {
            if let Some(st) = epoch.p2p_stream {
                self.s.cuda.stream_sync(st)
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        let pins: Vec<PinnedBlockSource> = p1.pinned_blocks.drain(..).map(|(_, src)| src).collect();
        self.release_pinned_blocks(&pins);
        self.release_phase1_source_hold();
        p1.allocated_phase1.clear();
        sync_res
    }
}

#[inline]
fn release_readers_n(entry: &mut CachedPrefix, count: usize) {
    if count == 0 {
        return;
    }
    match u32::try_from(count) {
        Ok(c) if entry.shared_readers >= c => {
            entry.shared_readers -= c;
        }
        _ => {
            entry.shared_readers = 0;
            entry.in_use = false;
        }
    }
}

/// Allocate one synthetic mirror KV page ID for CPU-only unit tests
/// (`has_session == false`), failing closed on a live CUDA session so
/// synthetic IDs can never alias static-slice KV pages.
fn alloc_synthetic_mirror_page(
    rank: usize,
    has_session: bool,
    fallback_next: &mut u32,
) -> Result<u32> {
    if has_session {
        anyhow::bail!("rank {rank} cannot allocate live mirror KV page without a paged kv_pool");
    }
    let pid = *fallback_next;
    *fallback_next = fallback_next.saturating_add(1);
    Ok(pid)
}

/// Batch version of [`alloc_synthetic_mirror_page`].
fn alloc_synthetic_mirror_pages(
    rank: usize,
    has_session: bool,
    count: usize,
    fallback_next: &mut u32,
) -> Result<Vec<(u32, Option<ember_core::PageLease>)>> {
    if has_session {
        anyhow::bail!(
            "rank {rank} cannot allocate {count} live mirror KV pages without a paged kv_pool"
        );
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let pid = *fallback_next;
        *fallback_next = fallback_next.saturating_add(1);
        out.push((pid, None));
    }
    Ok(out)
}

#[cfg(test)]
mod zero_refusal_tests {
    use super::*;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};

    fn make_idle_cached(slot: i64, lease: ember_core::PageLease, seq: u64) -> CachedPrefix {
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let count = pages.len();
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![(3000 + slot) as u32; count * 128].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            }),
            slot,
            page_base: pages[0] as i64,
            pages,
            lease: Some(lease),
            stored_pages: count,
            page_count: count,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        }
    }

    #[test]
    fn mirror_page_allocators_reclaim_warm_caches_with_zero_pool_refusals() {
        // 1. Single-tier pool filled by warm peer_block_cache + idle SessionCache.
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        let pool = ember_core::PagePool::new(8);
        serving.kv_pool = Some(pool.clone());
        for k in 0..2u8 {
            let l = pool.lease(1).expect("peer lease");
            let pid = l.pages()[0] as u32;
            serving
                .peer_block_cache
                .insert([0x10 + k; 16], pid, Some(l));
        }
        serving
            .cached
            .push_back(make_idle_cached(10, pool.lease(6).expect("idle"), 1));
        assert_eq!(pool.free_pages(), 0);

        let mut next = 0u32;
        let (_p0, l0) = serving
            .alloc_rank_mirror_page(&mut next)
            .expect("single mirror page reclaims peer_block_cache");
        let batch = serving
            .alloc_rank_mirror_pages_for_write(4, &mut next)
            .expect("batch mirror alloc reclaims peer + idle SessionCache");
        assert_eq!(batch.len(), 4);
        assert_eq!(
            pool.stats().refusals,
            0,
            "warm single-tier mirror reclamation must never probe with doomed leases"
        );
        drop(l0);
        drop(batch);

        // 2. Two-Tier VMM pool: older Host-VMM entries + full VRAM filled with
        //    warm VRAM peer blocks + idle VRAM prefix. Reclaim strictly VRAM
        //    with zero refusals and zero Host-VMM eviction.
        let mut vmm = crate::serve::tests::replay_serving(false, &[], false);
        let vpool = ember_core::PagePool::with_tiers(
            8,
            8,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        vmm.kv_pool = Some(vpool.clone());
        let host_peer = vpool
            .lease_in_tier(ember_core::PageTier::HostVmm, 1)
            .expect("host peer");
        let hpid = host_peer.pages()[0] as u32;
        vmm.peer_block_cache
            .insert([0x20; 16], hpid, Some(host_peer));
        vmm.cached.push_back(make_idle_cached(
            20,
            vpool
                .lease_in_tier(ember_core::PageTier::HostVmm, 4)
                .expect("host prefix"),
            1,
        ));
        for k in 0..2u8 {
            let vl = vpool
                .lease_in_tier(ember_core::PageTier::Vram, 1)
                .expect("vram peer");
            let vpid = vl.pages()[0] as u32;
            vmm.peer_block_cache.insert([0x30 + k; 16], vpid, Some(vl));
        }
        vmm.cached.push_back(make_idle_cached(
            21,
            vpool
                .lease_in_tier(ember_core::PageTier::Vram, 6)
                .expect("vram prefix"),
            2,
        ));
        assert_eq!(vpool.tier_stats().vram_free, 0);
        let host_in_use_before = vpool.tier_stats().host_vmm_in_use;

        let (vp0, vl0) = vmm
            .alloc_rank_mirror_page(&mut next)
            .expect("vram single mirror page");
        assert!(vp0 < 8);
        let vbatch = vmm
            .alloc_rank_mirror_pages_for_write(4, &mut next)
            .expect("vram batch mirror pages");
        assert!(vbatch.iter().all(|&(p, _)| p < 8));
        assert_eq!(
            vpool.stats().refusals,
            0,
            "Two-Tier VMM mirror reclamation must never probe with doomed leases"
        );
        assert_eq!(
            vpool.tier_stats().host_vmm_in_use,
            host_in_use_before,
            "VRAM mirror reclamation must never evict older Host-VMM peer blocks or prefixes"
        );
        assert!(vmm.peer_block_cache.lookup_page([0x20; 16]).is_some());
        assert!(vmm.cached.iter().any(|e| e.slot == 20));
        drop(vl0);
        drop(vbatch);
    }

    #[test]
    fn non_pooled_live_session_mirror_fallback_fails_closed_and_locks_wide_only() {
        let mut next = 100u32;
        assert!(
            alloc_synthetic_mirror_page(0, true, &mut next).is_err(),
            "live GPU session without kv_pool must never mint synthetic mirror page IDs"
        );
        assert_eq!(next, 100);
        assert!(
            alloc_synthetic_mirror_pages(1, true, 4, &mut next).is_err(),
            "live GPU session without kv_pool must never mint synthetic batch mirror page IDs"
        );
        assert_eq!(next, 100);

        // CPU-only unit tests (`has_session = false`) retain synthetic IDs.
        assert_eq!(
            alloc_synthetic_mirror_page(0, false, &mut next).unwrap(),
            100
        );
        let batch = alloc_synthetic_mirror_pages(0, false, 3, &mut next).unwrap();
        assert_eq!(
            batch.iter().map(|&(p, _)| p).collect::<Vec<_>>(),
            vec![101, 102, 103]
        );
        assert_eq!(next, 104);

        // Locking DualModeWorldState to Wide-only holds across idle resets.
        let dm = crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        );
        assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Narrow);
        dm.lock_wide_only();
        assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);
        dm.reset_to_narrow_on_idle();
        assert_eq!(
            dm.active_mode(),
            crate::dual_mode::ExecutionMode::Wide,
            "wide-only lock must survive reset_to_narrow_on_idle on non-pooled live GPU boots"
        );
    }
}
