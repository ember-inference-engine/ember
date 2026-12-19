//! Bitset scratch buffers and structurally-synchronized overflow occupancy /
//! hot-ring summaries for [`super::SnapshotOverflow`].
//!
//! Separated from `snapshot_overflow.rs` to keep file sizes comfortably below
//! the repository line-count guard while isolating the epoch/coordinate sync
//! invariants in one focused module.

use crate::serve::cache::CachedRing;
use std::collections::BTreeSet;

/// Inline word capacity for the virtual overflow bitset: 256 × 64 = 16,384 bits
/// (2 KiB on the stack), covering C512 (`2,816` rows) and C1024 (`10,256` rows)
/// with zero heap allocations even on read-only `&self` paths.
pub(super) const INLINE_OVERFLOW_WORDS: usize = 256;

/// Inline word capacity for the package hot-ring bitset: 16 × 64 = 1,024 bits
/// (128 B on the stack), covering the DSV41 512-row ring with zero heap
/// allocations.
pub(super) const INLINE_HOT_WORDS: usize = 16;

/// Compact stack-backed row bitset with heap fallback for wider tiers.
/// Only the active prefix `words[..len]` (`rows.div_ceil(64)`) is scanned.
pub(super) enum RowBitset<const INLINE_WORDS: usize> {
    Inline {
        words: [u64; INLINE_WORDS],
        len: usize,
    },
    Heap(Vec<u64>),
}

pub(super) type OverflowBitset = RowBitset<INLINE_OVERFLOW_WORDS>;
pub(super) type HotBitset = RowBitset<INLINE_HOT_WORDS>;

#[inline(always)]
pub(super) fn bit_set(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
pub(super) fn bit_test_and_set(words: &mut [u64], idx: usize) -> bool {
    let word = &mut words[idx >> 6];
    let bit = 1u64 << (idx & 63);
    let was_set = (*word & bit) != 0;
    *word |= bit;
    was_set
}

#[inline(always)]
pub(super) fn bit_contains(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
pub(super) fn words_intersect(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b.iter()).any(|(&x, &y)| (x & y) != 0)
}

#[inline]
pub(super) fn count_first_words(words: &[u64], rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    let full = (rows >> 6).min(words.len());
    let mut total: usize = words[..full].iter().map(|w| w.count_ones() as usize).sum();
    let rem = rows & 63;
    if rem != 0 && full < words.len() {
        let mask = (1u64 << rem) - 1;
        total += (words[full] & mask).count_ones() as usize;
    }
    total
}

#[inline]
pub(super) fn count_first_including_reserved(
    words: &[u64],
    device_rows: usize,
    first: i64,
    reserved: &BTreeSet<i64>,
) -> usize {
    let mut total = count_first_words(words, device_rows);
    if !reserved.is_empty() && device_rows > 0 {
        let dev_end = first.saturating_add(device_rows as i64);
        for &slot in reserved.range(first..dev_end) {
            let rel = (slot - first) as usize;
            if !bit_contains(words, rel) {
                total += 1;
            }
        }
    }
    total
}

#[inline]
pub(super) fn first_clear_excluding_reserved(
    words: &[u64],
    start: usize,
    rows: usize,
    first: i64,
    reserved: &BTreeSet<i64>,
) -> Option<usize> {
    if start >= rows {
        return None;
    }
    let first_word = start >> 6;
    let bit_offset = start & 63;
    for (wi, &w) in words.iter().enumerate().skip(first_word) {
        let mut inv = !w;
        if wi == first_word {
            inv &= u64::MAX << bit_offset;
        }
        while inv != 0 {
            let idx = (wi << 6) + inv.trailing_zeros() as usize;
            if idx >= rows {
                return None;
            }
            if reserved.is_empty() || !reserved.contains(&(first + idx as i64)) {
                return Some(idx);
            }
            inv &= inv - 1;
        }
    }
    None
}

impl<const INLINE_WORDS: usize> RowBitset<INLINE_WORDS> {
    #[inline]
    pub(super) fn new(rows: usize) -> Self {
        let len = rows.div_ceil(64);
        if len <= INLINE_WORDS {
            Self::Inline {
                words: [0; INLINE_WORDS],
                len,
            }
        } else {
            Self::Heap(vec![0; len])
        }
    }

    #[inline]
    pub(super) fn words(&self) -> &[u64] {
        match self {
            Self::Inline { words, len } => &words[..*len],
            Self::Heap(words) => words,
        }
    }

    #[inline]
    pub(super) fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline { words, len } => &mut words[..*len],
            Self::Heap(words) => words,
        }
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn count(&self) -> i64 {
        self.words().iter().map(|w| i64::from(w.count_ones())).sum()
    }

    /// Count set bits in `0..rows` in O(rows / 64) time.
    #[cfg(test)]
    #[inline]
    pub(super) fn count_first(&self, rows: usize) -> usize {
        count_first_words(self.words(), rows)
    }

    #[inline]
    pub(super) fn first_clear(&self, rows: usize) -> Option<usize> {
        self.first_clear_from(0, rows)
    }

    #[inline]
    pub(super) fn first_clear_from(&self, start: usize, rows: usize) -> Option<usize> {
        if start >= rows {
            return None;
        }
        let first_word = start >> 6;
        let bit_offset = start & 63;
        for (wi, &w) in self.words().iter().enumerate().skip(first_word) {
            let mut inv = !w;
            if wi == first_word {
                inv &= u64::MAX << bit_offset;
            }
            if inv != 0 {
                let idx = (wi << 6) + inv.trailing_zeros() as usize;
                return (idx < rows).then_some(idx);
            }
        }
        None
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn intersects(&self, other: &Self) -> bool {
        self.words()
            .iter()
            .zip(other.words().iter())
            .any(|(&a, &b)| (a & b) != 0)
    }
}

/// Reusable bitset buffers for full-tier overflow scans, eliminating per-call
/// heap `Vec<u64>` allocations when `tier.rows` exceeds inline stack words.
#[derive(Default)]
pub(super) struct OverflowScratch {
    pub(super) parents: Vec<u64>,
    pub(super) exact_parents: Vec<u64>,
    pub(super) mergeable_exact: Vec<u64>,
    pub(super) unhit_mergeable_exact: Vec<u64>,
}

impl OverflowScratch {
    #[inline]
    pub(super) fn clear_and_resize(buf: &mut Vec<u64>, words: usize) {
        buf.clear();
        buf.resize(words, 0);
    }

    #[inline]
    pub(super) fn prepare_reply(&mut self, words: usize) {
        Self::clear_and_resize(&mut self.parents, words);
        Self::clear_and_resize(&mut self.exact_parents, words);
        Self::clear_and_resize(&mut self.unhit_mergeable_exact, words);
    }

    #[inline]
    pub(super) fn prepare_demote(&mut self, words: usize) {
        Self::clear_and_resize(&mut self.parents, words);
        Self::clear_and_resize(&mut self.exact_parents, words);
        Self::clear_and_resize(&mut self.mergeable_exact, words);
        Self::clear_and_resize(&mut self.unhit_mergeable_exact, words);
    }
}

/// Structurally-synchronized overflow occupancy and hot-ring summary over
/// `Serving::cached`.
///
/// Keyed by `(ring_id, structural_epoch, hot_lo, hot_hi, ovf_first, ovf_rows,
/// device_rows)`:
/// - `ovf_occupied` and `ovf_resident_*` depend only on `structural_epoch`
///   (metadata mutations, reader releases, and hit promotions do not change
///   virtual occupancy), so `free_overflow_row`, `overflow_gauge`, and
///   free-slot `overflow_reply_row_with_pending` stay O(words)/O(1) across
///   interleaved hits, releases, stores, and demotions.
/// - `hot_coords` stores ring-relative coordinates (`deque_index =
///   head_offset - coord`) in strictly ascending order (corresponding to
///   strictly descending deque indices `len - 1` down to `0`). Both
///   `on_push_front` (from `cache_glue.rs`) and bounded `reconcile_promotes`
///   (replaying `CachedRing`'s 16-entry promote ring) keep `hot_coords` exact
///   without scanning the `10,240+` overflow entries in `Serving::cached`.
/// - Any unhooked `DerefMut` mutation automatically bumps `structural_epoch`,
///   failing closed to a full reverse rebuild.
#[derive(Default)]
pub(super) struct OverflowSyncCache {
    pub(super) synced_ring_id: u64,
    pub(super) synced_structural_epoch: u64,
    pub(super) synced_promote_seq: u64,
    pub(super) synced_hot_lo: i64,
    pub(super) synced_hot_hi: i64,
    pub(super) synced_ovf_first: i64,
    pub(super) synced_ovf_rows: i64,
    pub(super) synced_device_rows: i64,
    pub(super) ovf_occupied: Vec<u64>,
    pub(super) ovf_resident_total: i64,
    pub(super) ovf_resident_replies: i64,
    pub(super) ovf_resident_host: i64,
    pub(super) hot_occupied: Vec<u64>,
    pub(super) has_duplicate_hot: bool,
    pub(super) has_duplicate_ovf: bool,
    pub(super) hot_parents: Vec<u64>,
    pub(super) hot_exact_parents: Vec<u64>,
    pub(super) head_offset: u64,
    pub(super) hot_coords: Vec<u64>,
    pub(super) known_heads: [i64; 8],
    pub(super) known_head_len: usize,
}

impl OverflowSyncCache {
    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.synced_ring_id = 0;
    }

    /// Whether virtual occupancy (`ovf_occupied`, `ovf_resident_*`) and
    /// hot-ring parent sets are synchronized with `cached`. Valid across
    /// metadata updates, reader releases, and arbitrary `promote_hit_to_front`
    /// reorderings (which never alter slot residency or parent links).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn is_occupancy_synced(
        &self,
        cached: &CachedRing,
        hot_lo: i64,
        hot_hi: i64,
        ovf_first: i64,
        ovf_rows: i64,
        device_rows: i64,
    ) -> bool {
        self.synced_ring_id != 0
            && self.synced_ring_id == cached.ring_id()
            && self.synced_structural_epoch == cached.structural_epoch()
            && self.synced_hot_lo == hot_lo
            && self.synced_hot_hi == hot_hi
            && self.synced_ovf_first == ovf_first
            && self.synced_ovf_rows == ovf_rows
            && self.synced_device_rows == device_rows
    }

    /// Reconcile any pending `CachedRing::promote_hit_to_front(index > 0)`
    /// reorderings into `hot_coords` in `O(delta * hot_ring)` time.
    ///
    /// Returns `true` when both occupancy and `hot_coords` are completely
    /// synchronized with `cached` and ready for O(hot_ring) demotion or O(1)
    /// `on_push_front`. Returns `false` if `structural_epoch` diverged or more
    /// than `RECENT_PROMOTE_LOG_CAP` mid-ring promotes occurred since last sync
    /// (caller falls back cleanly to a full rebuild).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reconcile_promotes(
        &mut self,
        cached: &CachedRing,
        hot_lo: i64,
        hot_hi: i64,
        ovf_first: i64,
        ovf_rows: i64,
        device_rows: i64,
    ) -> bool {
        if !self.is_occupancy_synced(cached, hot_lo, hot_hi, ovf_first, ovf_rows, device_rows) {
            return false;
        }
        let target_seq = cached.promote_seq();
        let delta = target_seq.wrapping_sub(self.synced_promote_seq);
        if delta == 0 {
            return true;
        }
        if delta > CachedRing::RECENT_PROMOTE_LOG_CAP as u64 {
            return false;
        }
        for step in 0..delta {
            let seq = self.synced_promote_seq.wrapping_add(step);
            let old_idx = cached.recent_promote_index(seq);
            let p_coord = self.head_offset.wrapping_sub(old_idx as u64);
            self.head_offset = self.head_offset.wrapping_add(1);
            let mut write = 0usize;
            let mut promoted_hot = false;
            for read in 0..self.hot_coords.len() {
                let c = self.hot_coords[read];
                if c < p_coord {
                    // Entries behind `old_idx` keep their deque index while
                    // `head_offset` increments by 1, so their coordinate + 1.
                    self.hot_coords[write] = c.wrapping_add(1);
                    write += 1;
                } else if c == p_coord {
                    promoted_hot = true;
                } else {
                    // Entries ahead of `old_idx` shift right by 1, which matches
                    // `head_offset + 1 - c` with zero coordinate change.
                    self.hot_coords[write] = c;
                    write += 1;
                }
            }
            self.hot_coords.truncate(write);
            if promoted_hot {
                self.hot_coords.push(self.head_offset);
            }
        }
        self.synced_promote_seq = target_seq;
        true
    }

    #[inline]
    pub(super) fn prepare_rebuild(&mut self, ovf_words: usize, hot_words: usize, ring_len: usize) {
        self.synced_ring_id = 0;
        OverflowScratch::clear_and_resize(&mut self.ovf_occupied, ovf_words);
        OverflowScratch::clear_and_resize(&mut self.hot_occupied, hot_words);
        OverflowScratch::clear_and_resize(&mut self.hot_parents, hot_words);
        OverflowScratch::clear_and_resize(&mut self.hot_exact_parents, hot_words);
        self.head_offset = ring_len as u64;
        self.hot_coords.clear();
        self.ovf_resident_total = 0;
        self.ovf_resident_replies = 0;
        self.ovf_resident_host = 0;
        self.has_duplicate_hot = false;
        self.has_duplicate_ovf = false;
        self.known_head_len = 0;
    }

    #[inline]
    pub(super) fn push_hot_rebuild(&mut self, deque_index: usize) {
        self.hot_coords
            .push(self.head_offset.wrapping_sub(deque_index as u64));
    }

    #[inline]
    pub(super) fn deque_index(&self, coord: u64) -> usize {
        self.head_offset.wrapping_sub(coord) as usize
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_rebuild(
        &mut self,
        cached: &CachedRing,
        hot_lo: i64,
        hot_hi: i64,
        ovf_first: i64,
        ovf_rows: i64,
        device_rows: i64,
    ) {
        self.synced_ring_id = cached.ring_id();
        self.synced_structural_epoch = cached.structural_epoch();
        self.synced_promote_seq = cached.promote_seq();
        self.synced_hot_lo = hot_lo;
        self.synced_hot_hi = hot_hi;
        self.synced_ovf_first = ovf_first;
        self.synced_ovf_rows = ovf_rows;
        self.synced_device_rows = device_rows;
    }

    /// Incrementally absorb a single non-evicting `cached.push_front(...)`
    /// checkpoint store in O(1) time so production `store -> demote ->
    /// reply_row` cycles stay synchronized without rescanning `Serving::cached`.
    ///
    /// Precondition: the caller reconciled any pending promotes right before
    /// the insert (`pre_epoch` captured at reconcile), verified no entries were
    /// removed (`released`, `victims`, `lineage_saved` all empty), and verified
    /// `cached.len() == pre_len + 1`. Fails closed via [`Self::invalidate`]
    /// unless `self.synced_structural_epoch == pre_epoch` and
    /// `cached.structural_epoch() == pre_epoch.wrapping_add(1)` (proving that
    /// only the single insert `DerefMut` occurred in the window).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_push_front(
        &mut self,
        cached: &CachedRing,
        hot_lo: i64,
        hot_hi: i64,
        ovf_first: i64,
        ovf_rows: i64,
        device_rows: i64,
        pre_epoch: u64,
        parent_was_reply: Option<(i64, Option<i64>)>,
    ) {
        if self.synced_ring_id == 0
            || self.synced_ring_id != cached.ring_id()
            || self.synced_structural_epoch != pre_epoch
            || cached.structural_epoch() != pre_epoch.wrapping_add(1)
            || self.synced_promote_seq != cached.promote_seq()
            || self.synced_hot_lo != hot_lo
            || self.synced_hot_hi != hot_hi
            || self.synced_ovf_first != ovf_first
            || self.synced_ovf_rows != ovf_rows
            || self.synced_device_rows != device_rows
        {
            self.invalidate();
            return;
        }
        let Some(hot_span) = hot_hi
            .checked_sub(hot_lo)
            .and_then(|d| d.checked_add(1))
            .and_then(|s| usize::try_from(s).ok())
        else {
            self.invalidate();
            return;
        };
        let hot_span_u64 = hot_span as u64;
        let ovf_rows_u64 = ovf_rows as u64;
        let device_rows_u64 = device_rows as u64;
        let Some(entry) = cached.front() else {
            self.invalidate();
            return;
        };

        // If attaching this child cleared `link.reply` on a previously-reply
        // parent (`cache.rs:3191`), reflect the reply->exact transition here.
        if let Some((parent_slot, grandparent_slot)) = parent_was_reply {
            let prel = parent_slot.wrapping_sub(ovf_first) as u64;
            if prel < ovf_rows_u64 {
                self.ovf_resident_replies = self.ovf_resident_replies.saturating_sub(1);
            }
            if let Some(gp) = grandparent_slot {
                let gph = gp.wrapping_sub(hot_lo) as u64;
                if gph < hot_span_u64 {
                    bit_set(&mut self.hot_exact_parents, gph as usize);
                }
            }
        }

        // Advance front coordinate by 1: all existing entries in `hot_coords`
        // shift deque index +1 automatically in O(1).
        self.head_offset = self.head_offset.wrapping_add(1);

        let (parent, is_reply) = match entry.link {
            Some(link) => (link.parent, link.reply),
            None => (None, false),
        };
        if parent.is_none() && entry.is_head() && self.known_head_len < self.known_heads.len() {
            self.known_heads[self.known_head_len] = entry.slot;
            self.known_head_len += 1;
        }
        if let Some(parent_slot) = parent {
            let ph = parent_slot.wrapping_sub(hot_lo) as u64;
            if ph < hot_span_u64 {
                let pi = ph as usize;
                bit_set(&mut self.hot_parents, pi);
                if !is_reply {
                    bit_set(&mut self.hot_exact_parents, pi);
                }
            }
        }
        let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
        if hrel < hot_span_u64 {
            let hi = hrel as usize;
            self.hot_coords.push(self.head_offset);
            if bit_test_and_set(&mut self.hot_occupied, hi) {
                self.has_duplicate_hot = true;
            }
        } else {
            let orel = entry.slot.wrapping_sub(ovf_first) as u64;
            if orel < ovf_rows_u64 {
                let oi = orel as usize;
                if bit_test_and_set(&mut self.ovf_occupied, oi) {
                    self.has_duplicate_ovf = true;
                } else {
                    self.ovf_resident_total += 1;
                    if orel >= device_rows_u64 {
                        self.ovf_resident_host += 1;
                    }
                }
                if is_reply {
                    self.ovf_resident_replies += 1;
                }
            }
        }
        self.synced_structural_epoch = cached.structural_epoch();
        self.synced_promote_seq = cached.promote_seq();
    }

    /// Incrementally apply a non-evicting hot-ring -> virtual-overflow demotion
    /// (`hot_idx`: `old_hot_row -> new_ovf_slot`) so subsequent demotions,
    /// `free_overflow_row`, `overflow_gauge`, and free-slot
    /// `overflow_reply_row_with_pending` remain synchronized without rescanning
    /// `Serving::cached`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_demote_hot_to_overflow(
        &mut self,
        cached: &CachedRing,
        hot_idx: usize,
        old_hot_row: i64,
        new_ovf_slot: i64,
        hot_lo: i64,
        ovf_first: i64,
        device_rows_u64: u64,
        ovf_rows_u64: u64,
    ) {
        if self.synced_ring_id == 0
            || self.synced_ring_id != cached.ring_id()
            || self.synced_promote_seq != cached.promote_seq()
            || self.has_duplicate_hot
        {
            self.invalidate();
            return;
        }
        let orel = new_ovf_slot.wrapping_sub(ovf_first) as u64;
        if orel >= ovf_rows_u64 {
            self.invalidate();
            return;
        }
        if !bit_test_and_set(&mut self.ovf_occupied, orel as usize) {
            self.ovf_resident_total += 1;
            if orel >= device_rows_u64 {
                self.ovf_resident_host += 1;
            }
        } else {
            self.has_duplicate_ovf = true;
        }
        let target_coord = self.head_offset.wrapping_sub(hot_idx as u64);
        if let Ok(pos) = self.hot_coords.binary_search(&target_coord) {
            self.hot_coords.remove(pos);
        } else {
            self.invalidate();
            return;
        }
        // Clear the demoted hot slot's own occupancy and parent bits (all of
        // its children were rekeyed from `old_hot_row` to `new_ovf_slot`).
        // The demoted entry's own parent's `hot_parents`/`hot_exact_parents`
        // bits intentionally stay set: those bitsets track hot slots that have
        // *any* resident child in `cached` (hot or overflow), and demoting a
        // child moves only its own `slot` while preserving `link.parent` and
        // `link.reply` — matching the full-ring reverse rebuild bit-for-bit.
        let hrel = old_hot_row.wrapping_sub(hot_lo) as u64;
        if (hrel as usize) < self.hot_parents.len().saturating_mul(64) {
            let hi = hrel as usize;
            let mask = !(1u64 << (hi & 63));
            self.hot_parents[hi >> 6] &= mask;
            self.hot_exact_parents[hi >> 6] &= mask;
            if hi < self.hot_occupied.len().saturating_mul(64) {
                self.hot_occupied[hi >> 6] &= mask;
            }
        }
        for head in &mut self.known_heads[..self.known_head_len] {
            if *head == old_hot_row {
                *head = new_ovf_slot;
            }
        }
        self.synced_structural_epoch = cached.structural_epoch();
        self.synced_promote_seq = cached.promote_seq();
    }
}
