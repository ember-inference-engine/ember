//! Compact incremental table-level caches for [`super::WaveResident`].
//!
//! Covers:
//! - Up to 8 uniform (`0xFF` / `0x00`) `REQUEST_ROW` tables (`sampling_grammar_mask`,
//!   `copy_token_ids`, `copy_token_count`, `copy_expected_consumed`,
//!   `copy_generation`, `copy_grammar_mask`, `copy_grammar_mask_count`), turning
//!   `O(B)` per-lane emissions and BTree lookups into one 8-word [`SlotMask`]
//!   subset test per table.
//! - Canonical `request_state_rows` (`LiveStateRows`), stored inline as
//!   `(state_slot, live_cols, len)` with zero per-slot heap `Vec<u8>`
//!   allocations and an O(1) slot-indexed lookup table.

use std::collections::BTreeMap;

use ember_core::stage_contract::SlotMask;

use super::{
    CommittedCursor, EffectiveRef, InFlightEntry, LookupView, ResidentValue, WaveResident,
};

/// Maximum number of distinct uniform `REQUEST_ROW` tables tracked inline.
/// Covers all 7 DSV4.1 uniform control tables with one spare slot.
const UNIFORM_CACHE_SLOTS: usize = 8;

/// Strict fail-closed whitelist of pure host-written, GPU read-only staging
/// buffers eligible for device-resident elision and subrange diffing.
///
/// Specifically, `query_lengths` is intentionally **excluded**: on ABI-6
/// packed speculative graphs (`packed-speculative*`), the device kernel writes
/// admitted lengths directly into device `query_lengths`.
pub(crate) fn is_resident_eligible(buffer: &str) -> bool {
    matches!(
        buffer,
        "sampling_grammar_mask"
            | "request_state_rows"
            | "page_tables"
            | "draft_page_tables"
            | "row_slot_ids"
            | "row_generations"
            | "live_rows"
            | "sample_enabled"
            | "speculative_prefix_limits"
            | "copy_token_ids"
            | "copy_token_count"
            | "copy_expected_consumed"
            | "copy_generation"
            | "copy_grammar_mask"
            | "copy_grammar_mask_count"
            | "vision_token_indices"
            | "vision_feature_slot"
            | "vision_left"
            | "vision_right"
            | "lookahead_token_ids"
            | "lookahead_query_lengths"
    )
}

/// Decode a `request_state_rows` byte slice into its canonical
/// `(state_slot, live_cols, len)` representation when `state_slot >= 0` and
/// every trailing column past `live_cols` is zero.
///
/// For `state_slot >= 0`, every live column `c >= 1` satisfies
/// `state_slot + c >= 1 != 0`, so the mapping between `(state_slot, live_cols,
/// len)` and the wire byte slice is strictly bijective.
#[inline]
pub(super) fn decode_canonical_live_state_row(bytes: &[u8]) -> Option<(i64, u32, u32)> {
    let byte_len = bytes.len();
    if byte_len < 8 || !byte_len.is_multiple_of(8) || byte_len > u32::MAX as usize {
        return None;
    }
    let state_slot = i64::from_le_bytes(bytes[..8].try_into().ok()?);
    if state_slot < 0 {
        return None;
    }
    let mut chunks = bytes.chunks_exact(8);
    let _ = chunks.next();
    let mut live_cols = 1usize;
    let mut in_zero_tail = false;
    for chunk in chunks {
        let word = i64::from_le_bytes(chunk.try_into().ok()?);
        if !in_zero_tail {
            if state_slot
                .checked_add(live_cols as i64)
                .is_some_and(|expected| word == expected)
            {
                live_cols += 1;
                continue;
            }
            in_zero_tail = true;
        }
        if word != 0 {
            return None;
        }
    }
    Some((state_slot, live_cols as u32, byte_len as u32))
}

/// Materialize canonical `request_state_rows` bytes into `dst`.
#[inline]
pub(super) fn fill_live_state_row_bytes(dst: &mut [u8], state_slot: i64, live_cols: usize) {
    let live_bytes = live_cols.saturating_mul(8).min(dst.len());
    for (c, slot) in dst[..live_bytes].chunks_exact_mut(8).enumerate() {
        let v = state_slot + c as i64;
        slot.copy_from_slice(&v.to_le_bytes());
    }
    if live_bytes < dst.len() {
        dst[live_bytes..].fill(0);
    }
}

#[derive(Clone, Copy, Debug)]
struct UniformTableEntry {
    base_va: u64,
    row_bytes: usize,
    max_slots: u64,
    byte: u8,
    mask: SlotMask,
}

impl Default for UniformTableEntry {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl UniformTableEntry {
    const EMPTY: Self = Self {
        base_va: 0,
        row_bytes: 0,
        max_slots: 0,
        byte: 0,
        mask: SlotMask::EMPTY,
    };
}

/// Incrementally maintained cache of committed uniform-fill (`0xFF` / `0x00`)
/// `REQUEST_ROW` tables (up to [`SlotMask::CAPACITY`] = 512 slots each).
#[derive(Debug, Default)]
pub(super) struct UniformTableCache {
    entries: [UniformTableEntry; UNIFORM_CACHE_SLOTS],
    len: usize,
    next_evict: usize,
}

impl UniformTableCache {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.next_evict = 0;
    }

    /// Incrementally update every cached table that contains `va` when
    /// `committed[va]` changes to `uniform` (`Some((byte, len))` for
    /// `AllOnes`/`AllZeros`, or `None` for non-uniform / removed).
    #[inline]
    pub(super) fn update_committed(&mut self, va: u64, uniform: Option<(u8, usize)>) {
        for entry in &mut self.entries[..self.len] {
            if va < entry.base_va {
                continue;
            }
            let row_bytes_u64 = entry.row_bytes as u64;
            let rel = va - entry.base_va;
            if rel >= entry.max_slots * row_bytes_u64 || !rel.is_multiple_of(row_bytes_u64) {
                continue;
            }
            let slot = (rel / row_bytes_u64) as usize;
            if uniform.is_some_and(|(b, len)| b == entry.byte && len >= entry.row_bytes) {
                entry.mask.set(slot);
            } else {
                entry.mask.clear(slot);
            }
        }
    }

    /// Return `(committed_mask, max_slots)` for `(base_va, row_bytes, byte)`,
    /// populating the table cache from `committed` once on first query.
    #[inline]
    pub(super) fn get_or_build(
        &mut self,
        committed: &BTreeMap<u64, ResidentValue>,
        base_va: u64,
        row_bytes: usize,
        byte: u8,
    ) -> (SlotMask, u64) {
        for entry in &self.entries[..self.len] {
            if entry.base_va == base_va && entry.row_bytes == row_bytes && entry.byte == byte {
                return (entry.mask, entry.max_slots);
            }
        }
        let row_bytes_u64 = row_bytes as u64;
        let max_slots = ((u64::MAX - base_va) / row_bytes_u64).min(SlotMask::CAPACITY as u64);
        let end_va = base_va + max_slots * row_bytes_u64;
        let mut mask = SlotMask::EMPTY;
        for (&va, val) in committed.range(base_va..end_va) {
            let matches_byte = match (byte, val) {
                (0xFF, ResidentValue::AllOnes(len)) | (0x00, ResidentValue::AllZeros(len)) => {
                    *len >= row_bytes
                }
                _ => false,
            };
            if matches_byte {
                let rel = va - base_va;
                if rel.is_multiple_of(row_bytes_u64) {
                    mask.set((rel / row_bytes_u64) as usize);
                }
            }
        }
        let new_entry = UniformTableEntry {
            base_va,
            row_bytes,
            max_slots,
            byte,
            mask,
        };
        if self.len < UNIFORM_CACHE_SLOTS {
            self.entries[self.len] = new_entry;
            self.len += 1;
        } else {
            let idx = self.next_evict;
            self.entries[idx] = new_entry;
            self.next_evict = (idx + 1) % UNIFORM_CACHE_SLOTS;
        }
        (mask, max_slots)
    }
}

/// Lazily allocated slot-indexed cache for committed canonical
/// `request_state_rows` entries (up to 512 physical slots).
#[derive(Debug)]
pub(super) struct LiveStateTableCache {
    base_va: u64,
    row_bytes: usize,
    max_slots: u64,
    /// `(state_slot, live_cols)` per physical slot; `live_cols == 0` means
    /// absent or non-canonical.
    entries: Box<[(i64, u32)]>,
}

impl LiveStateTableCache {
    pub(super) fn build(
        committed: &BTreeMap<u64, ResidentValue>,
        base_va: u64,
        row_bytes: usize,
    ) -> Self {
        let row_bytes_u64 = row_bytes as u64;
        let max_slots = ((u64::MAX - base_va) / row_bytes_u64).min(SlotMask::CAPACITY as u64);
        let end_va = base_va + max_slots * row_bytes_u64;
        let mut entries = vec![(0i64, 0u32); SlotMask::CAPACITY].into_boxed_slice();
        for (&va, val) in committed.range(base_va..end_va) {
            if let ResidentValue::LiveStateRow {
                state_slot,
                live_cols,
                len,
            } = *val
            {
                if len as usize == row_bytes && live_cols > 0 {
                    let rel = va - base_va;
                    if rel.is_multiple_of(row_bytes_u64) {
                        entries[(rel / row_bytes_u64) as usize] = (state_slot, live_cols);
                    }
                }
            }
        }
        Self {
            base_va,
            row_bytes,
            max_slots,
            entries,
        }
    }

    #[inline]
    pub(super) fn matches_table(&self, base_va: u64, row_bytes: usize) -> bool {
        self.base_va == base_va && self.row_bytes == row_bytes
    }

    #[inline]
    pub(super) fn max_slots(&self) -> u64 {
        self.max_slots
    }

    #[inline]
    pub(super) fn update_committed(&mut self, va: u64, row: Option<(i64, u32, u32)>) {
        if va < self.base_va {
            return;
        }
        let row_bytes_u64 = self.row_bytes as u64;
        let rel = va - self.base_va;
        if rel >= self.max_slots * row_bytes_u64 || !rel.is_multiple_of(row_bytes_u64) {
            return;
        }
        let slot = (rel / row_bytes_u64) as usize;
        self.entries[slot] = match row {
            Some((state_slot, live_cols, len))
                if len as usize == self.row_bytes && live_cols > 0 =>
            {
                (state_slot, live_cols)
            }
            _ => (0, 0),
        };
    }

    #[inline]
    pub(super) fn matches_slot(&self, slot: usize, state_slot: i64, live_cols: usize) -> bool {
        slot < self.max_slots as usize
            && state_slot >= 0
            && live_cols > 0
            && live_cols <= u32::MAX as usize
            && self.entries[slot] == (state_slot, live_cols as u32)
    }
}

impl WaveResident {
    /// Overlay `in_flight` modifications onto a `committed` uniform-table
    /// `SlotMask` for `[base_va, base_va + q_slots * row_bytes)`.
    ///
    /// In steady state, `in_flight` does not touch uniform tables, so this
    /// finishes in one binary search over ~4-20 entries.
    fn overlay_in_flight_on_uniform_mask(
        &self,
        base_va: u64,
        row_bytes: usize,
        q_slots: u64,
        byte: u8,
        mask: &mut SlotMask,
    ) {
        let row_bytes_u64 = row_bytes as u64;
        let q_end = base_va + q_slots * row_bytes_u64;
        let hi = self.in_flight.partition_point(|&(k, _)| k < q_end);
        let lo = self.in_flight[..hi].partition_point(|&(k, _)| k < base_va);

        let mut running_vis_end = 0u64;
        for &(k, ref entry) in self.in_flight[..lo].iter().rev() {
            if let Some(vis_end) = self.in_flight_visible_end(k, entry) {
                running_vis_end = vis_end;
                break;
            }
        }
        if running_vis_end > base_va {
            let stop_slot = ((running_vis_end - base_va).div_ceil(row_bytes_u64)).min(q_slots);
            for s in 0..stop_slot as usize {
                mask.clear(s);
            }
        }

        for &(k, ref entry) in &self.in_flight[lo..hi] {
            let rel = k - base_va;
            let first_slot = (rel / row_bytes_u64) as usize;
            let aligned = rel.is_multiple_of(row_bytes_u64);
            if let Some(vis_end) = self.in_flight_visible_end(k, entry) {
                let end_slot = ((vis_end - base_va).div_ceil(row_bytes_u64)).min(q_slots) as usize;
                let matches_byte = matches!(
                    (byte, entry),
                    (0xFF, InFlightEntry::Full(ResidentValue::AllOnes(l)))
                        | (0x00, InFlightEntry::Full(ResidentValue::AllZeros(l)))
                        if *l >= row_bytes
                );
                let overlapped_by_prev = running_vis_end > k;
                let committed_interior_overlap = aligned
                    && matches_byte
                    && !overlapped_by_prev
                    && self
                        .committed
                        .range(k.saturating_add(1)..k.saturating_add(row_bytes_u64))
                        .any(|(&ck, _)| self.in_flight_get(ck).is_none());
                if aligned && matches_byte && !overlapped_by_prev && !committed_interior_overlap {
                    mask.set(first_slot);
                    for s in (first_slot + 1)..end_slot {
                        mask.clear(s);
                    }
                } else {
                    for s in first_slot..end_slot {
                        mask.clear(s);
                    }
                }
                running_vis_end = running_vis_end.max(vis_end);
            } else {
                mask.clear(first_slot);
            }
        }
    }

    /// Bitmask of physical slots `< slots.min(512)` whose `[base_va +
    /// slot*row_bytes, +row_bytes)` row is already confirmed resident with
    /// uniform `byte` (`0xFF` or `0x00`) and no overlapping foreign span.
    #[inline]
    pub(super) fn uniform_table_mask(
        &self,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
        byte: u8,
        include_in_flight: bool,
    ) -> SlotMask {
        if !self.enabled
            || row_bytes == 0
            || slots == 0
            || (byte != 0xFF && byte != 0x00)
            || (include_in_flight && self.next_in_flight.is_some())
        {
            return SlotMask::EMPTY;
        }
        let (mut mask, max_slots) = self.uniform_caches.borrow_mut().get_or_build(
            &self.committed,
            base_va,
            row_bytes,
            byte,
        );
        let q_slots = slots.min(max_slots);
        if q_slots == 0 {
            return SlotMask::EMPTY;
        }
        if include_in_flight && !self.in_flight.is_empty() {
            self.overlay_in_flight_on_uniform_mask(base_va, row_bytes, q_slots, byte, &mut mask);
        }
        mask.truncate(q_slots as usize)
    }

    /// Prepare `live_state_cache` for a `request_state_rows` table and return
    /// `Some((guard, dirty_opt))` where `guard` holds a single shared borrow of
    /// the cache for the duration of the table scan (avoiding per-lane `RefCell`
    /// borrows) and `dirty_opt` is `Some(mask)` only when `in_flight` overlaps
    /// `[base_va, base_va + q_slots * row_bytes)`.
    #[inline]
    pub(super) fn prepare_live_state_table(
        &self,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
        include_in_flight: bool,
    ) -> Option<(
        std::cell::Ref<'_, Option<LiveStateTableCache>>,
        Option<SlotMask>,
    )> {
        if !self.enabled
            || row_bytes < 8
            || !row_bytes.is_multiple_of(8)
            || slots == 0
            || (include_in_flight && self.next_in_flight.is_some())
        {
            return None;
        }
        let max_slots = {
            let mut cache_guard = self.live_state_cache.borrow_mut();
            let rebuild = cache_guard
                .as_ref()
                .is_none_or(|c| !c.matches_table(base_va, row_bytes));
            if rebuild {
                *cache_guard = Some(LiveStateTableCache::build(
                    &self.committed,
                    base_va,
                    row_bytes,
                ));
            }
            cache_guard.as_ref().expect("just built").max_slots()
        };
        let q_slots = slots.min(max_slots);
        if q_slots == 0 {
            return None;
        }
        let mut dirty: Option<SlotMask> = None;
        if include_in_flight && !self.in_flight.is_empty() {
            let row_bytes_u64 = row_bytes as u64;
            let q_end = base_va + q_slots * row_bytes_u64;
            let hi = self.in_flight.partition_point(|&(k, _)| k < q_end);
            let lo = self.in_flight[..hi].partition_point(|&(k, _)| k < base_va);
            for &(k, ref entry) in self.in_flight[..lo].iter().rev() {
                if let Some(vis_end) = self.in_flight_visible_end(k, entry) {
                    if vis_end > base_va {
                        let d = dirty.get_or_insert(SlotMask::EMPTY);
                        let stop_slot = ((vis_end - base_va).div_ceil(row_bytes_u64)).min(q_slots);
                        for s in 0..stop_slot as usize {
                            d.set(s);
                        }
                    }
                    break;
                }
            }
            for &(k, ref entry) in &self.in_flight[lo..hi] {
                let d = dirty.get_or_insert(SlotMask::EMPTY);
                let rel = k - base_va;
                let first_slot = (rel / row_bytes_u64) as usize;
                if let Some(vis_end) = self.in_flight_visible_end(k, entry) {
                    let end_slot =
                        ((vis_end - base_va).div_ceil(row_bytes_u64)).min(q_slots) as usize;
                    for s in first_slot..end_slot {
                        d.set(s);
                    }
                } else {
                    d.set(first_slot);
                }
            }
        }
        Some((self.live_state_cache.borrow(), dirty))
    }
}

/// Lockstep sorted-merge cursor over `WaveResident::committed` and
/// `WaveResident::in_flight` (a small ascending-VA sorted slice) for ascending,
/// non-wrapping, pairwise-disjoint `(va, len)` queries during pipelined window
/// pre-packs. Eliminates per-write hash probes and a duplicate `effective_spans`
/// BTreeMap, re-seeks in `O(log R)` after large table-level skipped runs, and
/// switches to a direct committed-only fast path once `in_flight` is exhausted.
pub(super) struct EffectiveSpanCursor<'a> {
    resident: &'a WaveResident,
    committed_iter: std::iter::Peekable<std::collections::btree_map::Range<'a, u64, ResidentValue>>,
    in_flight: &'a [(u64, InFlightEntry)],
    if_idx: usize,
    next_cached: Option<(u64, u64, EffectiveRef<'a>)>,
    prev_end: u64,
    pending_skips: usize,
}

impl<'a> EffectiveSpanCursor<'a> {
    pub(super) fn new(resident: &'a WaveResident) -> Self {
        Self {
            resident,
            committed_iter: resident.committed.range(..).peekable(),
            in_flight: resident.in_flight.as_slice(),
            if_idx: 0,
            next_cached: None,
            prev_end: 0,
            pending_skips: 0,
        }
    }

    #[inline]
    pub(super) fn note_skipped(&mut self, count: usize) {
        self.pending_skips = self.pending_skips.saturating_add(count);
    }

    #[inline]
    fn fill_next(&mut self) {
        if self.next_cached.is_some() {
            return;
        }
        loop {
            let ck = self.committed_iter.peek().map(|(&k, _)| k);
            let ik = self.in_flight.get(self.if_idx).map(|&(k, _)| k);
            match (ck, ik) {
                (None, None) => return,
                (Some(c), Some(i)) if i < c => {
                    let entry = &self.in_flight[self.if_idx].1;
                    self.if_idx += 1;
                    if let Some((end, view)) = WaveResident::resolve_in_flight(i, entry, None) {
                        self.next_cached = Some((i, end, view));
                        return;
                    }
                }
                (None, Some(i)) => {
                    let entry = &self.in_flight[self.if_idx].1;
                    self.if_idx += 1;
                    if let Some((end, view)) = WaveResident::resolve_in_flight(i, entry, None) {
                        self.next_cached = Some((i, end, view));
                        return;
                    }
                }
                (Some(c), Some(i)) if i == c => {
                    let (_, cv) = self.committed_iter.next().expect("peeked committed entry");
                    let entry = &self.in_flight[self.if_idx].1;
                    self.if_idx += 1;
                    if let Some((end, view)) = WaveResident::resolve_in_flight(i, entry, Some(cv)) {
                        self.next_cached = Some((i, end, view));
                        return;
                    }
                }
                (Some(_), _) => {
                    let (&c, cv) = self.committed_iter.next().expect("peeked committed entry");
                    self.next_cached = Some((
                        c,
                        c.saturating_add(cv.len() as u64),
                        EffectiveRef::Value(cv),
                    ));
                    return;
                }
            }
        }
    }

    #[inline]
    pub(super) fn lookup(&mut self, va: u64, len: usize) -> LookupView<'a> {
        let end = va.saturating_add(len as u64);
        if self.if_idx >= self.in_flight.len() && self.next_cached.is_none() {
            if self.pending_skips >= 32 {
                self.pending_skips = 0;
                if self.committed_iter.peek().is_some_and(|(&k, _)| k < va) {
                    self.committed_iter = self.resident.committed.range(va..).peekable();
                    self.prev_end = self
                        .resident
                        .rightmost_effective_before(va)
                        .map_or(0, |(_, e, _)| e);
                }
            }
            while let Some(&(&k, _)) = self.committed_iter.peek() {
                if k < va {
                    let (k, v) = self.committed_iter.next().expect("peeked entry exists");
                    self.prev_end = self.prev_end.max(k.saturating_add(v.len() as u64));
                } else {
                    break;
                }
            }
            let prev_overlap = self.prev_end > va;
            if let Some(&(&k, _)) = self.committed_iter.peek() {
                if k == va {
                    let (k, v) = self.committed_iter.next().expect("peeked entry exists");
                    let this_end = k.saturating_add(v.len() as u64);
                    let next_overlap = self.committed_iter.peek().is_some_and(|(&nk, _)| nk < end);
                    self.prev_end = self.prev_end.max(this_end);
                    return if prev_overlap || next_overlap {
                        LookupView::OtherOverlap
                    } else {
                        LookupView::Present(EffectiveRef::Value(v))
                    };
                }
                if k < end {
                    return LookupView::OtherOverlap;
                }
            }
            return if prev_overlap {
                LookupView::OtherOverlap
            } else {
                LookupView::Absent
            };
        }
        if self.pending_skips >= 32 {
            self.pending_skips = 0;
            self.fill_next();
            if self.next_cached.as_ref().is_some_and(|&(k, _, _)| k < va) {
                self.next_cached = None;
                self.committed_iter = self.resident.committed.range(va..).peekable();
                self.if_idx += self.in_flight[self.if_idx..].partition_point(|&(k, _)| k < va);
                self.prev_end = self
                    .resident
                    .rightmost_effective_before(va)
                    .map_or(0, |(_, e, _)| e);
            }
        }
        loop {
            self.fill_next();
            match self.next_cached {
                Some((k, e, _)) if k < va => {
                    self.next_cached = None;
                    self.prev_end = self.prev_end.max(e);
                }
                _ => break,
            }
        }
        let prev_overlap = self.prev_end > va;
        if let Some((k, _, _)) = self.next_cached {
            if k == va {
                let (_, e, view) = self.next_cached.take().expect("cached entry exists");
                self.fill_next();
                let next_overlap = self
                    .next_cached
                    .as_ref()
                    .is_some_and(|&(nk, _, _)| nk < end);
                self.prev_end = self.prev_end.max(e);
                return if prev_overlap || next_overlap {
                    LookupView::OtherOverlap
                } else {
                    LookupView::Present(view)
                };
            }
            if k < end {
                return LookupView::OtherOverlap;
            }
        }
        if prev_overlap {
            LookupView::OtherOverlap
        } else {
            LookupView::Absent
        }
    }
}

pub(super) enum ResidentCursor<'a> {
    Committed(CommittedCursor<'a>),
    Effective(EffectiveSpanCursor<'a>),
}

impl<'a> ResidentCursor<'a> {
    #[inline]
    pub(super) fn new(resident: &'a WaveResident, include_in_flight: bool) -> Self {
        if !include_in_flight || resident.in_flight.is_empty() {
            Self::Committed(CommittedCursor::new(&resident.committed))
        } else {
            Self::Effective(EffectiveSpanCursor::new(resident))
        }
    }

    #[inline]
    pub(super) fn note_skipped(&mut self, count: usize) {
        match self {
            Self::Committed(c) => c.note_skipped(count),
            Self::Effective(c) => c.note_skipped(count),
        }
    }

    #[inline]
    pub(super) fn lookup(&mut self, va: u64, len: usize) -> LookupView<'a> {
        match self {
            Self::Committed(c) => c.lookup(va, len),
            Self::Effective(c) => c.lookup(va, len),
        }
    }
}
