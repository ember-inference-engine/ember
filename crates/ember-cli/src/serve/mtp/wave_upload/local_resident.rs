//! Stream-ordered device-resident diffing and continuity for rank-local state
//! transfers (`init*`, `restore*`, `snapshot*`, and decode-end reply snapshots).
//!
//! Previously, every rank-local `init*`/`restore*`/`snapshot*` uploaded the
//! full padded `8,192 B` `page_tables[slot]` row and `request_state_rows[slot]`
//! row and then called `WaveResident::invalidate_spans(&copies)`, erasing both
//! from [`WaveResident`] right before `prefill` and again right before decode
//! round 1.
//!
//! [`LocalStateBurstShadow`] layers cleanly onto [`WaveResident`]:
//! - Stores padded `page_tables[slot]` rows compactly in [`WaveResident`] as
//!   [`ResidentValue::PaddedOnes`] (`prefix` of active pages + `total_len`),
//!   shrinking C256 host resident state from `2.08 MB` to `~16 KiB` (L1-resident)
//!   and avoiding `8 KiB` `0xFF`-tail scans and allocations on every burst.
//! - Zero-copy diffs `(pages, entries)` against `WaveResident::committed` (and
//!   earlier ops in the same burst), skipping identical rows (`0 B` H2D) or
//!   emitting only the minimal differing byte subrange `[lo..hi)` (e.g. only
//!   active pages on slot reuse while keeping the `0xFF` padding tail resident).
//! - Elides identical `request_state_rows` rows in O(1) and seeds newly written
//!   rows into `WaveResident::committed` strictly AFTER `cuStreamSynchronize`
//!   succeeds, keeping `prefill`, `snapshot*`, and decode round 1 warm.
//! - Fails closed (`enabled = false`, full unfiltered upload) whenever
//!   `WaveResident` is disabled (`--deterministic`), any `in_flight` /
//!   `next_in_flight` / unconfirmed `pending_local` state exists, or an
//!   overlapping foreign write occurs.

use ember_core::stage_contract::LocalWritePayload;

use super::direct::{append_le_i32s, eq_le_i32s};
use super::resident_cache::decode_canonical_live_state_row;
use super::simd_diff::{
    first_diff_bytes, first_not_byte, is_all_byte, last_diff_bytes, last_not_byte,
};
use super::{
    btree_collect_overlapping, btree_has_other_overlap, EffectiveRef, LookupView, ResidentValue,
    WaveResident,
};
use crate::session::{fill_page_table_row_bytes, fill_page_table_row_subrange};

/// Minimal device upload plan for one padded `page_tables[slot]` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageTableDiff {
    /// Device memory already holds all `entries * 4` bytes identically.
    Skip,
    /// Only byte subrange `[lo..hi)` (`0 <= lo < hi <= entries * 4`) differs.
    Subrange { lo: usize, hi: usize },
    /// Upload all `entries * 4` bytes.
    Full,
}

/// Borrowed slice descriptor for staging either a full padded `page_tables[slot]`
/// row or a minimal differing subrange `[byte_lo..byte_hi)` into a pinned arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageTableUploadSlice<'a> {
    pub(crate) va: u64,
    pub(crate) pages: &'a [i32],
    pub(crate) entries: usize,
    pub(crate) byte_lo: usize,
    pub(crate) byte_hi: usize,
}

impl<'a> PageTableUploadSlice<'a> {
    #[inline]
    pub(crate) fn full(va: u64, pages: &'a [i32], entries: usize) -> Self {
        Self {
            va,
            pages,
            entries,
            byte_lo: 0,
            byte_hi: entries.saturating_mul(4),
        }
    }

    #[inline]
    pub(crate) fn from_diff(
        va: u64,
        pages: &'a [i32],
        entries: usize,
        diff: PageTableDiff,
    ) -> Option<Self> {
        match diff {
            PageTableDiff::Skip => None,
            PageTableDiff::Subrange { lo, hi } => (lo < hi).then_some(Self {
                va,
                pages,
                entries,
                byte_lo: lo,
                byte_hi: hi,
            }),
            PageTableDiff::Full => {
                let total = entries.saturating_mul(4);
                (total > 0).then_some(Self {
                    va,
                    pages,
                    entries,
                    byte_lo: 0,
                    byte_hi: total,
                })
            }
        }
    }

    #[inline]
    pub(crate) fn device_va(&self) -> u64 {
        self.va.saturating_add(self.byte_lo as u64)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.byte_hi.saturating_sub(self.byte_lo)
    }

    #[inline]
    pub(crate) fn fill_into(&self, dst: &mut [u8]) {
        let total = self.entries.saturating_mul(4);
        if self.byte_lo == 0 && self.byte_hi == total {
            fill_page_table_row_bytes(self.pages, self.entries, dst);
        } else {
            fill_page_table_row_subrange(self.pages, self.entries, self.byte_lo, dst);
        }
    }
}

#[derive(Debug)]
enum LocalOverlayEntry {
    /// Full padded `page_tables[slot]` row (`pages` + `-1`/`0xFF` to `entries * 4`).
    PageTable { pages: Vec<i32>, entries: usize },
    /// Canonical or raw `request_state_rows[slot]` value.
    LiveState(ResidentValue),
    /// Raw bytes for an explicit `LocalStageWrite`/`FrameWrite` on `page_tables`.
    RawBytes(ResidentValue),
    /// Non-tracked or invalidated write covering `len` bytes.
    Cleared(usize),
}

impl LocalOverlayEntry {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::PageTable { entries, .. } => entries.saturating_mul(4),
            Self::LiveState(v) | Self::RawBytes(v) => v.len(),
            Self::Cleared(len) => *len,
        }
    }
}

/// Stream-ordered provisional shadow for `page_tables` and `request_state_rows`
/// across one single-lane local launch or one multi-lane `LocalStateBurstArena`
/// burst on a FIFO CUDA stream.
///
/// Overlays are maintained in a flat ascending-VA, pairwise-disjoint `Vec` so
/// steady-state ascending-slot bursts check and append in O(1) with zero
/// per-entry tree node allocations.
#[derive(Debug)]
pub(crate) struct LocalStateBurstShadow {
    enabled: bool,
    base_invalidation_epoch: u64,
    overlays: Vec<(u64, LocalOverlayEntry)>,
}

impl LocalStateBurstShadow {
    #[inline]
    pub(crate) fn disabled() -> Self {
        Self {
            enabled: false,
            base_invalidation_epoch: 0,
            overlays: Vec::new(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Evict every in-burst overlay overlapping `[va, va + len)` and record a
    /// `Cleared` span covering the union so no later op in this burst can read
    /// a stale `WaveResident::committed` entry under the overwritten region.
    pub(crate) fn invalidate_range(&mut self, va: u64, len: usize) {
        if !self.enabled || len == 0 {
            return;
        }
        let Some(end) = va.checked_add(len as u64) else {
            self.enabled = false;
            self.overlays.clear();
            return;
        };
        let (union_lo, union_hi) = evict_overlapping_overlays(&mut self.overlays, va, end);
        let Some(union_len) = union_hi
            .checked_sub(union_lo)
            .and_then(|d| usize::try_from(d).ok())
        else {
            self.enabled = false;
            self.overlays.clear();
            return;
        };
        if union_len > 0 {
            insert_disjoint_overlay(
                &mut self.overlays,
                union_lo,
                LocalOverlayEntry::Cleared(union_len),
            );
        }
    }

    /// Lightweight invalidation for non-eligible buffers (`submission_sequence`,
    /// `frame_index`, `live_rows`, etc.): only mutates `self.overlays` when
    /// `[va, va + len)` actually overlaps an existing overlay or a committed
    /// resident span, avoiding per-lane `Cleared` insertions on disjoint buffers.
    #[inline]
    fn invalidate_non_eligible_range(&mut self, resident: &WaveResident, va: u64, len: usize) {
        if !self.enabled || len == 0 {
            return;
        }
        let Some(end) = va.checked_add(len as u64) else {
            self.enabled = false;
            self.overlays.clear();
            return;
        };
        let overlaps_overlay = overlay_has_any_overlap(&self.overlays, va, end);
        let overlaps_committed = !resident.committed.is_empty()
            && (resident.committed.contains_key(&va)
                || btree_has_other_overlap(
                    &resident.committed,
                    |k, v| k.saturating_add(v.len() as u64),
                    va,
                    end,
                ));
        if overlaps_overlay || overlaps_committed {
            self.invalidate_range(va, len);
        }
    }

    /// Diff one padded `page_tables[slot]` row `(pages, entries)` at `va`
    /// against this burst's prior overlays and `resident.committed`.
    ///
    /// Returns [`PageTableDiff::Skip`] when device memory already holds all
    /// `entries * 4` bytes identically, [`PageTableDiff::Subrange`] when only a
    /// strict subrange differs, or [`PageTableDiff::Full`] otherwise. Whenever
    /// non-`Skip`, records the post-write row in `self.overlays` so subsequent
    /// ops in the same burst see it and post-sync commit seeds `WaveResident`.
    pub(crate) fn diff_page_table_row(
        &mut self,
        resident: &WaveResident,
        va: u64,
        pages: &[i32],
        entries: usize,
    ) -> PageTableDiff {
        let total = entries.saturating_mul(4);
        if total == 0 {
            return PageTableDiff::Skip;
        }
        if !self.enabled {
            return PageTableDiff::Full;
        }
        let Some(end) = va.checked_add(total as u64) else {
            self.enabled = false;
            self.overlays.clear();
            return PageTableDiff::Full;
        };

        let diff = match lookup_overlay_disjoint(&self.overlays, va, end) {
            OverlayLookup::ForeignOverlap => PageTableDiff::Full,
            OverlayLookup::Exact(LocalOverlayEntry::Cleared(_)) => PageTableDiff::Full,
            OverlayLookup::Exact(LocalOverlayEntry::PageTable {
                pages: prev_pages,
                entries: prev_entries,
            }) => diff_page_table_against_pages(prev_pages, *prev_entries, pages, entries),
            OverlayLookup::Exact(
                LocalOverlayEntry::LiveState(val) | LocalOverlayEntry::RawBytes(val),
            ) => diff_page_table_against_resident(val, pages, entries),
            OverlayLookup::Absent => match resident.lookup_disjoint_view(va, total, false) {
                LookupView::Present(EffectiveRef::Value(val)) => {
                    diff_page_table_against_resident(val, pages, entries)
                }
                LookupView::Absent | LookupView::OtherOverlap => PageTableDiff::Full,
                LookupView::Present(_) => PageTableDiff::Full,
            },
        };

        if diff != PageTableDiff::Skip {
            let mut take = pages.len().min(entries);
            while take > 0 && pages[take - 1] == -1 {
                take -= 1;
            }
            let (union_lo, union_hi) = evict_overlapping_overlays(&mut self.overlays, va, end);
            insert_disjoint_overlay(
                &mut self.overlays,
                va,
                LocalOverlayEntry::PageTable {
                    pages: pages[..take].to_vec(),
                    entries,
                },
            );
            self.record_evicted_holes(union_lo, union_hi, va, end);
        }
        diff
    }

    /// Evaluate one [`LocalStageWrite`] at resolved `va`.
    ///
    /// Returns `true` when the caller MUST upload this write, or `false` when
    /// device memory at `[va, va + len)` already holds the identical
    /// `request_state_rows` or `page_tables` bytes on this FIFO stream.
    pub(crate) fn filter_local_write(
        &mut self,
        resident: &WaveResident,
        buffer: &str,
        va: u64,
        payload: &LocalWritePayload,
    ) -> bool {
        let len = payload.len();
        if !self.enabled || len == 0 {
            return true;
        }
        let is_live_state = buffer == "request_state_rows";
        let is_page_table = buffer == "page_tables";
        if !is_live_state && !is_page_table {
            self.invalidate_non_eligible_range(resident, va, len);
            return true;
        }
        let mut stack_buf = [0u8; 256];
        let mut heap_buf: Vec<u8> = Vec::new();
        let bytes: &[u8] = match payload {
            LocalWritePayload::Bytes(data) => data.as_slice(),
            LocalWritePayload::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                &bytes[..n]
            }
            LocalWritePayload::Uniform { byte, len } => {
                if *len <= stack_buf.len() {
                    stack_buf[..*len].fill(*byte);
                    &stack_buf[..*len]
                } else {
                    heap_buf.resize(*len, *byte);
                    heap_buf.as_slice()
                }
            }
            LocalWritePayload::PrefixUniform {
                head,
                head_len,
                pad_byte,
                total_len,
            } => {
                let n = usize::from(*head_len).min(head.len()).min(*total_len);
                if *total_len <= stack_buf.len() {
                    stack_buf[..n].copy_from_slice(&head[..n]);
                    stack_buf[n..*total_len].fill(*pad_byte);
                    &stack_buf[..*total_len]
                } else {
                    heap_buf.reserve(*total_len);
                    heap_buf.extend_from_slice(&head[..n]);
                    heap_buf.resize(*total_len, *pad_byte);
                    heap_buf.as_slice()
                }
            }
        };
        self.filter_bytes_write(resident, va, bytes, is_live_state)
    }

    /// Evaluate one [`FrameWrite`] at resolved `va` (`data == None` means
    /// zero-filled `len` bytes).
    pub(crate) fn filter_frame_write(
        &mut self,
        resident: &WaveResident,
        buffer: &str,
        va: u64,
        data: Option<&[u8]>,
        len: usize,
    ) -> bool {
        if !self.enabled || len == 0 {
            return true;
        }
        let is_live_state = buffer == "request_state_rows";
        let is_page_table = buffer == "page_tables";
        if !is_live_state && !is_page_table {
            self.invalidate_non_eligible_range(resident, va, len);
            return true;
        }
        let mut stack_buf = [0u8; 256];
        let mut heap_buf: Vec<u8> = Vec::new();
        let bytes: &[u8] = match data {
            Some(slice) => slice,
            None => {
                if len <= stack_buf.len() {
                    stack_buf[..len].fill(0);
                    &stack_buf[..len]
                } else {
                    heap_buf.resize(len, 0);
                    heap_buf.as_slice()
                }
            }
        };
        self.filter_bytes_write(resident, va, bytes, is_live_state)
    }

    fn filter_bytes_write(
        &mut self,
        resident: &WaveResident,
        va: u64,
        bytes: &[u8],
        is_live_state: bool,
    ) -> bool {
        let len = bytes.len();
        let Some(end) = va.checked_add(len as u64) else {
            self.enabled = false;
            self.overlays.clear();
            return true;
        };
        let identical = match lookup_overlay_disjoint(&self.overlays, va, end) {
            OverlayLookup::ForeignOverlap | OverlayLookup::Exact(LocalOverlayEntry::Cleared(_)) => {
                false
            }
            OverlayLookup::Exact(
                LocalOverlayEntry::LiveState(val) | LocalOverlayEntry::RawBytes(val),
            ) => resident_value_matches_prefix(val, bytes, is_live_state),
            OverlayLookup::Exact(LocalOverlayEntry::PageTable { pages, entries }) => {
                let pt_len = entries.saturating_mul(4);
                len <= pt_len && bytes_match_page_table(bytes, pages, *entries)
            }
            OverlayLookup::Absent => match resident.lookup_disjoint_view(va, len, false) {
                LookupView::Present(EffectiveRef::Value(val)) => {
                    resident_value_matches_prefix(val, bytes, is_live_state)
                }
                _ => false,
            },
        };
        if identical {
            return false;
        }
        let (union_lo, union_hi) = evict_overlapping_overlays(&mut self.overlays, va, end);
        let entry = if is_live_state {
            LocalOverlayEntry::LiveState(ResidentValue::from_live_state_slice(bytes))
        } else {
            LocalOverlayEntry::RawBytes(ResidentValue::Bytes(bytes.to_vec()))
        };
        insert_disjoint_overlay(&mut self.overlays, va, entry);
        self.record_evicted_holes(union_lo, union_hi, va, end);
        true
    }

    /// Record conservative `Cleared` overlays for any parts of a wider evicted
    /// overlay that lie outside the new write `[va, end)`. Without these holes,
    /// a later write touching one could fall back to stale `resident.committed`
    /// bytes and elide or diff against the pre-burst value.
    fn record_evicted_holes(&mut self, union_lo: u64, union_hi: u64, va: u64, end: u64) {
        for (lo, hi) in [(union_lo, va), (end, union_hi)] {
            if lo >= hi {
                continue;
            }
            let Ok(len) = usize::try_from(hi - lo) else {
                self.enabled = false;
                self.overlays.clear();
                return;
            };
            insert_disjoint_overlay(&mut self.overlays, lo, LocalOverlayEntry::Cleared(len));
        }
    }
}

#[inline]
fn resident_value_matches_prefix(val: &ResidentValue, bytes: &[u8], is_live_state: bool) -> bool {
    if is_live_state {
        if let ResidentValue::LiveStateRow {
            state_slot,
            live_cols,
            len,
        } = *val
        {
            if bytes.len() == len as usize {
                return decode_canonical_live_state_row(bytes)
                    == Some((state_slot, live_cols, len));
            }
        }
    }
    val.diff_subrange(bytes).is_none()
}

enum OverlayLookup<'a> {
    Absent,
    ForeignOverlap,
    Exact(&'a LocalOverlayEntry),
}

#[inline]
fn overlay_has_any_overlap(overlays: &[(u64, LocalOverlayEntry)], va: u64, end: u64) -> bool {
    let Some((last_k, last_v)) = overlays.last() else {
        return false;
    };
    if last_k.saturating_add(last_v.len() as u64) <= va {
        return false;
    }
    let pos = overlays.partition_point(|&(k, _)| k < end);
    if pos == 0 {
        return false;
    }
    let (k, ref v) = overlays[pos - 1];
    k.saturating_add(v.len() as u64) > va
}

#[inline]
fn lookup_overlay_disjoint(
    overlays: &[(u64, LocalOverlayEntry)],
    va: u64,
    end: u64,
) -> OverlayLookup<'_> {
    let Some((last_k, last_v)) = overlays.last() else {
        return OverlayLookup::Absent;
    };
    if last_k.saturating_add(last_v.len() as u64) <= va {
        return OverlayLookup::Absent;
    }
    let pos = overlays.partition_point(|&(k, _)| k < end);
    if pos == 0 {
        return OverlayLookup::Absent;
    }
    let (k, ref v) = overlays[pos - 1];
    if k == va {
        if pos >= 2 {
            let (pk, ref pv) = overlays[pos - 2];
            if pk.saturating_add(pv.len() as u64) > va {
                return OverlayLookup::ForeignOverlap;
            }
        }
        OverlayLookup::Exact(v)
    } else if k.saturating_add(v.len() as u64) > va {
        OverlayLookup::ForeignOverlap
    } else {
        OverlayLookup::Absent
    }
}

/// Remove every overlay overlapping `[va, end)` and return the union span
/// `(min_start, max_end)` covering `[va, end)` and all evicted entries.
fn evict_overlapping_overlays(
    overlays: &mut Vec<(u64, LocalOverlayEntry)>,
    va: u64,
    end: u64,
) -> (u64, u64) {
    let Some((last_k, last_v)) = overlays.last() else {
        return (va, end);
    };
    if last_k.saturating_add(last_v.len() as u64) <= va {
        return (va, end);
    }
    let mut hi = overlays.partition_point(|&(k, _)| k < end);
    if hi == 0 {
        return (va, end);
    }
    let mut lo = overlays.partition_point(|&(k, _)| k < va);
    if lo > 0 {
        let (pk, ref pv) = overlays[lo - 1];
        if pk.saturating_add(pv.len() as u64) > va {
            lo -= 1;
        }
    }
    if lo >= hi {
        return (va, end);
    }
    let mut union_lo = va;
    let mut union_hi = end;
    for &(k, ref v) in &overlays[lo..hi] {
        union_lo = union_lo.min(k);
        union_hi = union_hi.max(k.saturating_add(v.len() as u64));
    }
    if hi > lo {
        overlays.drain(lo..hi);
    } else {
        let _ = &mut hi;
    }
    (union_lo, union_hi)
}

#[inline]
fn insert_disjoint_overlay(
    overlays: &mut Vec<(u64, LocalOverlayEntry)>,
    va: u64,
    entry: LocalOverlayEntry,
) {
    if overlays.last().is_none_or(|&(k, _)| va > k) {
        overlays.push((va, entry));
        return;
    }
    let pos = overlays.partition_point(|&(k, _)| k < va);
    overlays.insert(pos, (va, entry));
}

fn bytes_match_page_table(bytes: &[u8], pages: &[i32], entries: usize) -> bool {
    let take = pages.len().min(entries);
    let active_bytes = take * 4;
    let common_active = bytes.len().min(active_bytes);
    let full_words = common_active / 4;
    if !eq_le_i32s(&bytes[..full_words * 4], &pages[..full_words]) {
        return false;
    }
    if !common_active.is_multiple_of(4) {
        let w = pages[full_words].to_le_bytes();
        if bytes[full_words * 4..common_active] != w[..(common_active % 4)] {
            return false;
        }
    }
    if bytes.len() > active_bytes && first_not_byte(&bytes[active_bytes..], 0xFF).is_some() {
        return false;
    }
    true
}

fn diff_page_table_against_resident(
    val: &ResidentValue,
    pages: &[i32],
    entries: usize,
) -> PageTableDiff {
    let total = entries.saturating_mul(4);
    if total == 0 {
        return PageTableDiff::Skip;
    }
    match val {
        ResidentValue::PaddedOnes { prefix, total_len } => {
            diff_page_table_against_padded_ones(prefix, *total_len, pages, entries)
        }
        ResidentValue::Bytes(prev) => diff_page_table_against_bytes(prev, pages, entries),
        ResidentValue::AllOnes(prev_len) => {
            diff_page_table_against_all_ones(*prev_len, pages, entries)
        }
        ResidentValue::AllZeros(_) | ResidentValue::LiveStateRow { .. } => PageTableDiff::Full,
    }
}

/// Fast O(`prefix.len().max(pages.len() * 4)`) diff of `(pages, entries)`
/// against a compact [`ResidentValue::PaddedOnes`] row (`prefix` followed by
/// virtual `0xFF` out to `prev_total`), never scanning the `0xFF` padding tail.
fn diff_page_table_against_padded_ones(
    prefix: &[u8],
    prev_total: usize,
    pages: &[i32],
    entries: usize,
) -> PageTableDiff {
    let total = entries.saturating_mul(4);
    if total == 0 {
        return PageTableDiff::Skip;
    }
    if !prefix.len().is_multiple_of(4) {
        return PageTableDiff::Full;
    }
    let prefix_cap = prefix.len().min(total);
    let prev_words = prefix_cap / 4;
    let take = pages.len().min(entries);

    // Ultra-fast L1 hit path: same active length, exact LE i32 match, and
    // `prev_total >= total` (zero scan of the 8 KiB 0xFF tail!).
    if take == prev_words
        && prev_total >= total
        && eq_le_i32s(&prefix[..prefix_cap], &pages[..take])
    {
        return PageTableDiff::Skip;
    }

    let common_words = prev_words.min(take);
    let mut lo: Option<usize> = None;
    let mut hi: Option<usize> = None;

    if !eq_le_i32s(&prefix[..common_words * 4], &pages[..common_words]) {
        for w in 0..common_words {
            let p_slice = &prefix[w * 4..w * 4 + 4];
            let e_bytes = pages[w].to_le_bytes();
            if p_slice != e_bytes {
                let base = w * 4;
                for i in 0..4 {
                    if p_slice[i] != e_bytes[i] {
                        lo = Some(base + i);
                        break;
                    }
                }
                break;
            }
        }
        for w in (0..common_words).rev() {
            let p_slice = &prefix[w * 4..w * 4 + 4];
            let e_bytes = pages[w].to_le_bytes();
            if p_slice != e_bytes {
                let base = w * 4;
                for i in (0..4).rev() {
                    if p_slice[i] != e_bytes[i] {
                        hi = Some(base + i + 1);
                        break;
                    }
                }
                break;
            }
        }
    }

    if take > prev_words {
        // New pages extend beyond `prefix_cap`: compare against virtual `0xFF`
        // (up to `prev_total`) and unconditionally cover anything past `prev_total`.
        let limit_words = (prev_total / 4).min(take);
        for (idx, &page) in pages[prev_words..limit_words].iter().enumerate() {
            if page != -1 {
                let w = prev_words + idx;
                let b = page.to_le_bytes();
                let base = w * 4;
                if let Some(first) = b.iter().position(|&x| x != 0xFF) {
                    let off = base + first;
                    lo = Some(lo.map_or(off, |cur| cur.min(off)));
                }
                if let Some(last) = b.iter().rposition(|&x| x != 0xFF) {
                    let end = base + last + 1;
                    hi = Some(hi.map_or(end, |cur| cur.max(end)));
                }
            }
        }
    } else if prev_words > take {
        // Previous active prefix was longer than `take`: only bytes in
        // `prefix[take*4..prefix_cap]` that are != 0xFF need overwriting!
        let active_bytes = take * 4;
        let tail_slice = &prefix[active_bytes..prefix_cap];
        if let Some(first) = first_not_byte(tail_slice, 0xFF) {
            let t_lo = active_bytes + first;
            let t_hi = active_bytes + last_not_byte(tail_slice, 0xFF) + 1;
            lo = Some(lo.map_or(t_lo, |cur| cur.min(t_lo)));
            hi = Some(hi.map_or(t_hi, |cur| cur.max(t_hi)));
        }
    }

    if prev_total < total {
        lo = Some(lo.map_or(prev_total, |cur| cur.min(prev_total)));
        hi = Some(total);
    }

    match (lo, hi) {
        (None, _) => PageTableDiff::Skip,
        (Some(0), Some(b)) if b == total => PageTableDiff::Full,
        (Some(a), Some(b)) if a < b => PageTableDiff::Subrange { lo: a, hi: b },
        _ => PageTableDiff::Skip,
    }
}

fn diff_page_table_against_all_ones(
    prev_len: usize,
    pages: &[i32],
    entries: usize,
) -> PageTableDiff {
    let total = entries.saturating_mul(4);
    let take = pages.len().min(entries);
    let mut lo: Option<usize> = None;
    let mut hi: Option<usize> = None;
    for (w, &page) in pages[..take].iter().enumerate() {
        if page != -1 {
            let b = page.to_le_bytes();
            let base = w * 4;
            if let Some(first) = b.iter().position(|&x| x != 0xFF) {
                let off = base + first;
                lo = Some(lo.map_or(off, |cur| cur.min(off)));
            }
            if let Some(last) = b.iter().rposition(|&x| x != 0xFF) {
                let end = base + last + 1;
                hi = Some(hi.map_or(end, |cur| cur.max(end)));
            }
        }
    }
    if prev_len < total {
        lo = Some(lo.map_or(prev_len, |cur| cur.min(prev_len)));
        hi = Some(total);
    }
    match (lo, hi) {
        (None, _) => PageTableDiff::Skip,
        (Some(0), Some(b)) if b == total => PageTableDiff::Full,
        (Some(a), Some(b)) if a < b => PageTableDiff::Subrange { lo: a, hi: b },
        _ => PageTableDiff::Skip,
    }
}

fn diff_page_table_against_pages(
    prev_pages: &[i32],
    prev_entries: usize,
    pages: &[i32],
    entries: usize,
) -> PageTableDiff {
    let total = entries.saturating_mul(4);
    if total == 0 {
        return PageTableDiff::Skip;
    }
    let prev_total = prev_entries.saturating_mul(4);
    let prev_take = prev_pages.len().min(prev_entries);
    let take = pages.len().min(entries);
    let scan_words = prev_take.max(take).min(prev_entries.min(entries));
    let mut lo: Option<usize> = None;
    let mut hi: Option<usize> = None;
    for w in 0..scan_words {
        let a = prev_pages.get(w).copied().unwrap_or(-1);
        let b = pages.get(w).copied().unwrap_or(-1);
        if a != b {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            let base = w * 4;
            for i in 0..4 {
                if ab[i] != bb[i] {
                    lo = Some(lo.map_or(base + i, |cur| cur.min(base + i)));
                    hi = Some(hi.map_or(base + i + 1, |cur| cur.max(base + i + 1)));
                }
            }
        }
    }
    if prev_total < total {
        lo = Some(lo.map_or(prev_total, |cur| cur.min(prev_total)));
        hi = Some(total);
    }
    match (lo, hi) {
        (None, _) => PageTableDiff::Skip,
        (Some(0), Some(b)) if b == total => PageTableDiff::Full,
        (Some(a), Some(b)) if a < b => PageTableDiff::Subrange { lo: a, hi: b },
        _ => PageTableDiff::Skip,
    }
}

fn diff_page_table_against_bytes(prev: &[u8], pages: &[i32], entries: usize) -> PageTableDiff {
    let total = entries.saturating_mul(4);
    if total == 0 {
        return PageTableDiff::Skip;
    }
    if !prev.len().is_multiple_of(4) {
        return PageTableDiff::Full;
    }
    let take = pages.len().min(entries);
    let active_bytes = take * 4;
    let prev_words = prev.len() / 4;
    let common_words = prev_words.min(take);

    let active_diff: Option<(usize, usize)> =
        if eq_le_i32s(&prev[..common_words * 4], &pages[..common_words]) {
            None
        } else {
            let mut first = None;
            let mut last = None;
            for w in 0..common_words {
                let p_slice = &prev[w * 4..w * 4 + 4];
                let e_bytes = pages[w].to_le_bytes();
                if p_slice != e_bytes {
                    let base = w * 4;
                    for i in 0..4 {
                        if p_slice[i] != e_bytes[i] {
                            first = Some(base + i);
                            break;
                        }
                    }
                    break;
                }
            }
            for w in (0..common_words).rev() {
                let p_slice = &prev[w * 4..w * 4 + 4];
                let e_bytes = pages[w].to_le_bytes();
                if p_slice != e_bytes {
                    let base = w * 4;
                    for i in (0..4).rev() {
                        if p_slice[i] != e_bytes[i] {
                            last = Some(base + i + 1);
                            break;
                        }
                    }
                    break;
                }
            }
            match (first, last) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            }
        };

    if prev.len() < active_bytes {
        let lo = active_diff.map_or(prev.len(), |(a, _)| a);
        return if lo == 0 {
            PageTableDiff::Full
        } else {
            PageTableDiff::Subrange { lo, hi: total }
        };
    }

    let tail_end = prev.len().min(total);
    let tail_slice = &prev[active_bytes..tail_end];
    let tail_lo = first_not_byte(tail_slice, 0xFF).map(|o| active_bytes + o);
    let tail_hi = if prev.len() < total {
        Some(total)
    } else {
        tail_lo.map(|_| active_bytes + last_not_byte(tail_slice, 0xFF) + 1)
    };

    let mut lo = active_diff.map(|(a, _)| a);
    let mut hi = active_diff.map(|(_, b)| b);
    if let Some(t_lo) = tail_lo {
        lo = Some(lo.map_or(t_lo, |cur| cur.min(t_lo)));
    }
    if let Some(t_hi) = tail_hi {
        hi = Some(hi.map_or(t_hi, |cur| cur.max(t_hi)));
    }
    if prev.len() < total {
        lo = Some(lo.map_or(prev.len(), |cur| cur.min(prev.len())));
        hi = Some(total);
    }

    match (lo, hi) {
        (None, _) => PageTableDiff::Skip,
        (Some(0), Some(b)) if b == total => PageTableDiff::Full,
        (Some(a), Some(b)) if a < b => PageTableDiff::Subrange { lo: a, hi: b },
        _ => PageTableDiff::Skip,
    }
}

/// Exact `[lo, hi)` diff of `new` against `prefix` followed by virtual `0xFF`
/// bytes out to `total_len` (`prefix.len() <= total_len`), touching only
/// `O(new.len())` bytes.
pub(super) fn diff_padded_ones(
    prefix: &[u8],
    total_len: usize,
    new: &[u8],
) -> Option<(usize, usize)> {
    if new.is_empty() {
        return None;
    }
    let p_common = prefix.len().min(new.len()).min(total_len);
    let pad_end = total_len.min(new.len());

    let first = first_diff_bytes(&prefix[..p_common], &new[..p_common]).or_else(|| {
        if pad_end > p_common {
            first_not_byte(&new[p_common..pad_end], 0xFF).map(|off| p_common + off)
        } else {
            None
        }
    });

    let Some(first) = first else {
        return (new.len() > total_len).then_some((total_len, new.len()));
    };
    if new.len() > total_len {
        return Some((first, new.len()));
    }
    let tail_start = first.max(p_common);
    if tail_start < pad_end && first_not_byte(&new[tail_start..pad_end], 0xFF).is_some() {
        return Some((
            first,
            tail_start + last_not_byte(&new[tail_start..pad_end], 0xFF) + 1,
        ));
    }
    Some((
        first,
        first + last_diff_bytes(&prefix[first..p_common], &new[first..p_common]) + 1,
    ))
}

/// Exact `[lo, hi)` diff of `new` against `base` followed immediately by `tail`,
/// without allocating a concatenated buffer.
pub(super) fn diff_subrange_appended(
    base: &[u8],
    tail: &[u8],
    new: &[u8],
) -> Option<(usize, usize)> {
    if new.is_empty() {
        return None;
    }
    let prev_len = base.len() + tail.len();
    let b_common = base.len().min(new.len());
    let t_common = prev_len.min(new.len()).saturating_sub(base.len());

    let (base_new, tail_new) = new.split_at(b_common);
    let first = first_diff_bytes(&base[..b_common], base_new).or_else(|| {
        first_diff_bytes(&tail[..t_common], &tail_new[..t_common]).map(|off| base.len() + off)
    });

    let Some(first) = first else {
        return (new.len() > prev_len).then_some((prev_len, new.len()));
    };
    if new.len() > prev_len {
        return Some((first, new.len()));
    }
    let t_start = first.max(base.len());
    let t_end = base.len() + t_common;
    if t_start < t_end
        && first_diff_bytes(&tail[t_start - base.len()..t_common], &new[t_start..t_end]).is_some()
    {
        return Some((
            first,
            t_start
                + last_diff_bytes(&tail[t_start - base.len()..t_common], &new[t_start..t_end])
                + 1,
        ));
    }
    Some((
        first,
        first + last_diff_bytes(&base[first..b_common], &new[first..b_common]) + 1,
    ))
}

/// Exact `[lo, hi)` diff of `new` against `base` with `[patch_off..patch_off + patch.len())`
/// overlaid by `patch`, without allocating a materialized patched copy.
pub(super) fn diff_subrange_patched(
    base: &[u8],
    patch_off: usize,
    patch: &[u8],
    new: &[u8],
) -> Option<(usize, usize)> {
    if new.is_empty() {
        return None;
    }
    let common = base.len().min(new.len());
    let p0 = patch_off.min(common);
    let p1 = patch_off.saturating_add(patch.len()).min(common);

    let first = first_diff_bytes(&base[..p0], &new[..p0])
        .or_else(|| first_diff_bytes(&patch[..p1 - p0], &new[p0..p1]).map(|off| p0 + off))
        .or_else(|| first_diff_bytes(&base[p1..common], &new[p1..common]).map(|off| p1 + off));

    let Some(first) = first else {
        return (new.len() > base.len()).then_some((base.len(), new.len()));
    };
    if new.len() > base.len() {
        return Some((first, new.len()));
    }
    let c_start = first.max(p1);
    if c_start < common && first_diff_bytes(&base[c_start..common], &new[c_start..common]).is_some()
    {
        return Some((
            first,
            c_start + last_diff_bytes(&base[c_start..common], &new[c_start..common]) + 1,
        ));
    }
    let b_start = first.max(p0);
    if b_start < p1 && first_diff_bytes(&patch[b_start - p0..p1 - p0], &new[b_start..p1]).is_some()
    {
        return Some((
            first,
            b_start + last_diff_bytes(&patch[b_start - p0..p1 - p0], &new[b_start..p1]) + 1,
        ));
    }
    Some((
        first,
        first + last_diff_bytes(&base[first..p0], &new[first..p0]) + 1,
    ))
}

/// Exact `[lo, hi)` diff of `new` against `PaddedOnes(prefix, total_len)` with
/// `[patch_off..patch_off + patch.len())` overlaid by `patch`, touching only
/// `O(new.len())` bytes.
pub(super) fn diff_subrange_patched_padded_ones(
    prefix: &[u8],
    total_len: usize,
    patch_off: usize,
    patch: &[u8],
    new: &[u8],
) -> Option<(usize, usize)> {
    if new.is_empty() {
        return None;
    }
    let common = total_len.min(new.len());
    let p0 = patch_off.min(common);
    let p1 = patch_off.saturating_add(patch.len()).min(common);
    let pref_len = prefix.len().min(total_len);

    let first_diff_unpatched = |lo: usize, hi: usize| -> Option<usize> {
        if lo >= hi {
            return None;
        }
        let pref_hi = hi.min(pref_len);
        if lo < pref_hi {
            if let Some(off) = first_diff_bytes(&prefix[lo..pref_hi], &new[lo..pref_hi]) {
                return Some(lo + off);
            }
        }
        let pad_lo = lo.max(pref_len);
        if pad_lo < hi {
            if let Some(off) = first_not_byte(&new[pad_lo..hi], 0xFF) {
                return Some(pad_lo + off);
            }
        }
        None
    };

    let last_diff_unpatched = |lo: usize, hi: usize| -> Option<usize> {
        if lo >= hi {
            return None;
        }
        let pad_lo = lo.max(pref_len);
        if pad_lo < hi && first_not_byte(&new[pad_lo..hi], 0xFF).is_some() {
            return Some(pad_lo + last_not_byte(&new[pad_lo..hi], 0xFF) + 1);
        }
        let pref_hi = hi.min(pref_len);
        if lo < pref_hi && first_diff_bytes(&prefix[lo..pref_hi], &new[lo..pref_hi]).is_some() {
            return Some(lo + last_diff_bytes(&prefix[lo..pref_hi], &new[lo..pref_hi]) + 1);
        }
        None
    };

    let first = first_diff_unpatched(0, p0)
        .or_else(|| first_diff_bytes(&patch[..p1 - p0], &new[p0..p1]).map(|off| p0 + off))
        .or_else(|| first_diff_unpatched(p1, common));

    let Some(first) = first else {
        return (new.len() > total_len).then_some((total_len, new.len()));
    };
    if new.len() > total_len {
        return Some((first, new.len()));
    }
    if let Some(hi) = last_diff_unpatched(first.max(p1), common) {
        return Some((first, hi));
    }
    let b_start = first.max(p0);
    if b_start < p1 && first_diff_bytes(&patch[b_start - p0..p1 - p0], &new[b_start..p1]).is_some()
    {
        return Some((
            first,
            b_start + last_diff_bytes(&patch[b_start - p0..p1 - p0], &new[b_start..p1]) + 1,
        ));
    }
    Some((first, last_diff_unpatched(first, p0).unwrap_or(first + 1)))
}

impl WaveResident {
    /// Start a stream-ordered provisional local-state shadow from committed
    /// state. Disabled (fail-closed) whenever `WaveResident` is disabled or any
    /// unconfirmed `in_flight` / `next_in_flight` / `pending_local` state is
    /// still active.
    #[must_use]
    pub(crate) fn begin_local_state_burst(&self) -> LocalStateBurstShadow {
        let can_diff = self.enabled
            && self.in_flight_depth == 0
            && self.in_flight.is_empty()
            && self.next_in_flight.is_none()
            && self.pending_local.is_none();
        if !can_diff {
            return LocalStateBurstShadow::disabled();
        }
        LocalStateBurstShadow {
            enabled: true,
            base_invalidation_epoch: self.invalidation_epoch,
            overlays: Vec::new(),
        }
    }

    /// Record a single-lane provisional local-state shadow staged on
    /// `self.stream`, to be promoted into `committed` strictly after
    /// `cuStreamSynchronize` returns `Ok(())`.
    pub(crate) fn set_pending_local_state(&mut self, shadow: LocalStateBurstShadow) {
        if !self.enabled || !shadow.enabled || shadow.overlays.is_empty() {
            self.pending_local = None;
            return;
        }
        if shadow.base_invalidation_epoch != self.invalidation_epoch {
            self.pending_local = None;
            return;
        }
        self.pending_local = Some(shadow);
    }

    /// Promote any pending single-lane local-state shadow into `committed`
    /// after `cuStreamSynchronize` succeeds.
    pub(crate) fn commit_pending_local_state(&mut self) {
        if let Some(shadow) = self.pending_local.take() {
            self.commit_local_state_burst(shadow);
        }
    }

    /// Commit a completed multi-lane burst's local-state shadow into
    /// `committed` strictly after `cuStreamSynchronize` returns `Ok(())`.
    pub(crate) fn commit_local_state_burst(&mut self, shadow: LocalStateBurstShadow) {
        self.pending_local = None;
        if !self.enabled
            || !shadow.enabled
            || shadow.overlays.is_empty()
            || shadow.base_invalidation_epoch != self.invalidation_epoch
            || self.in_flight_depth > 0
            || !self.in_flight.is_empty()
            || self.next_in_flight.is_some()
        {
            return;
        }
        let mut uniform_caches = self.uniform_caches.borrow_mut();
        let mut live_state_cache = self.live_state_cache.borrow_mut();
        for (va, entry) in shadow.overlays {
            let len = entry.len();
            if len == 0 {
                continue;
            }
            let Some(end) = va.checked_add(len as u64) else {
                drop(uniform_caches);
                drop(live_state_cache);
                self.invalidate();
                return;
            };
            btree_collect_overlapping(
                &self.committed,
                |k, v| k.saturating_add(v.len() as u64),
                va,
                end,
                &mut self.victims_scratch,
            );
            let mut reused_prefix: Option<Vec<u8>> = None;
            for &k in &self.victims_scratch {
                if let Some(ResidentValue::PaddedOnes { prefix, .. }) = self.committed.remove(&k) {
                    if k == va && matches!(&entry, LocalOverlayEntry::PageTable { .. }) {
                        reused_prefix = Some(prefix);
                    }
                }
                uniform_caches.update_committed(k, None);
                if let Some(cache) = live_state_cache.as_mut() {
                    cache.update_committed(k, None);
                }
            }
            match entry {
                LocalOverlayEntry::Cleared(_) => {}
                LocalOverlayEntry::PageTable { pages, entries } => {
                    let total_len = entries.saturating_mul(4);
                    let mut take = pages.len().min(entries);
                    while take > 0 && pages[take - 1] == -1 {
                        take -= 1;
                    }
                    let rv = if take == 0 {
                        ResidentValue::AllOnes(total_len)
                    } else {
                        let mut prefix = reused_prefix.unwrap_or_default();
                        prefix.clear();
                        prefix.reserve(take * 4);
                        append_le_i32s(&mut prefix, &pages[..take]);
                        ResidentValue::PaddedOnes { prefix, total_len }
                    };
                    uniform_caches.update_committed(va, rv.uniform_kind());
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, rv.live_state_tuple());
                    }
                    self.committed.insert(va, rv);
                }
                LocalOverlayEntry::LiveState(rv) | LocalOverlayEntry::RawBytes(rv) => {
                    uniform_caches.update_committed(va, rv.uniform_kind());
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, rv.live_state_tuple());
                    }
                    self.committed.insert(va, rv);
                }
            }
        }
    }

    /// Surgically evict `[va, va + len)` from `committed`, `admission`, and
    /// `pending_local` WITHOUT discarding unrelated pending shadows (used by
    /// `invalidate_sampling_grammar_mask_slot` after GPU `_admission_copy`).
    pub(super) fn invalidate_committed_span_preserving_disjoint_pending(
        &mut self,
        va: u64,
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        if self.in_flight_depth > 0 || !self.in_flight.is_empty() || self.next_in_flight.is_some() {
            self.invalidate();
            return;
        }
        let Some(end) = va.checked_add(len as u64) else {
            self.invalidate();
            return;
        };
        if !self.committed.is_empty() {
            let mut uniform_caches = self.uniform_caches.borrow_mut();
            let mut live_state_cache = self.live_state_cache.borrow_mut();
            btree_collect_overlapping(
                &self.committed,
                |k, v| k.saturating_add(v.len() as u64),
                va,
                end,
                &mut self.victims_scratch,
            );
            for &k in &self.victims_scratch {
                self.committed.remove(&k);
                uniform_caches.update_committed(k, None);
                if let Some(cache) = live_state_cache.as_mut() {
                    cache.update_committed(k, None);
                }
            }
        }
        self.admission.invalidate_span_preserving_pending(va, end);
        if let Some(ref mut pending_local) = self.pending_local {
            pending_local.invalidate_range(va, len);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.non_dense_epoch = self.non_dense_epoch.wrapping_add(1);
    }

    /// Return whether `[va, va + len)` is strictly contained inside a single
    /// disjoint effective resident span `(k, k_end, view)` (`k < va`,
    /// `va + len <= k_end`, with no intervening `committed` or `in_flight` key
    /// in `(k..va + len)`) whose bytes over `[va - k .. va - k + len)` all
    /// equal `byte`.
    ///
    /// Enables `DirectWavePacker` to skip the trailing `Uniform(0xFF)` padding
    /// piece emitted by `DirectPrefillPlan` for `page_tables[slot]` in O(1)
    /// against [`ResidentValue::PaddedOnes`] (and across depth-2 `Patch`/`Append`
    /// overlays), keeping the full padded row resident instead of falling back
    /// to `ClearOverlap`.
    pub(super) fn contained_span_is_uniform(
        &self,
        va: u64,
        len: usize,
        byte: u8,
        include_in_flight: bool,
    ) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = va.checked_add(len as u64) else {
            return false;
        };
        let (k, k_end, view) = if include_in_flight && !self.in_flight.is_empty() {
            let Some(found) = self.rightmost_effective_before(va) else {
                return false;
            };
            found
        } else {
            let Some((&k, v)) = self.committed.range(..va).next_back() else {
                return false;
            };
            (k, k.saturating_add(v.len() as u64), EffectiveRef::Value(v))
        };
        if k >= va || k_end < end {
            return false;
        }
        if self
            .committed
            .range((std::ops::Bound::Excluded(k), std::ops::Bound::Excluded(end)))
            .next()
            .is_some()
        {
            return false;
        }
        if include_in_flight && !self.in_flight.is_empty() {
            let pos = self.in_flight.partition_point(|&(ik, _)| ik <= k);
            if self.in_flight.get(pos).is_some_and(|&(ik, _)| ik < end) {
                return false;
            }
        }
        let Some(rel_lo) = usize::try_from(va - k).ok() else {
            return false;
        };
        let Some(rel_hi) = rel_lo.checked_add(len) else {
            return false;
        };
        effective_subrange_is_uniform(view, rel_lo, rel_hi, byte)
    }
}

fn effective_subrange_is_uniform(
    view: EffectiveRef<'_>,
    rel_lo: usize,
    rel_hi: usize,
    byte: u8,
) -> bool {
    if rel_lo >= rel_hi {
        return true;
    }
    match view {
        EffectiveRef::Value(ResidentValue::AllOnes(n)) => byte == 0xFF && rel_hi <= *n,
        EffectiveRef::Value(ResidentValue::AllZeros(n)) => byte == 0x00 && rel_hi <= *n,
        EffectiveRef::Value(ResidentValue::PaddedOnes { prefix, total_len }) => {
            if rel_hi > *total_len {
                return false;
            }
            if rel_lo >= prefix.len() {
                return byte == 0xFF;
            }
            let pref_hi = rel_hi.min(prefix.len());
            is_all_byte(&prefix[rel_lo..pref_hi], byte) && (rel_hi <= prefix.len() || byte == 0xFF)
        }
        EffectiveRef::Value(ResidentValue::Bytes(base)) => {
            rel_hi <= base.len() && is_all_byte(&base[rel_lo..rel_hi], byte)
        }
        EffectiveRef::Value(ResidentValue::LiveStateRow { .. }) => false,
        EffectiveRef::Patched {
            base,
            offset,
            patch,
        } => {
            if rel_hi > base.len() {
                return false;
            }
            let p0 = offset.max(rel_lo).min(rel_hi);
            let p1 = offset.saturating_add(patch.len()).max(rel_lo).min(rel_hi);
            (rel_lo >= p0 || is_all_byte(&base[rel_lo..p0], byte))
                && (p0 >= p1 || is_all_byte(&patch[p0 - offset..p1 - offset], byte))
                && (p1 >= rel_hi || is_all_byte(&base[p1..rel_hi], byte))
        }
        EffectiveRef::PatchedPaddedOnes {
            prefix,
            total_len,
            offset,
            patch,
        } => {
            if rel_hi > total_len {
                return false;
            }
            let p0 = offset.max(rel_lo).min(rel_hi);
            let p1 = offset.saturating_add(patch.len()).max(rel_lo).min(rel_hi);
            let unpatched_ok = |lo: usize, hi: usize| -> bool {
                if lo >= hi {
                    return true;
                }
                if lo >= prefix.len() {
                    return byte == 0xFF;
                }
                let pref_hi = hi.min(prefix.len());
                is_all_byte(&prefix[lo..pref_hi], byte) && (hi <= prefix.len() || byte == 0xFF)
            };
            unpatched_ok(rel_lo, p0)
                && (p0 >= p1 || is_all_byte(&patch[p0 - offset..p1 - offset], byte))
                && unpatched_ok(p1, rel_hi)
        }
        EffectiveRef::Appended { base, tail } => {
            if rel_hi > base.len().saturating_add(tail.len()) {
                return false;
            }
            let b_hi = rel_hi.min(base.len());
            let base_ok = rel_lo >= b_hi || is_all_byte(&base[rel_lo..b_hi], byte);
            let tail_ok = if rel_hi <= base.len() {
                true
            } else {
                let t_lo = rel_lo.saturating_sub(base.len());
                let t_hi = rel_hi - base.len();
                is_all_byte(&tail[t_lo..t_hi], byte)
            };
            base_ok && tail_ok
        }
    }
}

#[cfg(test)]
#[path = "local_resident_tests.rs"]
mod tests;
